"""
Inference: load a base model (optionally with a fine-tuned LoRA adapter) and
extract structured JSON from transaction messages. Shared by evaluation and the
Gradio app.
"""
from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoConfig, AutoTokenizer, BitsAndBytesConfig

from src import config


def causal_lm_class(model_id_or_path: str):
    """
    Pick the model class. Gemma 4 ships a single multimodal checkpoint (audio+vision+
    text); we load it as `Gemma4ForConditionalGeneration` and pass text-only inputs —
    the vision/audio towers are idle but the 4-bit quantisation works correctly.
    (Gemma4ForCausalLM text-only remapping breaks bitsandbytes Params4bit: weights
    lack `compress_statistics` → PEFT LoRA injection fails.)
    """
    mt = str(getattr(AutoConfig.from_pretrained(model_id_or_path), "model_type", "")).lower()
    if mt == "gemma4":
        from transformers import Gemma4ForConditionalGeneration
        return Gemma4ForConditionalGeneration
    return AutoModelForCausalLM


def _bnb_config():
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )


def load_model(base_model_id: str, adapter_path: str | None = None, load_4bit: bool = True):
    """Load tokenizer + model, attaching a PEFT adapter if given."""
    tok = AutoTokenizer.from_pretrained(base_model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    kwargs = dict(device_map="cuda" if torch.cuda.is_available() else "cpu")
    if load_4bit and torch.cuda.is_available():
        kwargs["quantization_config"] = _bnb_config()
    else:
        kwargs["torch_dtype"] = torch.bfloat16

    model = causal_lm_class(base_model_id).from_pretrained(base_model_id, **kwargs)

    if adapter_path:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter_path)

    model.eval()
    return model, tok


def _messages(message: str):
    return config.build_messages(message)


@torch.no_grad()
def extract(model, tok, message: str, max_new_tokens: int = 160) -> str:
    enc = tok.apply_chat_template(_messages(message), return_tensors="pt",
                                  add_generation_prompt=True, return_dict=True)
    enc = {k: v.to(model.device) for k, v in enc.items()}
    n_in = enc["input_ids"].shape[1]
    out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                         pad_token_id=tok.pad_token_id)
    return tok.decode(out[0][n_in:], skip_special_tokens=True).strip()


@torch.no_grad()
def batch_extract(model, tok, messages: list[str], batch_size: int = 16,
                  max_new_tokens: int = 160) -> list[str]:
    """Left-padded batched generation for fast evaluation."""
    tok.padding_side = "left"
    outs: list[str] = []
    for i in range(0, len(messages), batch_size):
        chunk = messages[i:i + batch_size]
        prompts = [tok.apply_chat_template(_messages(m), tokenize=False,
                                           add_generation_prompt=True) for m in chunk]
        enc = tok(prompts, return_tensors="pt", padding=True,
                  add_special_tokens=False).to(model.device)
        gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=tok.pad_token_id)
        for j in range(len(chunk)):
            new = gen[j][enc["input_ids"].shape[1]:]
            outs.append(tok.decode(new, skip_special_tokens=True).strip())
    return outs
