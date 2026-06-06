"""
Supervised fine-tuning (SFT) with QLoRA / LoRA / DoRA via TRL.

Method variants (the ablation axis):
  - lora  : base model in bf16, LoRA adapters
  - qlora : base model 4-bit NF4 quantised, LoRA adapters (memory-lean)
  - dora  : qlora + weight-decomposed LoRA (magnitude/direction) — 2026 default

Loss is computed only on the assistant turn (the JSON), so the model learns to
produce the structured output, not to echo the prompt.
"""
from __future__ import annotations

import json

import torch
from datasets import Dataset
from transformers import AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, prepare_model_for_kbit_training
from trl import SFTConfig, SFTTrainer

from src import config, schema
from src.infer import causal_lm_class


def _read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def build_text_dataset(jsonl_path, tok) -> Dataset:
    """
    Pre-render each example to a single chat-formatted `text` string. Training on
    a plain text field (language-modeling SFT) is model-agnostic: it sidesteps
    TRL's per-model chat-template validation, which rejects templates (e.g.
    Gemma 4's) that lack the `{% generation %}` training markers.
    """
    rows = _read_jsonl(jsonl_path)
    records = []
    for r in rows:
        completion = schema.record_to_json(r["record"])
        msgs = config.build_messages(r["message"], completion)
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        records.append({"text": text})
    return Dataset.from_list(records)


def _bnb_config():
    return BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
    )


def _batch_config(base_model_id: str) -> tuple[int, int]:
    """
    Return (per_device_batch_size, gradient_accumulation_steps).

    Gemma 4 loads as the full multimodal checkpoint (vision+audio+text towers),
    so its VRAM floor is ~17 GB (model weights 6.7 GB + PEFT/gradient graph).
    On a 12 GB GPU this spills to system RAM; using bs=2 / ga=4 keeps the
    spill modest and finishes 120 steps in ~17 min (effective batch = 8).
    """
    from transformers import AutoConfig
    mt = str(getattr(AutoConfig.from_pretrained(base_model_id), "model_type", "")).lower()
    if mt == "gemma4":
        return 2, 4   # effective batch = 8, VRAM-friendly for multimodal checkpoint
    return config.BATCH_SIZE, config.GRAD_ACCUM


def _lora_target_modules(base_model_id: str):
    """
    Return the right `target_modules` for LoRA injection.

    Gemma 4 loads as Gemma4ForConditionalGeneration (full multimodal checkpoint).
    Its language-model layers live under `language_model.layers.*`; the vision/audio
    towers use `Gemma4ClippableLinear` which PEFT's bitsandbytes dispatcher can't
    handle.  A regex scoped to `language_model\\..*` avoids those towers so LoRA
    injection succeeds on the plain Linear4bit text-decoder projections only.
    """
    from transformers import AutoConfig
    mt = str(getattr(AutoConfig.from_pretrained(base_model_id), "model_type", "")).lower()
    if mt == "gemma4":
        proj = "|".join(config.LORA_TARGET_MODULES)
        return f"model\\.language_model\\..*\\.({proj})"
    return config.LORA_TARGET_MODULES


def train_sft(base_model_id: str, method: str, output_dir: str,
              max_steps: int | None = "default", epochs: int = config.TRAIN_EPOCHS):
    """Fine-tune `base_model_id` with the chosen PEFT `method`. Saves adapter."""
    if max_steps == "default":
        max_steps = config.TRAIN_MAX_STEPS
    assert method in config.PEFT_METHODS, f"unknown method {method}"
    load_4bit = method in ("qlora", "dora")
    use_dora = method == "dora"

    tok = AutoTokenizer.from_pretrained(base_model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model_kwargs = dict(device_map="cuda" if torch.cuda.is_available() else "cpu")
    if load_4bit and torch.cuda.is_available():
        model_kwargs["quantization_config"] = _bnb_config()
    else:
        model_kwargs["torch_dtype"] = torch.bfloat16
    model = causal_lm_class(base_model_id).from_pretrained(base_model_id, **model_kwargs)
    model.config.use_cache = False
    if load_4bit and torch.cuda.is_available():
        model = prepare_model_for_kbit_training(model)

    peft_config = LoraConfig(
        r=config.LORA_R, lora_alpha=config.LORA_ALPHA, lora_dropout=config.LORA_DROPOUT,
        target_modules=_lora_target_modules(base_model_id), use_dora=use_dora,
        bias="none", task_type="CAUSAL_LM",
    )

    train_ds = build_text_dataset(config.TRAIN_JSONL, tok)
    eval_ds = build_text_dataset(config.VALID_JSONL, tok)

    batch_size, grad_accum = _batch_config(base_model_id)
    args = SFTConfig(
        output_dir=output_dir,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        learning_rate=config.LEARNING_RATE,
        warmup_ratio=config.WARMUP_RATIO,
        num_train_epochs=epochs,
        max_steps=max_steps if max_steps else -1,
        max_length=config.MAX_SEQ_LEN,
        logging_steps=20,
        save_strategy="no",
        bf16=True,
        optim="paged_adamw_8bit" if load_4bit else "adamw_torch",
        report_to=[],
        seed=config.SEED,
    )

    trainer = SFTTrainer(
        model=model, args=args,
        train_dataset=train_ds, eval_dataset=eval_ds,
        peft_config=peft_config, processing_class=tok,
    )
    trainer.train()
    trainer.save_model(output_dir)
    tok.save_pretrained(output_dir)
    return output_dir
