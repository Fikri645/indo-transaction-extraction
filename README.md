# 🧾 Indonesian Transaction → Structured JSON (LLM Fine-Tuning)

[![CI](https://github.com/Fikri645/indo-transaction-extraction/actions/workflows/ci.yml/badge.svg)](https://github.com/Fikri645/indo-transaction-extraction/actions)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-HuggingFace%20Spaces-orange)](https://huggingface.co/spaces/fikri0o0/indo-transaction-extraction)
[![Python](https://img.shields.io/badge/Python-3.11-blue)](https://python.org)

> Fine-tuning small open LLMs (**QLoRA / DoRA**) to extract structured JSON from
> Indonesian bank-SMS and e-wallet messages — turning messy free text into
> `{bank, type, amount, counterparty, datetime, balance, ref}`. A real, objective
> extraction task, fine-tuned on a single **RTX 3060 (12 GB)**, with a rigorous
> multi-model and multi-method comparison.

**[Live Demo →](https://huggingface.co/spaces/fikri0o0/indo-transaction-extraction)**

---

## Why this project

The portfolio already covers prompting and RAG. This one closes the last gap:
**adapting model weights**. It demonstrates the full modern fine-tuning stack —
4-bit QLoRA, DoRA, PEFT, TRL — applied to a concrete, **Indonesian**, business-relevant
task with a metric that can't be hand-waved.

The business case it makes: for a narrow, high-volume task, a **fine-tuned 3B that
runs locally** can match a frontier model's accuracy while costing nothing per call,
answering in milliseconds, and keeping sensitive financial data **on-premise** — exactly
what an Indonesian fintech with data-residency rules needs.

---

## The Task

Parse an Indonesian transaction message into a fixed JSON schema:

```
Input:  "BCA 06/01 14:30 Transfer Rp1.500.000 ke BUDI SANTOSO Ref 8821 Sisa Rp3.200.000"
Output: {"bank":"BCA","type":"transfer","amount":1500000,
         "counterparty":"BUDI SANTOSO","datetime":"06/01 14:30",
         "balance":3200000,"ref":"8821"}
```

| Field | Meaning |
|:---|:---|
| `bank` | Issuer — BCA, Mandiri, BNI, BRI, GoPay, OVO, DANA, ShopeePay … |
| `type` | One of: transfer, payment, purchase, topup, withdrawal, qris, admin_fee, refund |
| `amount` | Integer Rupiah (no separators) |
| `counterparty` | Recipient / merchant / biller (or null) |
| `datetime`, `balance`, `ref` | As present (or null) |

**Why structured extraction?** The metric is objective — field-level exact-match,
valid-JSON rate, whole-record exact-match — so there is no fuzzy "LLM-as-judge"
ambiguity. Either the amount is `1500000` or it isn't.

---

## Dataset

A **synthetic but realistic** generator (`src/synth.py`) produces transaction messages
paired with exact gold JSON. Because both the text and its truth are generated together,
labels are always correct, the dataset is free and large, and the *variation* is what
forces the model to generalise:

- 8 issuer banks + 5 e-wallets + QRIS / ATM flows
- Number-format variation (`Rp1.500.000`, `1500000`, `Rp1,5jt`, `850rb`, `IDR 250.000`)
- Optional fields, varied date formats, SMS-style typos, lowercase noise

**2,000 train / 300 valid / 400 test**, all 8 transaction types covered.

---

## Methods (SOTA fine-tuning, 2026)

| Technique | Role |
|:---|:---|
| **QLoRA** | 4-bit NF4 quantisation of the frozen base + LoRA adapters — fits a 3B–5B model on 12 GB |
| **DoRA** | Weight-decomposed LoRA (magnitude + direction) — the 2026 default, better convergence |
| **LoRA** | Full-precision baseline for the method ablation |
| **PEFT + TRL** | adapter injection + SFT training loop |

LoRA targets all linear projections (`q,k,v,o,gate,up,down`). The training objective is
supervised fine-tuning on the chat-formatted (message → JSON) pairs.

---

## Models Compared (3 vendors, all on a single 12 GB GPU)

| Key | Model | Vendor | Notes |
|:---|:---|:---|:---|
| `qwen2.5-3b` | Qwen2.5-3B-Instruct | Alibaba | 3B, the default |
| `gemma4-e2b` | Gemma-4-E2B-it | Google | Gemma 4, ~2B-effective (audio+vision+text multimodal) |
| `phi3.5-mini` | Phi-3.5-mini-instruct | Microsoft | 3.8B |

> Gemma 4 (released April 2026) needed a few accommodations documented in the code:
> `hf_xet` for weight download, transformers 5.x for the `gemma4` architecture, and a
> language-model-scoped LoRA regex (its vision/audio towers use custom layers PEFT can't
> target).

---

## Key Results

<!-- These tables are produced by scripts/run_all_experiments.py -->

### Fine-tuned vs base (held-out test set, 400 examples, whole-record exact-match)

| Model | Base (zero-shot) | Fine-tuned (DoRA) | Lift |
|:---|:---:|:---:|:---:|
| **Gemma-4-E2B** | 55.7% | **98.8%** | +43.1 pp |
| Qwen2.5-3B | 24.5% | 97.5% | +73.0 pp |
| Phi-3.5-mini | 11.3% | 90.2% | +78.9 pp |

### PEFT method ablation (Qwen2.5-3B, held-out test set)

| Method | Exact-match | Valid-JSON | Macro field-acc |
|:---|:---:|:---:|:---:|
| LoRA | 95.8% | 100% | 99.4% |
| **QLoRA** | **98.8%** | 100% | **99.8%** |
| DoRA | 97.5% | 100% | 99.6% |

### Per-field accuracy (Qwen2.5-3B DoRA)

| bank | type | amount | counterparty | datetime | balance | ref |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 100% | 100% | 99.5% | 99.5% | 99.5% | 100% | 99.0% |

> **Key findings:**
> - All three models converge to near-perfect extraction after only 120 gradient steps on 2,000 synthetic examples
> - Gemma 4 has the strongest zero-shot baseline (valid JSON from the start; 55.7% exact-match) and tops fine-tuned at 98.8%
> - Phi-3.5-mini starts weakest (38% valid JSON zero-shot) but recovers to 90.2% after DoRA fine-tuning
> - All PEFT methods exceed 95% exact-match on Qwen — the task is learnable with any modern adapter method; QLoRA slightly edges DoRA here
> - 100% valid-JSON rate post fine-tuning across all models and methods

---

## Project Structure

```
indo-transaction-extraction/
├── src/
│   ├── config.py      # schema, models, training hyperparameters
│   ├── synth.py       # Indonesian transaction-message generator
│   ├── schema.py      # robust JSON parsing + normalisation + scoring
│   ├── train.py       # QLoRA / LoRA / DoRA SFT (PEFT + TRL)
│   ├── infer.py       # load adapter + extract
│   ├── evaluate.py    # field-level exact-match, valid-JSON, exact-match
│   └── frontier.py    # optional frontier-API baseline (Groq / Gemini)
├── scripts/           # download_models / make_dataset / run_sft / run_eval / run_all_experiments
├── app.py             # HuggingFace Spaces entry point
├── app/gradio_app.py  # local development version
├── tests/             # schema / evaluate / synth (no GPU needed)
├── data/*.jsonl       # generated dataset (committed)
└── .github/workflows/ci.yml
```

---

## Running Locally

```bash
pip install -r requirements.txt

python scripts/download_models.py   # base models -> D:/models (hf_xet required)
python scripts/make_dataset.py      # synthetic dataset
python scripts/run_sft.py  --model qwen2.5-3b --method dora   # fine-tune
python scripts/run_eval.py --model qwen2.5-3b --method dora   # evaluate
python scripts/run_all_experiments.py                          # full comparison

python app.py                       # demo (HF Spaces version)
pytest tests/ -v                    # tests
```

Hardware: a single **RTX 3060 (12 GB)**. Qwen2.5-3B and Phi-3.5-mini stay within ~7 GB of VRAM; Gemma 4's full multimodal checkpoint peaks at ~17 GB during training (CPU-RAM spill on 12 GB VRAM) but uses only ~6.7 GB at inference.

---

## What This Demonstrates

- **Modern fine-tuning** — QLoRA + DoRA on consumer hardware; PEFT + TRL pipeline
- **Rigorous evaluation** — objective field-level metrics, base-vs-FT lift, method ablation, multi-model
- **Indonesian NLP** — a locally relevant task, not an English benchmark
- **Engineering under real constraints** — adapting to a recently released model (Gemma 4), Xet
  downloads, a transformers 5.x migration, and a multimodal LoRA-targeting quirk
- **Deployment** — Gradio demo on HuggingFace Spaces, unit tests, CI

---

## References

- Dettmers et al. (2023). *QLoRA: Efficient Finetuning of Quantized LLMs.*
- Liu et al. (2024). *DoRA: Weight-Decomposed Low-Rank Adaptation.*
- Hu et al. (2021). *LoRA: Low-Rank Adaptation of Large Language Models.*

---

*Built by [Muhammad Fikri Wahidin](https://github.com/Fikri645) — ML Engineer / Data Scientist portfolio*
