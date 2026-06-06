---
title: Indo Transaction Extraction
emoji: 🧾
colorFrom: indigo
colorTo: purple
sdk: gradio
sdk_version: 5.29.0
app_file: app.py
pinned: false
license: apache-2.0
---

# 🧾 Indonesian Transaction → Structured JSON

Fine-tuning small open LLMs (**QLoRA / DoRA**) to extract structured JSON from
Indonesian bank-SMS and e-wallet messages.

See the **Model Comparison** tab for pre-computed results across 3 models and 3 PEFT methods.

> **Live Extraction** tab loads Qwen2.5-3B + DoRA adapter (~6.7 GB) on first use —
> expect a cold-start delay on CPU hardware. Results are still accurate.
