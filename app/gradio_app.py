"""
Indonesian Transaction Extraction — interactive Gradio dashboard.

Tabs:
  1. Live Extraction   — paste an Indonesian transaction message, get JSON
  2. Model Comparison  — fine-tuned vs base, across models + PEFT methods
  3. vs Frontier       — accuracy / latency / cost vs a hosted frontier model

The comparison tabs read reports/results.json (pre-computed). Live extraction
lazy-loads the best fine-tuned adapter on first use.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import gradio as gr

ROOT = Path(__file__).resolve().parents[1]  # NOTE: HF Space copies app to root -> use .parent there
sys.path.insert(0, str(ROOT))

from src import config, schema  # noqa: E402

RESULTS = None
if config.RESULTS_JSON.exists():
    RESULTS = json.loads(config.RESULTS_JSON.read_text(encoding="utf-8"))

_LIVE = {"model": None, "tok": None}
_BEST_ADAPTER = config.MODELS_DIR / f"{config.DEFAULT_MODEL}-dora"


def _load_live():
    if _LIVE["model"] is None:
        from src import infer
        base = config.resolve_model(config.DEFAULT_MODEL)
        adapter = str(_BEST_ADAPTER) if _BEST_ADAPTER.exists() else None
        _LIVE["model"], _LIVE["tok"] = infer.load_model(base, adapter_path=adapter)


# ── Tab 1: Live extraction ──────────────────────────────────────────────────

EXAMPLES = [
    "BCA 06/01 14:30 Transfer Rp1.500.000 ke BUDI SANTOSO Ref 8821 Sisa Rp3.200.000",
    "GoPay: Pembayaran Rp45.000 di Tokopedia berhasil. Saldo GoPay Rp120.000",
    "Mandiri: Tarik tunai Rp500rb 12/03 ATM 4471 Saldo Rp1,2jt",
    "qris dana: bayar rp25.000 ke warung kopi senja sukses ref qr99213",
    "OVO: Top up Pulsa Telkomsel 50.000 berhasil 08/02. Saldo 75000",
]


def extract_live(message: str):
    if not message.strip():
        return "—", "{}"
    if not _BEST_ADAPTER.exists():
        return "Model not trained yet. Run scripts/run_sft.py first.", "{}"
    from src import infer
    _load_live()
    raw = infer.extract(_LIVE["model"], _LIVE["tok"], message)
    parsed, valid = schema.parse_json(raw)
    if not valid:
        return f"⚠️ Output was not valid JSON:\n{raw}", "{}"
    rec = schema.normalize_record(parsed)
    rows = "\n".join(f"| {k} | {rec.get(k)} |" for k in config.SCHEMA_FIELDS)
    table = "| Field | Value |\n|:---|:---|\n" + rows
    return table, json.dumps(rec, ensure_ascii=False, indent=2)


# ── Tab 2: Model comparison ─────────────────────────────────────────────────

def comparison_view():
    if RESULTS is None:
        return "Run `python scripts/run_all_experiments.py` to generate results."
    md = "## Fine-tuned vs Base (exact-match on held-out test)\n\n"
    md += "| Model | Base (zero-shot) | Fine-tuned (DoRA) | Lift |\n|:---|:---:|:---:|:---:|\n"
    for key in config.BASE_MODELS:
        base = RESULTS["base_zeroshot"].get(f"{key}-base", {})
        ft = RESULTS["finetuned"].get(f"{key}-dora", {})
        b = base.get("exact_match"); f = ft.get("exact_match")
        if b is None and f is None:
            continue
        lift = f"+{(f-b)*100:.1f}pp" if (b is not None and f is not None) else "—"
        md += f"| {key} | {b:.1%} | {f:.1%} | {lift} |\n" if (b is not None and f is not None) \
            else f"| {key} | {b if b is None else f'{b:.1%}'} | {f if f is None else f'{f:.1%}'} | {lift} |\n"

    abl = RESULTS.get("ablation", {})
    if abl:
        md += f"\n## PEFT method ablation ({config.DEFAULT_MODEL})\n\n"
        md += "| Method | Exact-match | Valid-JSON | Macro field |\n|:---|:---:|:---:|:---:|\n"
        dora = RESULTS["finetuned"].get(f"{config.DEFAULT_MODEL}-dora", {})
        rows = {"lora": abl.get(f"{config.DEFAULT_MODEL}-lora"),
                "qlora": abl.get(f"{config.DEFAULT_MODEL}-qlora"),
                "dora": dora}
        for m, r in rows.items():
            if r:
                md += (f"| {m} | {r['exact_match']:.1%} | {r['valid_json_rate']:.1%} | "
                       f"{r['macro_field_accuracy']:.1%} |\n")
    md += ("\n> **Takeaway:** a small fine-tuned model jumps from near-useless zero-shot "
           "(wrong format, hallucinated fields) to near-perfect structured extraction — "
           "no frontier model or API needed, fully on-premise.")
    return md


# ── Tab 3: vs Frontier ──────────────────────────────────────────────────────

def frontier_view():
    if RESULTS is None or not RESULTS.get("frontier"):
        return ("No frontier baseline recorded. Set `GROQ_API_KEY` or `GOOGLE_API_KEY` "
                "and re-run `scripts/run_all_experiments.py` to add the cost comparison.")
    fr = RESULTS["frontier"]
    ft = RESULTS["finetuned"].get(f"{config.DEFAULT_MODEL}-dora", {})
    md = f"""
## Fine-tuned 3B (local) vs Frontier model (API)

| | Fine-tuned {config.DEFAULT_MODEL} (local) | {fr.get('backend')} (API) |
|:---|:---:|:---:|
| Exact-match | **{ft.get('exact_match', 0):.1%}** | {fr.get('exact_match', 0):.1%} |
| Valid-JSON | {ft.get('valid_json_rate', 0):.1%} | {fr.get('valid_json_rate', 0):.1%} |
| Latency / example | {ft.get('latency_ms_per_example', 0):.0f} ms (local GPU) | {fr.get('latency_ms_per_example', 0):.0f} ms (network) |
| Cost / 1k extractions | **$0** (self-hosted) | ${fr.get('est_cost_per_1k_usd', 0):.2f} |
| Data residency | on-premise | leaves your network |

> **The business case:** for a narrow, high-volume task, a fine-tuned 3B matches a
> frontier model's accuracy while costing nothing per call, running locally, and
> keeping sensitive financial data on-premise — exactly what a fintech with
> data-residency rules needs.
"""
    return md


_DESC = """
# 🧾 Indonesian Transaction → Structured JSON

Fine-tuning small open LLMs (QLoRA / DoRA) to extract structured fields from
Indonesian bank-SMS and e-wallet messages — `{bank, type, amount, counterparty,
datetime, balance, ref}`. An objective, field-level extraction task with a clear
metric, fine-tuned locally on a single RTX 3060.
"""

with gr.Blocks(title="Indonesian Transaction Extraction",
               theme=gr.themes.Base(primary_hue="indigo", secondary_hue="violet",
                                    neutral_hue="slate")) as demo:
    gr.Markdown(_DESC)

    with gr.Tab("1. Live Extraction"):
        gr.Markdown("Paste an Indonesian transaction message and extract structured JSON.")
        inp = gr.Textbox(label="Transaction message (Bahasa Indonesia)", lines=2,
                         value=EXAMPLES[0])
        btn = gr.Button("Extract", variant="primary")
        out_table = gr.Markdown()
        out_json = gr.Code(language="json", label="JSON")
        btn.click(extract_live, inputs=[inp], outputs=[out_table, out_json],
                  scroll_to_output=False)
        gr.Examples(EXAMPLES, inputs=[inp])

    with gr.Tab("2. Model Comparison"):
        b2 = gr.Button("Load comparison", variant="primary")
        md2 = gr.Markdown()
        b2.click(comparison_view, outputs=[md2], scroll_to_output=False)
        demo.load(comparison_view, outputs=[md2])

    with gr.Tab("3. vs Frontier"):
        b3 = gr.Button("Load frontier comparison", variant="primary")
        md3 = gr.Markdown()
        b3.click(frontier_view, outputs=[md3], scroll_to_output=False)

    gr.Markdown("---\nBuilt by [Muhammad Fikri Wahidin](https://github.com/Fikri645) · "
                "QLoRA/DoRA · PEFT · TRL · bitsandbytes")

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
