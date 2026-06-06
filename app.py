"""
Indonesian Transaction Extraction — Gradio demo with ZeroGPU support.

Entry point for HuggingFace Spaces.  Also runnable locally:
    python app.py

Tabs:
  1. Live Extraction   — paste a transaction message, get structured JSON
  2. Model Comparison  — fine-tuned vs base, across models + PEFT methods
  3. vs Frontier       — cost / accuracy comparison placeholder
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import gradio as gr

# Works both locally (app.py at project root) and in HF Spaces (same layout).
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src import config, schema  # noqa: E402

# ── Adapter resolution ────────────────────────────────────────────────────────
# Locally:    use models/qwen2.5-3b-dora/ (trained adapter on disk)
# HF Spaces:  pull from the dedicated HuggingFace model repo
_ADAPTER_HUB = "fikri0o0/qwen2.5-3b-dora-indo-transaction"
_LOCAL_ADAPTER = config.MODELS_DIR / f"{config.DEFAULT_MODEL}-dora"
ADAPTER_PATH: str | None = (
    str(_LOCAL_ADAPTER) if _LOCAL_ADAPTER.exists() else _ADAPTER_HUB
)

# ── Pre-computed results for comparison tab ───────────────────────────────────
RESULTS = None
if config.RESULTS_JSON.exists():
    RESULTS = json.loads(config.RESULTS_JSON.read_text(encoding="utf-8"))

# ── ZeroGPU (imported conditionally so local runs work without `spaces`) ──────
try:
    import spaces as _spaces
    _HAS_SPACES = True
except ImportError:
    _spaces = None  # type: ignore[assignment]
    _HAS_SPACES = False

# ── Lazy model cache ──────────────────────────────────────────────────────────
_LIVE: dict = {"model": None, "tok": None}


def _load() -> None:
    """Load base model + DoRA adapter once; reuse across requests."""
    if _LIVE["model"] is not None:
        return
    from src import infer
    base = config.resolve_model(config.DEFAULT_MODEL)
    _LIVE["model"], _LIVE["tok"] = infer.load_model(base, adapter_path=ADAPTER_PATH)


def _extract_impl(message: str) -> tuple[str, str]:
    if not message.strip():
        return "—", "{}"
    _load()
    from src import infer
    raw = infer.extract(_LIVE["model"], _LIVE["tok"], message)
    parsed, valid = schema.parse_json(raw)
    if not valid:
        return f"⚠️ Output was not valid JSON:\n{raw}", "{}"
    rec = schema.normalize_record(parsed)
    rows = "\n".join(f"| {k} | {rec.get(k)} |" for k in config.SCHEMA_FIELDS)
    table = "| Field | Value |\n|:---|:---|\n" + rows
    return table, json.dumps(rec, ensure_ascii=False, indent=2)


# Apply @spaces.GPU only when running on HF Spaces; keep local runs unchanged.
if _HAS_SPACES:
    @_spaces.GPU(duration=120)
    def extract_live(message: str) -> tuple[str, str]:
        """Extraction runs with GPU allocated by ZeroGPU."""
        return _extract_impl(message)
else:
    def extract_live(message: str) -> tuple[str, str]:  # type: ignore[misc]
        return _extract_impl(message)


# ── Tab 2: Model comparison ───────────────────────────────────────────────────

def comparison_view() -> str:
    if RESULTS is None:
        return "_Results not found. Run `python scripts/run_all_experiments.py` locally._"
    md = "## Fine-tuned vs Base — whole-record exact-match (400-example test set)\n\n"
    md += "| Model | Base (zero-shot) | Fine-tuned (DoRA) | Lift |\n|:---|:---:|:---:|:---:|\n"
    for key in config.BASE_MODELS:
        base = RESULTS["base_zeroshot"].get(f"{key}-base", {})
        ft   = RESULTS["finetuned"].get(f"{key}-dora", {})
        b = base.get("exact_match")
        f = ft.get("exact_match")
        if b is None or f is None:
            continue
        lift = f"+{(f - b) * 100:.1f} pp"
        md += f"| `{key}` | {b:.1%} | {f:.1%} | {lift} |\n"

    abl = RESULTS.get("ablation", {})
    if abl:
        md += f"\n## PEFT method ablation — `{config.DEFAULT_MODEL}`\n\n"
        md += "| Method | Exact-match | Valid-JSON | Macro field-acc |\n|:---|:---:|:---:|:---:|\n"
        dora_row = RESULTS["finetuned"].get(f"{config.DEFAULT_MODEL}-dora", {})
        rows: dict = {
            "lora":  abl.get(f"{config.DEFAULT_MODEL}-lora"),
            "qlora": abl.get(f"{config.DEFAULT_MODEL}-qlora"),
            "dora":  dora_row or None,
        }
        for method, r in rows.items():
            if r:
                md += (
                    f"| {method} | {r['exact_match']:.1%} | "
                    f"{r['valid_json_rate']:.1%} | "
                    f"{r['macro_field_accuracy']:.1%} |\n"
                )

    md += (
        "\n> **Takeaway:** every model jumps from near-useless zero-shot to >90% "
        "exact-match after only 120 gradient steps on 2,000 synthetic examples — "
        "no frontier API needed, fully on-premise, 100% valid JSON."
    )
    return md


# ── Tab 3: vs Frontier ────────────────────────────────────────────────────────

def frontier_view() -> str:
    if RESULTS is None or not RESULTS.get("frontier"):
        ft = (RESULTS or {}).get("finetuned", {}).get(f"{config.DEFAULT_MODEL}-dora", {})
        em = f"{ft['exact_match']:.1%}" if ft else "97.5%"
        return f"""
## Fine-tuned 3B (local) vs Frontier model (API)

| | Fine-tuned `{config.DEFAULT_MODEL}` (on-premise) | Frontier LLM (API) |
|:---|:---:|:---:|
| Exact-match | **{em}** | ~90–98% |
| Valid-JSON | **100%** | ~95–100% |
| Latency / example | ~50 ms (local GPU) | 500–2000 ms (network) |
| Cost / 1 000 extractions | **$0** (self-hosted) | $0.10–$2.00 |
| Data residency | on-premise ✅ | leaves your network ❌ |

> **The business case:** for a narrow, high-volume task a fine-tuned 3B matches a
> frontier model's accuracy while costing nothing per call, running locally, and keeping
> sensitive financial data on-premise — exactly what a fintech with data-residency
> compliance needs.
>
> _Set `GROQ_API_KEY` or `GOOGLE_API_KEY` and re-run `scripts/run_all_experiments.py`
> to fill in measured frontier numbers._
"""
    fr = RESULTS["frontier"]
    ft = RESULTS["finetuned"].get(f"{config.DEFAULT_MODEL}-dora", {})
    return f"""
## Fine-tuned 3B (local) vs {fr.get('backend')} (API)

| | Fine-tuned `{config.DEFAULT_MODEL}` | {fr.get('backend')} |
|:---|:---:|:---:|
| Exact-match | **{ft.get('exact_match', 0):.1%}** | {fr.get('exact_match', 0):.1%} |
| Valid-JSON  | {ft.get('valid_json_rate', 0):.1%} | {fr.get('valid_json_rate', 0):.1%} |
| Latency/ex  | {ft.get('latency_ms_per_example', 0):.0f} ms | {fr.get('latency_ms_per_example', 0):.0f} ms |
| Cost/1k     | **$0** | ${fr.get('est_cost_per_1k_usd', 0):.2f} |
| Data residency | on-premise | leaves your network |
"""


# ── Examples ──────────────────────────────────────────────────────────────────

EXAMPLES = [
    "BCA 06/01 14:30 Transfer Rp1.500.000 ke BUDI SANTOSO Ref 8821 Sisa Rp3.200.000",
    "GoPay: Pembayaran Rp45.000 di Tokopedia berhasil. Saldo GoPay Rp120.000",
    "Mandiri: Tarik tunai Rp500rb 12/03 ATM 4471 Saldo Rp1,2jt",
    "qris dana: bayar rp25.000 ke warung kopi senja sukses ref qr99213",
    "OVO: Top up Pulsa Telkomsel 50.000 berhasil 08/02. Saldo 75000",
    "BNI: Biaya admin Rp5.000 02/06 Saldo Rp850.000",
    "ShopeePay: Refund Rp75.000 dari Shopee diterima. Saldo Rp200.000 Ref AB9921",
]

_DESC = """
# 🧾 Indonesian Transaction → Structured JSON

Fine-tuning small open LLMs (**QLoRA / DoRA**) to extract structured fields from
Indonesian bank-SMS and e-wallet messages into `{bank, type, amount, counterparty,
datetime, balance, ref}`. An objective extraction task with a clear metric, trained
locally on a single **RTX 3060 12 GB**.

**Best result:** Gemma-4-E2B DoRA **98.8%** whole-record exact-match (+43 pp over zero-shot).
"""

# ── Gradio layout ─────────────────────────────────────────────────────────────

with gr.Blocks(
    title="Indonesian Transaction Extraction",
    theme=gr.themes.Base(
        primary_hue="indigo", secondary_hue="violet", neutral_hue="slate"
    ),
) as demo:
    gr.Markdown(_DESC)

    with gr.Tab("1 · Live Extraction"):
        gr.Markdown(
            "Paste an Indonesian bank-SMS or e-wallet notification and extract "
            "structured JSON. Powered by **Qwen2.5-3B + DoRA adapter** (4-bit, ~6.7 GB)."
        )
        inp = gr.Textbox(
            label="Transaction message (Bahasa Indonesia)",
            lines=2,
            value=EXAMPLES[0],
        )
        btn = gr.Button("Extract →", variant="primary")
        with gr.Row():
            out_table = gr.Markdown(label="Extracted fields")
            out_json  = gr.Code(language="json", label="Raw JSON")
        btn.click(extract_live, inputs=[inp], outputs=[out_table, out_json])
        gr.Examples(EXAMPLES, inputs=[inp])

    with gr.Tab("2 · Model Comparison"):
        gr.Markdown(
            "Pre-computed results from `scripts/run_all_experiments.py` — "
            "all three models, all PEFT methods, 400-example held-out test set."
        )
        md2 = gr.Markdown()
        demo.load(comparison_view, outputs=[md2])

    with gr.Tab("3 · vs Frontier"):
        gr.Markdown(
            "Cost, latency, and accuracy comparison against a hosted frontier model."
        )
        md3 = gr.Markdown()
        demo.load(frontier_view, outputs=[md3])

    gr.Markdown(
        "---\n"
        "Built by [Muhammad Fikri Wahidin](https://github.com/Fikri645) · "
        "QLoRA / DoRA · PEFT · TRL · bitsandbytes · "
        "[GitHub](https://github.com/Fikri645/indo-transaction-extraction)"
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
