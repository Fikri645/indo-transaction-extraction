"""
Central configuration — paths, extraction schema, models, training defaults.

Project: fine-tune small open LLMs to extract structured JSON from Indonesian
financial transaction messages (SMS banking + e-wallet notifications).
"""
from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────
ROOT        = Path(__file__).resolve().parents[1]
DATA_DIR    = ROOT / "data"
MODELS_DIR  = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

TRAIN_JSONL = DATA_DIR / "train.jsonl"
VALID_JSONL = DATA_DIR / "valid.jsonl"
TEST_JSONL  = DATA_DIR / "test.jsonl"
RESULTS_JSON = REPORTS_DIR / "results.json"

# ── Extraction schema ───────────────────────────────────────────────────────
# The model must emit a JSON object with exactly these keys. Values are
# normalised before field-level scoring (see src/schema.py).
SCHEMA_FIELDS = [
    "bank",          # issuer: BCA, Mandiri, BNI, BRI, GoPay, OVO, DANA, ShopeePay, ...
    "type",          # normalised enum (see TXN_TYPES)
    "amount",        # integer Rupiah, no separators
    "counterparty",  # recipient / merchant name (string or null)
    "datetime",      # raw date/time string as it appears (string or null)
    "balance",       # integer Rupiah remaining (or null)
    "ref",           # reference / transaction id (string or null)
]

# Normalised transaction-type vocabulary
TXN_TYPES = [
    "transfer",    # transfer to another account/person
    "payment",     # bill / merchant payment
    "purchase",    # card / online purchase
    "topup",       # wallet / pulsa top-up
    "withdrawal",  # cash withdrawal (ATM / tarik tunai)
    "qris",        # QRIS scan payment
    "admin_fee",   # admin / service fee charge
    "refund",      # refund / reversal
]

# ── Models to compare (all open-access, all fit a 12 GB GPU with 4-bit QLoRA) ─
# Three different vendors for a fair cross-family comparison. (Llama-3.2-3B was
# the obvious 4th but is gated on HF; Phi-3.5-mini is the open Microsoft stand-in.)
BASE_MODELS = {
    "qwen2.5-3b": "Qwen/Qwen2.5-3B-Instruct",       # Alibaba, 3B
    "gemma4-e2b": "google/gemma-4-E2B-it",          # Google, Gemma 4 E2B (~2B effective)
    "phi3.5-mini": "microsoft/Phi-3.5-mini-instruct",  # Microsoft, 3.8B
}
DEFAULT_MODEL = "qwen2.5-3b"

# Local snapshot dir (populated by scripts/download_models.py). These repos use
# HuggingFace Xet storage; the `hf_xet` package is required or weight downloads
# hang. We snapshot to plain local dirs to avoid Windows symlink/cache issues.
_LOCAL_MODELS_ROOT = Path("D:/models")


def resolve_model(key_or_id: str) -> str:
    """Return a local snapshot dir if present, else the HuggingFace repo id."""
    repo_id = BASE_MODELS.get(key_or_id, key_or_id)
    local = _LOCAL_MODELS_ROOT / repo_id.split("/")[-1]
    return str(local) if local.exists() else repo_id

# Frontier baselines (prompted, via API) for the head-to-head comparison
FRONTIER_MODELS = {
    "gemini-flash": "gemini-2.0-flash",      # Google AI Studio free tier
    "groq-llama": "llama-3.3-70b-versatile",  # Groq free tier
}

# ── Training defaults (QLoRA + DoRA) ────────────────────────────────────────
SEED = 42
MAX_SEQ_LEN = 448   # messages + JSON fit comfortably; shorter = faster on a 3060

LORA_R = 16
LORA_ALPHA = 16
LORA_DROPOUT = 0.05
# Target all linear projections (attention + MLP) — the 2026 default
LORA_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj",
                       "gate_proj", "up_proj", "down_proj"]

# The synthetic task converges fast (Qwen reaches ~1e-4 loss). On a single
# RTX 3060 a 3B–5B run is ~20–80s/step, so we cap total steps to keep every run
# to a sane wall-clock while still reaching convergence on this narrow task.
TRAIN_EPOCHS = 1
TRAIN_MAX_STEPS = 120        # ~960 examples at batch 8 — plenty for this task
BATCH_SIZE = 8               # fits Gemma 4's heavier (multimodal) base in 12 GB
GRAD_ACCUM = 1
LEARNING_RATE = 2e-4
WARMUP_RATIO = 0.05

# Method variants for the ablation study
PEFT_METHODS = ["lora", "qlora", "dora"]

# ── Dataset synthesis ───────────────────────────────────────────────────────
N_TRAIN = 2000
N_VALID = 300
N_TEST = 400

# ── MLflow ──────────────────────────────────────────────────────────────────
MLFLOW_EXPERIMENT = "indo-transaction-extraction"

# ── Prompt ──────────────────────────────────────────────────────────────────
SYSTEM_PROMPT = (
    "Anda adalah sistem ekstraksi informasi transaksi keuangan. "
    "Dari pesan transaksi Bahasa Indonesia, keluarkan SATU objek JSON dengan "
    "kunci persis: bank, type, amount, counterparty, datetime, balance, ref. "
    "type harus salah satu dari: transfer, payment, purchase, topup, withdrawal, "
    "qris, admin_fee, refund. amount dan balance berupa angka bulat tanpa pemisah "
    "(null jika tidak ada). Field yang tidak ada bernilai null. "
    "Jawab HANYA dengan JSON, tanpa penjelasan."
)


def build_prompt(message: str) -> str:
    """User-turn content for a transaction message."""
    return f"Pesan transaksi:\n{message}\n\nJSON:"


def build_messages(message: str, completion: str | None = None):
    """
    Build the chat turns. The system prompt is folded into the user turn so the
    exact same format works across every model — including Gemma, whose chat
    template rejects a separate `system` role.
    """
    user = SYSTEM_PROMPT + "\n\n" + build_prompt(message)
    msgs = [{"role": "user", "content": user}]
    if completion is not None:
        msgs.append({"role": "assistant", "content": completion})
    return msgs
