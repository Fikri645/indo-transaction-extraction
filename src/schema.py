"""
Schema utilities: robustly parse model output into a record, normalise fields,
and compare records field-by-field for objective scoring.

Normalisation is what makes evaluation fair: "Rp 1.500.000", "1500000", and
"1,500,000" all collapse to the integer 1500000; "Transfer" and "transfer" to
the same enum; missing/empty/"-"/"null" all collapse to None.
"""
from __future__ import annotations

import json
import re

from src import config

_NULLISH = {"", "-", "null", "none", "n/a", "na", "tidak ada", "nan"}


def parse_amount(value) -> int | None:
    """Coerce a money-like value to an integer Rupiah amount."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return int(value)
    s = str(value).lower().replace("rp", "").strip()
    if s in _NULLISH:
        return None
    # strip currency separators (.,space) — Indonesian uses . as thousands sep
    digits = re.sub(r"[^\d]", "", s)
    return int(digits) if digits else None


def _norm_str(value) -> str | None:
    if value is None:
        return None
    s = str(value).strip()
    if s.lower() in _NULLISH:
        return None
    # collapse internal whitespace, casefold for comparison-friendliness
    return re.sub(r"\s+", " ", s)


def _norm_type(value) -> str | None:
    s = _norm_str(value)
    if s is None:
        return None
    s = s.lower()
    return s if s in config.TXN_TYPES else s  # keep as-is; scoring is exact


def normalize_record(d: dict) -> dict:
    """Return a record with all schema fields, normalised, missing -> None."""
    d = d or {}
    out = {
        "bank": _norm_str(d.get("bank")),
        "type": _norm_type(d.get("type")),
        "amount": parse_amount(d.get("amount")),
        "counterparty": _norm_str(d.get("counterparty")),
        "datetime": _norm_str(d.get("datetime")),
        "balance": parse_amount(d.get("balance")),
        "ref": _norm_str(d.get("ref")),
    }
    return out


_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


def parse_json(text: str):
    """
    Extract the first JSON object from raw model output. Tolerates markdown
    fences and trailing prose. Returns (record_or_None, is_valid_json).
    """
    if not text:
        return None, False
    # strip ```json fences
    cleaned = re.sub(r"```(?:json)?", "", text).strip()
    try:
        return json.loads(cleaned), True
    except Exception:
        pass
    m = _JSON_RE.search(cleaned)
    if m:
        try:
            return json.loads(m.group(0)), True
        except Exception:
            return None, False
    return None, False


def field_equal(gold_val, pred_val, field: str) -> bool:
    """Compare one normalised field. Strings compared case-insensitively."""
    if field in ("amount", "balance"):
        return gold_val == pred_val
    if gold_val is None or pred_val is None:
        return gold_val == pred_val
    return str(gold_val).casefold() == str(pred_val).casefold()


def record_to_json(record: dict) -> str:
    """Canonical compact JSON string for a record (training targets)."""
    ordered = {k: record.get(k) for k in config.SCHEMA_FIELDS}
    return json.dumps(ordered, ensure_ascii=False)
