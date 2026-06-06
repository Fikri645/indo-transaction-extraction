"""
Objective evaluation for structured extraction.

Because every field has a single correct value, we score with hard,
unambiguous metrics — no fuzzy LLM-judging needed:

  - valid_json_rate : fraction of outputs that parse as JSON at all
  - field accuracy  : per-field exact-match (after normalisation)
  - exact_match     : fraction where ALL seven fields are correct
"""
from __future__ import annotations

from src import config, schema


def score_predictions(gold_records: list[dict], pred_texts: list[str]) -> dict:
    """
    gold_records: list of gold record dicts.
    pred_texts:   list of raw model output strings.
    Returns a metrics dict including per-field accuracy.
    """
    n = len(gold_records)
    assert n == len(pred_texts), "length mismatch"

    valid = 0
    field_correct = {f: 0 for f in config.SCHEMA_FIELDS}
    exact = 0

    for gold_raw, text in zip(gold_records, pred_texts):
        gold = schema.normalize_record(gold_raw)
        parsed, is_valid = schema.parse_json(text)
        if is_valid and isinstance(parsed, dict):
            valid += 1
            pred = schema.normalize_record(parsed)
        else:
            pred = schema.normalize_record({})  # all-null → wrong fields counted

        all_match = True
        for f in config.SCHEMA_FIELDS:
            if schema.field_equal(gold[f], pred[f], f):
                field_correct[f] += 1
            else:
                all_match = False
        if all_match and is_valid:
            exact += 1

    field_acc = {f: round(field_correct[f] / n, 4) for f in config.SCHEMA_FIELDS}
    macro = round(sum(field_acc.values()) / len(field_acc), 4)

    return {
        "n": n,
        "valid_json_rate": round(valid / n, 4),
        "exact_match": round(exact / n, 4),
        "macro_field_accuracy": macro,
        "field_accuracy": field_acc,
    }


def pretty(metrics: dict) -> str:
    lines = [
        f"  valid JSON:    {metrics['valid_json_rate']:.1%}",
        f"  exact match:   {metrics['exact_match']:.1%}",
        f"  macro field:   {metrics['macro_field_accuracy']:.1%}",
        "  per-field:     " + "  ".join(
            f"{f}={a:.0%}" for f, a in metrics["field_accuracy"].items()),
    ]
    return "\n".join(lines)
