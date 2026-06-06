"""Tests for the extraction scoring harness."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import evaluate, schema


def _gold():
    return {"bank": "BCA", "type": "transfer", "amount": 1500000,
            "counterparty": "Budi", "datetime": "06/01", "balance": 3200000, "ref": "8821"}


def test_perfect_prediction_scores_one():
    gold = _gold()
    pred = schema.record_to_json(gold)
    m = evaluate.score_predictions([gold], [pred])
    assert m["valid_json_rate"] == 1.0
    assert m["exact_match"] == 1.0
    assert m["macro_field_accuracy"] == 1.0


def test_invalid_json_counts_as_wrong():
    gold = _gold()
    m = evaluate.score_predictions([gold], ["totally broken output"])
    assert m["valid_json_rate"] == 0.0
    assert m["exact_match"] == 0.0


def test_partial_fields_scored_per_field():
    gold = _gold()
    # correct except amount
    pred = dict(gold); pred["amount"] = 999
    import json
    m = evaluate.score_predictions([gold], [json.dumps(pred)])
    assert m["exact_match"] == 0.0          # one field wrong -> not exact
    assert m["field_accuracy"]["bank"] == 1.0
    assert m["field_accuracy"]["amount"] == 0.0
    assert m["macro_field_accuracy"] > 0.8  # 6 of 7 right


def test_amount_string_normalised_before_compare():
    gold = _gold()
    pred = dict(gold); pred["amount"] = "Rp1.500.000"
    import json
    m = evaluate.score_predictions([gold], [json.dumps(pred, ensure_ascii=False)])
    assert m["field_accuracy"]["amount"] == 1.0  # normalisation makes them equal
