"""Tests for schema parsing + normalisation + scoring helpers."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import schema, config


def test_parse_amount_variants():
    assert schema.parse_amount("Rp1.500.000") == 1500000
    assert schema.parse_amount("Rp 1.500.000") == 1500000
    assert schema.parse_amount("1500000") == 1500000
    assert schema.parse_amount("IDR 250.000") == 250000
    assert schema.parse_amount(75000) == 75000
    assert schema.parse_amount(None) is None
    assert schema.parse_amount("-") is None
    assert schema.parse_amount("null") is None


def test_parse_json_plain():
    rec, valid = schema.parse_json('{"bank": "BCA", "amount": 1500000}')
    assert valid and rec["bank"] == "BCA"


def test_parse_json_with_fences_and_prose():
    text = 'Here is the result:\n```json\n{"bank": "GoPay", "amount": 45000}\n```'
    rec, valid = schema.parse_json(text)
    assert valid and rec["bank"] == "GoPay" and rec["amount"] == 45000


def test_parse_json_invalid():
    rec, valid = schema.parse_json("not json at all")
    assert rec is None and valid is False


def test_normalize_record_fills_all_fields():
    rec = schema.normalize_record({"bank": "BCA", "amount": "Rp1.000.000"})
    assert set(rec.keys()) == set(config.SCHEMA_FIELDS)
    assert rec["amount"] == 1000000
    assert rec["counterparty"] is None


def test_field_equal_casefold_and_amount():
    assert schema.field_equal("transfer", "Transfer", "type")
    assert schema.field_equal("Budi", "budi", "counterparty")
    assert schema.field_equal(1500000, 1500000, "amount")
    assert not schema.field_equal(1500000, 1500001, "amount")
    assert schema.field_equal(None, None, "ref")
    assert not schema.field_equal("x", None, "ref")


def test_record_to_json_roundtrip():
    rec = {"bank": "BCA", "type": "transfer", "amount": 1500000,
           "counterparty": "Budi", "datetime": None, "balance": None, "ref": "8821"}
    js = schema.record_to_json(rec)
    parsed, valid = schema.parse_json(js)
    assert valid
    assert schema.normalize_record(parsed)["amount"] == 1500000
