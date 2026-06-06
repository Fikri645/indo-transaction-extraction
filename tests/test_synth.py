"""Tests for the synthetic dataset generator — labels must be exact + consistent."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import synth, config, schema


def test_amount_always_present_and_in_message():
    rows = synth.generate_dataset(300, seed=7)
    for r in rows:
        # every transaction has an amount label
        assert r["record"]["amount"] is not None
        # the gold record is valid against the schema
        rec = schema.normalize_record(r["record"])
        assert set(rec.keys()) == set(config.SCHEMA_FIELDS)


def test_types_are_in_vocabulary():
    rows = synth.generate_dataset(300, seed=7)
    for r in rows:
        assert r["record"]["type"] in config.TXN_TYPES


def test_dataset_is_unique_and_sized():
    rows = synth.generate_dataset(200, seed=3)
    assert len(rows) == 200
    assert len({r["message"] for r in rows}) == 200


def test_deterministic_with_seed():
    a = synth.generate_dataset(50, seed=11)
    b = synth.generate_dataset(50, seed=11)
    assert [r["message"] for r in a] == [r["message"] for r in b]


def test_withdrawal_has_no_counterparty():
    rows = synth.generate_dataset(500, seed=1)
    for r in rows:
        if r["record"]["type"] == "withdrawal":
            assert r["record"]["counterparty"] is None
