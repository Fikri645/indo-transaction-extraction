"""Generate train/valid/test JSONL datasets. Run once."""
import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config, synth  # noqa: E402


def _write(rows, path):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    splits = [
        ("train", config.N_TRAIN, config.SEED, config.TRAIN_JSONL),
        ("valid", config.N_VALID, config.SEED + 1, config.VALID_JSONL),
        ("test", config.N_TEST, config.SEED + 2, config.TEST_JSONL),
    ]
    for name, n, seed, path in splits:
        rows = synth.generate_dataset(n, seed)
        _write(rows, path)
        print(f"[data] {name}: {len(rows)} rows -> {path.name}")

    # type distribution sanity
    from collections import Counter
    train = synth.generate_dataset(config.N_TRAIN, config.SEED)
    dist = Counter(r["record"]["type"] for r in train)
    print("[data] type distribution:", dict(dist))


if __name__ == "__main__":
    main()
