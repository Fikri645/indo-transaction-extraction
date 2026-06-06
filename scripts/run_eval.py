"""
Evaluate a model on the test set: fine-tuned adapter, or base model zero-shot.

    python scripts/run_eval.py --model qwen2.5-3b --method dora      # fine-tuned
    python scripts/run_eval.py --model qwen2.5-3b --base-only        # zero-shot baseline
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config, infer, evaluate  # noqa: E402


def _read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=config.DEFAULT_MODEL, choices=list(config.BASE_MODELS))
    ap.add_argument("--method", default="dora", choices=config.PEFT_METHODS)
    ap.add_argument("--base-only", action="store_true", help="evaluate base model zero-shot")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    base = config.resolve_model(args.model)
    adapter = None if args.base_only else str(config.MODELS_DIR / f"{args.model}-{args.method}")
    tag = f"{args.model}-base" if args.base_only else f"{args.model}-{args.method}"

    test = _read_jsonl(config.TEST_JSONL)
    if args.limit:
        test = test[:args.limit]
    messages = [r["message"] for r in test]
    golds = [r["record"] for r in test]

    print(f"[eval] {tag} on {len(test)} examples …")
    model, tok = infer.load_model(base, adapter_path=adapter)
    t0 = time.time()
    preds = infer.batch_extract(model, tok, messages)
    elapsed = time.time() - t0

    metrics = evaluate.score_predictions(golds, preds)
    metrics["latency_ms_per_example"] = round(elapsed / len(test) * 1000, 1)
    metrics["tag"] = tag
    print(evaluate.pretty(metrics))
    print(f"  latency: {metrics['latency_ms_per_example']} ms/ex (local GPU)")

    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out = config.REPORTS_DIR / f"eval_{tag}.json"
    out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"[eval] saved {out.name}")


if __name__ == "__main__":
    main()
