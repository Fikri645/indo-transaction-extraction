"""
Fine-tune one base model with one PEFT method.

    python scripts/run_sft.py --model qwen2.5-3b --method dora
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config, train  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=config.DEFAULT_MODEL, choices=list(config.BASE_MODELS))
    ap.add_argument("--method", default="dora", choices=config.PEFT_METHODS)
    ap.add_argument("--epochs", type=int, default=config.TRAIN_EPOCHS)
    ap.add_argument("--max-steps", type=int, default=config.TRAIN_MAX_STEPS)
    args = ap.parse_args()

    base = config.resolve_model(args.model)
    out = config.MODELS_DIR / f"{args.model}-{args.method}"
    out.mkdir(parents=True, exist_ok=True)

    print(f"[sft] {args.model} ({base}) | method={args.method} | epochs={args.epochs}")
    t0 = time.time()
    train.train_sft(base, args.method, str(out),
                    max_steps=args.max_steps, epochs=args.epochs)
    print(f"[sft] done in {(time.time()-t0)/60:.1f} min -> {out}")


if __name__ == "__main__":
    main()
