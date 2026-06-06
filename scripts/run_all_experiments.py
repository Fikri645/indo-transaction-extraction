"""
Run the full comparison and consolidate results.json for the app/README.

  1. Base-model zero-shot baselines (every model, no training)
  2. DoRA fine-tune + eval for every model        (multi-model comparison)
  3. LoRA / QLoRA / DoRA ablation on the best model (method comparison)
  4. Optional frontier-model baseline (if an API key is set)

Resumable: skips any adapter that already exists.

    python scripts/run_all_experiments.py
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config, evaluate, frontier  # noqa: E402

PY = sys.executable


def _read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def _sft(model, method):
    out = config.MODELS_DIR / f"{model}-{method}"
    if (out / "adapter_config.json").exists():
        print(f"[skip] {model}-{method} already trained")
        return
    subprocess.run([PY, str(ROOT / "scripts" / "run_sft.py"),
                    "--model", model, "--method", method], check=True)


def _eval(model, method=None, base_only=False):
    args = [PY, str(ROOT / "scripts" / "run_eval.py"), "--model", model]
    if base_only:
        args.append("--base-only")
    else:
        args += ["--method", method]
    subprocess.run(args, check=True)


def main():
    results = {"base_zeroshot": {}, "finetuned": {}, "ablation": {}, "frontier": None}

    # 1. Base zero-shot + 2. DoRA fine-tune, per model
    for model in config.BASE_MODELS:
        _eval(model, base_only=True)
        _sft(model, "dora")
        _eval(model, method="dora")

    # 3. Method ablation on the default model
    for method in ("lora", "qlora"):   # dora already trained above
        _sft(config.DEFAULT_MODEL, method)
        _eval(config.DEFAULT_MODEL, method=method)

    # Collect saved eval JSONs
    for p in sorted(config.REPORTS_DIR.glob("eval_*.json")):
        m = json.loads(p.read_text(encoding="utf-8"))
        tag = m["tag"]
        if tag.endswith("-base"):
            results["base_zeroshot"][tag] = m
        elif tag.startswith(config.DEFAULT_MODEL) and not tag.endswith("dora"):
            results["ablation"][tag] = m
        else:
            results["finetuned"][tag] = m

    # 4. Optional frontier baseline
    backend = frontier.available()
    if backend:
        print(f"[frontier] running {backend} baseline …")
        test = _read_jsonl(config.TEST_JSONL)
        preds, info = frontier.run_frontier([r["message"] for r in test])
        if preds is not None:
            metrics = evaluate.score_predictions([r["record"] for r in test], preds)
            metrics.update(info)
            results["frontier"] = metrics
    else:
        print("[frontier] no API key (GROQ_API_KEY / GOOGLE_API_KEY) — skipping")

    config.RESULTS_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n[all] consolidated -> {config.RESULTS_JSON}")


if __name__ == "__main__":
    main()
