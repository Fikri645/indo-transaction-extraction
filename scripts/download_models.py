"""
Pre-download the base models to local snapshot dirs (D:/models/...).

These repos use HuggingFace Xet storage, which REQUIRES the `hf_xet` package —
without it the safetensors downloads hang silently. We snapshot to plain local
directories to sidestep Windows symlink/cache issues entirely.

    python scripts/download_models.py
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from huggingface_hub import snapshot_download  # noqa: E402

from src import config  # noqa: E402


def main():
    for key, repo_id in config.BASE_MODELS.items():
        local = config._LOCAL_MODELS_ROOT / repo_id.split("/")[-1]
        if (local / "config.json").exists() and any(local.glob("*.safetensors")):
            print(f"[models] {key}: already present")
            continue
        print(f"[models] downloading {repo_id} -> {local}")
        t0 = time.time()
        snapshot_download(repo_id, local_dir=str(local))
        print(f"[models] {key}: done in {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
