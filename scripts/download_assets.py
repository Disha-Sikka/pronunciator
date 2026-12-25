"""Pre-download NLTK corpora (for g2p_en) and the pinned Hugging Face model."""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import src  # noqa: E402, F401  (sets HF_HOME / NLTK_DATA defaults before importing nltk/hf)
import nltk  # noqa: E402
from huggingface_hub import snapshot_download  # noqa: E402
from transformers import Wav2Vec2FeatureExtractor  # noqa: E402

from src.config import load_config  # noqa: E402

NLTK_PACKAGES = (
    "averaged_perceptron_tagger",
    "averaged_perceptron_tagger_eng",
    "cmudict",
)


def download_nltk_assets() -> None:
    download_dir = os.environ.get("NLTK_DATA")
    for pkg in NLTK_PACKAGES:
        print(f"Downloading NLTK package '{pkg}'...")
        nltk.download(pkg, download_dir=download_dir, quiet=False)

    # Verify g2p_en runs cleanly without further network downloads
    from g2p_en import G2p

    g2p = G2p()
    _ = g2p("pronunciator")
    print("Verified g2p_en OOV fallback is ready.")


def download_hf_model() -> None:
    cfg = load_config()
    model_id = cfg.model.model_id
    revision = cfg.model.revision
    print(f"Downloading Hugging Face model '{model_id}' (revision={revision or 'latest'})...")
    kwargs = {"revision": revision} if revision else {}
    Wav2Vec2FeatureExtractor.from_pretrained(model_id, **kwargs)
    snapshot_path = snapshot_download(repo_id=model_id, revision=revision)
    print(f"Model cached at: {snapshot_path}")


def main() -> int:
    download_nltk_assets()
    download_hf_model()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
