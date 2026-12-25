"""Pronunciator core package."""

import os
from pathlib import Path

# Keep Hugging Face model cache and NLTK data off C: on Windows when D:\ exists
if Path("D:/").exists():
    os.environ.setdefault("HF_HOME", "D:/hf_cache")
    os.environ.setdefault("NLTK_DATA", "D:/nltk_data")
