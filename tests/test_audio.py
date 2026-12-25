"""Unit tests for audio preprocessing and validation."""

import io
import numpy as np
import pytest
import soundfile as sf

from src.audio import load_and_preprocess_audio
from src.config import AudioConfig


def _make_wav_bytes(samples: np.ndarray, sr: int = 16000) -> io.BytesIO:
    buf = io.BytesIO()
    sf.write(buf, samples, sr, format="WAV", subtype="PCM_16")
    buf.seek(0)
    return buf


def test_silent_audio_is_rejected():
    silence = np.zeros(16000, dtype=np.float32)
    with pytest.raises(ValueError, match="quiet or silent"):
        load_and_preprocess_audio(_make_wav_bytes(silence), AudioConfig())


def test_vad_trims_leading_and_trailing_silence():
    sr = 16000
    t = np.linspace(0, 0.4, int(sr * 0.4), endpoint=False, dtype=np.float32)
    tone = 0.2 * np.sin(2 * np.pi * 440.0 * t)
    padded = np.concatenate([np.zeros(sr, dtype=np.float32), tone, np.zeros(sr, dtype=np.float32)])

    processed = load_and_preprocess_audio(_make_wav_bytes(padded, sr), AudioConfig())
    assert processed.raw_duration_s == pytest.approx(2.4, abs=0.05)
    assert processed.trimmed_duration_s < 0.8
    assert processed.trimmed_duration_s >= 0.35


def test_resamples_48khz_to_16khz():
    sr = 48000
    t = np.linspace(0, 0.5, int(sr * 0.5), endpoint=False, dtype=np.float32)
    tone = 0.25 * np.sin(2 * np.pi * 300.0 * t)
    processed = load_and_preprocess_audio(_make_wav_bytes(tone, sr), AudioConfig())
    assert processed.sample_rate == 16000
    assert abs(len(processed.samples) - 8000) < 50
