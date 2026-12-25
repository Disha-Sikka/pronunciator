"""Audio loading, resampling, VAD silence trimming, and quality checks."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from src.config import AudioConfig


@dataclass
class ProcessedAudio:
    samples: np.ndarray  # float32, mono, target_sample_rate
    sample_rate: int
    raw_duration_s: float
    trimmed_duration_s: float
    rms: float
    peak: float


def trim_silence_energy(
    samples: np.ndarray,
    sample_rate: int,
    top_db: float = 28.0,
    pad_ms: int = 80,
    frame_ms: float = 20.0,
    hop_ms: float = 10.0,
) -> np.ndarray:
    """Trim leading and trailing silence using frame-level RMS energy."""
    if len(samples) == 0:
        return samples

    frame_len = max(1, int(sample_rate * frame_ms / 1000.0))
    hop_len = max(1, int(sample_rate * hop_ms / 1000.0))

    if len(samples) <= frame_len:
        return samples

    # Compute RMS per frame
    frames = []
    for start in range(0, len(samples) - frame_len + 1, hop_len):
        chunk = samples[start : start + frame_len]
        frames.append(np.sqrt(np.mean(chunk * chunk) + 1e-12))
    rms_env = np.asarray(frames, dtype=np.float32)

    peak_rms = float(np.max(rms_env))
    if peak_rms <= 1e-8:
        return samples

    threshold = peak_rms * (10.0 ** (-top_db / 20.0))
    active = np.where(rms_env >= threshold)[0]
    if len(active) == 0:
        return samples

    pad_samples = int(sample_rate * pad_ms / 1000.0)
    start_sample = max(0, int(active[0]) * hop_len - pad_samples)
    end_sample = min(len(samples), int(active[-1]) * hop_len + frame_len + pad_samples)
    return samples[start_sample:end_sample]


def _resample_if_needed(samples: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr:
        return samples
    from math import gcd

    divisor = gcd(orig_sr, target_sr)
    up = target_sr // divisor
    down = orig_sr // divisor
    return resample_poly(samples, up, down).astype(np.float32)


def load_and_preprocess_audio(
    source: str | Path | BinaryIO,
    audio_cfg: AudioConfig,
    min_seconds: float = 0.15,
    max_seconds: float = 6.0,
) -> ProcessedAudio:
    """Read WAV/FLAC/OGG audio, convert to 16kHz mono float32, trim silence, and validate."""
    data, orig_sr = sf.read(source, dtype="float32", always_2d=True)
    if data.size == 0:
        raise ValueError("Audio file is empty.")

    # Convert to mono by averaging channels
    mono = np.mean(data, axis=1).astype(np.float32)
    raw_duration_s = float(len(mono) / orig_sr)

    if raw_duration_s > max_seconds * 2.0:
        raise ValueError(
            f"Recording is too long ({raw_duration_s:.1f}s). Please keep single words under {max_seconds:.1f}s."
        )

    mono = _resample_if_needed(mono, orig_sr, audio_cfg.target_sample_rate)

    # Remove DC offset
    mono = mono - float(np.mean(mono))

    overall_rms = float(np.sqrt(np.mean(mono * mono) + 1e-12))
    if overall_rms < audio_cfg.min_rms:
        raise ValueError("Audio is too quiet or silent. Please speak closer to the microphone.")

    if audio_cfg.vad_trim_enabled:
        trimmed = trim_silence_energy(
            mono,
            sample_rate=audio_cfg.target_sample_rate,
            top_db=audio_cfg.vad_top_db,
            pad_ms=audio_cfg.vad_pad_ms,
        )
    else:
        trimmed = mono

    trimmed_duration_s = float(len(trimmed) / audio_cfg.target_sample_rate)
    if trimmed_duration_s < min_seconds:
        raise ValueError(
            f"Detected speech is too short ({trimmed_duration_s:.2f}s). Please say the full word clearly."
        )
    if trimmed_duration_s > max_seconds:
        raise ValueError(
            f"Detected speech is too long ({trimmed_duration_s:.2f}s) for a single word."
        )

    peak = float(np.max(np.abs(trimmed)))
    if peak > 1e-6:
        # Normalize peak to 0.95 for consistent acoustic model input
        trimmed = (trimmed / peak * 0.95).astype(np.float32)

    rms = float(np.sqrt(np.mean(trimmed * trimmed) + 1e-12))
    return ProcessedAudio(
        samples=trimmed,
        sample_rate=audio_cfg.target_sample_rate,
        raw_duration_s=raw_duration_s,
        trimmed_duration_s=trimmed_duration_s,
        rms=rms,
        peak=float(np.max(np.abs(trimmed))),
    )
