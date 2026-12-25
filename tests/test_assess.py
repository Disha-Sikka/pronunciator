"""Unit tests for end-to-end assessment handling and pinned config."""

import io

import numpy as np
import soundfile as sf

from src.aligner import AccentAwareAligner
from src.assess import PronunciationAssessor
from src.config import load_config
from src.recognizer import RecognitionResult


def _make_tone_wav() -> io.BytesIO:
    sr = 16000
    t = np.linspace(0, 0.4, int(sr * 0.4), endpoint=False, dtype=np.float32)
    tone = 0.2 * np.sin(2 * np.pi * 440.0 * t)
    buf = io.BytesIO()
    sf.write(buf, tone, sr, format="WAV", subtype="PCM_16")
    buf.seek(0)
    return buf


def _make_assessor_with_phonemes(phonemes: list[str]) -> PronunciationAssessor:
    cfg = load_config()
    assessor = object.__new__(PronunciationAssessor)
    assessor.cfg = cfg
    assessor.aligner = AccentAwareAligner(cfg)

    class DummyRecognizer:
        def recognize(self, samples, sample_rate=16000, restrict_vocab=None):
            return RecognitionResult(
                raw_ipa_string="".join(phonemes),
                phonemes=phonemes,
                token_confidences=[0.95] * len(phonemes),
                device_used="cpu",
                latency_ms=1.0,
                vocab_restricted=True,
            )

    assessor.recognizer = DummyRecognizer()
    return assessor


def test_assess_returns_not_recognized_when_model_hears_nothing():
    assessor = _make_assessor_with_phonemes([])
    report = assessor.assess("vine", _make_tone_wav())
    assert report.alignment.status == "not_recognized"
    assert report.alignment.not_recognized is True
    assert report.alignment.alignment == []
    assert report.alignment.message == "That didn't sound like vine. Try again."


def test_assess_returns_not_recognized_when_sounds_unrelated():
    assessor = _make_assessor_with_phonemes(["b", "ɑː", "ɡ", "z"])
    report = assessor.assess("ship", _make_tone_wav())
    assert report.alignment.status == "not_recognized"
    assert report.alignment.not_recognized is True
    assert report.alignment.alignment == []
    assert report.alignment.message == "That didn't sound like ship. Try again."


def test_model_revision_is_pinned():
    cfg = load_config()
    assert cfg.model.revision
    assert len(cfg.model.revision) == 40
