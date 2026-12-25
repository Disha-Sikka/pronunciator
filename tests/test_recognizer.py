"""Unit tests for recognizer CTC decoding, logit masking, and CUDA OOM fallback."""

import numpy as np
import torch

from src.config import ModelConfig
from src.recognizer import PhonemeRecognizer


def _make_dummy_recognizer(allowed_tokens=None):
    rec = object.__new__(PhonemeRecognizer)
    rec.cfg = ModelConfig(allowed_ipa_tokens=allowed_tokens or ["θ", "ɪ", "ŋ", "k", "t"])
    rec.model_id = "dummy"
    rec.vocab = {" ": 0, "[PAD]": 1, "θ": 2, "ɪ": 3, "ŋ": 4, "k": 5, "t": 6, "tɕ": 7}
    rec.id_to_token = {v: k for k, v in rec.vocab.items()}
    rec.blank_ids = {0, 1}
    rec.allowed_tokens = set(rec.cfg.allowed_ipa_tokens)
    rec.allowed_mask = rec._build_allowed_mask()
    rec.device = "cpu"
    rec.dtype = torch.float32
    rec.fallback_reason = None
    return rec


def test_ctc_decode_merges_repeats_and_strips_blanks():
    rec = _make_dummy_recognizer()

    # Build synthetic logits (T=8, V=8) predicting: [PAD], θ, θ, [PAD], ɪ, ŋ, k, k
    logits = torch.full((1, 8, 8), -10.0)
    seq = [1, 2, 2, 1, 3, 4, 5, 5]
    for t, tok_id in enumerate(seq):
        logits[0, t, tok_id] = 10.0

    raw, phonemes, confs, raw_vocab = rec._decode_ctc(logits)
    assert raw == "θɪŋk"
    assert phonemes == ["θ", "ɪ", "ŋ", "k"]
    assert raw_vocab == ["θ", "ɪ", "ŋ", "k"]
    assert len(confs) == 4
    assert all(c > 0.99 for c in confs)


def test_vocab_mask_blocks_foreign_token_and_logs_it():
    rec = _make_dummy_recognizer(allowed_tokens=["θ", "ɪ", "ŋ", "k", "t"])

    class FakeFE:
        def __call__(self, samples, sampling_rate, return_tensors, padding):
            return {"input_values": torch.zeros((1, 1600), dtype=torch.float32)}

    class FakeModel:
        def __call__(self, x):
            logits = torch.full((1, 4, 8), -5.0)
            # Frame 0: foreign token tɕ highest (10.0), allowed 't' second-highest (4.0)
            logits[0, 0, 7] = 10.0
            logits[0, 0, 6] = 4.0
            logits[0, 1, 3] = 10.0  # ɪ
            logits[0, 2, 4] = 10.0  # ŋ
            logits[0, 3, 5] = 10.0  # k
            out = type("Out", (), {})()
            out.logits = logits
            return out

    rec.feature_extractor = FakeFE()
    rec.model = FakeModel()

    res = rec.recognize(np.zeros(1600, dtype=np.float32), restrict_vocab=True)
    assert res.vocab_restricted is True
    assert res.foreign_tokens_unrestricted == ["tɕ"]
    assert res.unrestricted_phonemes == ["tɕ", "ɪ", "ŋ", "k"]
    assert res.restricted_phonemes == ["t", "ɪ", "ŋ", "k"]
    assert res.phonemes == ["t", "ɪ", "ŋ", "k"]


def test_cuda_oom_demotes_to_cpu(monkeypatch):
    rec = _make_dummy_recognizer(allowed_tokens=["a"])
    rec.vocab = {"[PAD]": 0, "a": 1}
    rec.id_to_token = {0: "[PAD]", 1: "a"}
    rec.blank_ids = {0}
    rec.allowed_mask = rec._build_allowed_mask()
    rec.device = "cuda"
    rec.dtype = torch.float16

    class FakeTensor:
        def __init__(self, device="cpu"):
            self.device = device

        def to(self, device=None, dtype=None):
            return FakeTensor(device=device or self.device)

    class FakeFE:
        def __call__(self, samples, sampling_rate, return_tensors, padding):
            return {"input_values": FakeTensor("cpu")}

    class FakeModel:
        def __init__(self):
            self.device = "cuda"

        def to(self, device=None, dtype=None):
            self.device = device
            return self

        def __call__(self, x):
            if self.device == "cuda":
                raise torch.cuda.OutOfMemoryError("CUDA out of memory")
            out = type("Out", (), {})()
            logits = torch.full((1, 3, 2), -5.0)
            logits[0, :, 1] = 5.0
            out.logits = logits
            return out

    rec.feature_extractor = FakeFE()
    rec.model = FakeModel()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    res = rec.recognize(np.zeros(1600, dtype=np.float32), sample_rate=16000)
    assert res.device_used == "cpu"
    assert res.fallback_reason is not None
    assert "OOM" in res.fallback_reason
    assert res.phonemes == ["a"]
