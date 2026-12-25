"""Wav2Vec2 CTC phoneme recognizer with CUDA (4GB VRAM safe), CPU fallback, and logit masking."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC

from src.config import ModelConfig
from src.g2p import merge_ctc_ipa_tokens

logger = logging.getLogger(__name__)


@dataclass
class RecognitionResult:
    raw_ipa_string: str
    phonemes: List[str]
    token_confidences: List[float]
    device_used: str
    latency_ms: float
    vocab_restricted: bool = False
    foreign_tokens_unrestricted: List[str] = field(default_factory=list)
    unrestricted_phonemes: List[str] = field(default_factory=list)
    restricted_phonemes: Optional[List[str]] = None
    fallback_reason: Optional[str] = None


class PhonemeRecognizer:
    """Loads a Wav2Vec2 CTC phoneme model and decodes 16kHz audio to IPA tokens."""

    def __init__(self, cfg: ModelConfig, force_device: Optional[str] = None) -> None:
        self.cfg = cfg
        self.model_id = cfg.model_id
        self.fallback_reason: Optional[str] = None

        # Load feature extractor and raw vocab.json directly so espeak/phonemizer
        # system binaries are never required at inference time.
        rev_kwargs = {"revision": cfg.revision} if cfg.revision else {}
        self.feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(self.model_id, **rev_kwargs)
        vocab_path = Path(hf_hub_download(self.model_id, "vocab.json", **rev_kwargs))
        with vocab_path.open("r", encoding="utf-8") as fh:
            self.vocab: Dict[str, int] = json.load(fh)
        self.id_to_token: Dict[int, str] = {idx: tok for tok, idx in self.vocab.items()}

        self.blank_ids = {
            self.vocab[tok]
            for tok in ("<pad>", "[PAD]", "<s>", "</s>", "<unk>", "[UNK]", "|")
            if tok in self.vocab
        }
        if not self.blank_ids:
            self.blank_ids = {0}

        self.allowed_tokens: Set[str] = set(cfg.allowed_ipa_tokens)
        self.allowed_mask: Optional[torch.Tensor] = self._build_allowed_mask()

        self.model = Wav2Vec2ForCTC.from_pretrained(self.model_id, **rev_kwargs)
        self.model.eval()

        desired = (force_device or cfg.device_preference).lower()
        self.device = "cpu"
        self.dtype = torch.float32

        if desired in ("auto", "cuda") and torch.cuda.is_available():
            try:
                free_bytes, _ = torch.cuda.mem_get_info()
                free_mb = free_bytes / (1024 * 1024)
                needed_mb = 900 if cfg.use_fp16_on_cuda else 1600
                if free_mb < needed_mb:
                    self.fallback_reason = (
                        f"Insufficient free VRAM ({free_mb:.0f} MB < {needed_mb} MB); using CPU."
                    )
                else:
                    target_dtype = torch.float16 if cfg.use_fp16_on_cuda else torch.float32
                    self.model = self.model.to(device="cuda", dtype=target_dtype)
                    self.device = "cuda"
                    self.dtype = target_dtype
            except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
                self._demote_to_cpu(f"CUDA init failed ({exc}); fell back to CPU.")
        elif desired == "cuda" and not torch.cuda.is_available():
            self.fallback_reason = "CUDA requested but torch.cuda.is_available() is False; using CPU."

    def _build_allowed_mask(self) -> Optional[torch.Tensor]:
        if not self.allowed_tokens:
            return None
        vocab_size = max(self.vocab.values()) + 1 if self.vocab else 0
        if vocab_size == 0:
            return None
        ctc_controls = {"<pad>", "[PAD]", "<s>", "</s>", "|", " "}
        mask = torch.zeros(vocab_size, dtype=torch.bool)
        for tok, idx in self.vocab.items():
            if tok in ctc_controls or tok in self.allowed_tokens:
                mask[idx] = True
        return mask

    def _demote_to_cpu(self, reason: str) -> None:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self.model = self.model.to(device="cpu", dtype=torch.float32)
        self.device = "cpu"
        self.dtype = torch.float32
        self.fallback_reason = reason

    def list_ipa_vocab(self) -> List[str]:
        """Return non-special vocabulary tokens this model can emit."""
        specials = {"<pad>", "[PAD]", "<s>", "</s>", "<unk>", "[UNK]", "|", " "}
        return [tok for tok in self.vocab if tok not in specials]

    @staticmethod
    def _normalize_ctc_token(tok: str) -> str:
        # Unify ASCII aspiration tokens from espeak-cv-ft ('th', 'ph', 'kh')
        return {"th": "tʰ", "ph": "pʰ", "kh": "kʰ"}.get(tok, tok)

    def _decode_ctc(
        self, logits: torch.Tensor
    ) -> Tuple[str, List[str], List[float], List[str]]:
        """Greedy CTC decode returning raw string, normalized IPA tokens, confidences, and raw CTC tokens."""
        probs = torch.softmax(logits.float(), dim=-1)[0]  # (T, V)
        pred_ids = torch.argmax(probs, dim=-1).tolist()
        max_probs = torch.max(probs, dim=-1).values.tolist()

        collapsed_tokens: List[str] = []
        collapsed_raw_vocab_tokens: List[str] = []
        collapsed_confs: List[float] = []

        prev_id: Optional[int] = None
        group_probs: List[float] = []

        def flush_group(tok_id: Optional[int], g_probs: List[float]) -> None:
            if tok_id is None or tok_id in self.blank_ids:
                return
            raw_tok = self.id_to_token.get(tok_id, "")
            if not raw_tok or raw_tok == " ":
                return
            collapsed_raw_vocab_tokens.append(raw_tok)
            collapsed_tokens.append(self._normalize_ctc_token(raw_tok))
            collapsed_confs.append(float(sum(g_probs) / max(1, len(g_probs))))

        for tok_id, prob in zip(pred_ids, max_probs):
            if tok_id == prev_id:
                group_probs.append(prob)
            else:
                flush_group(prev_id, group_probs)
                prev_id = tok_id
                group_probs = [prob]
        flush_group(prev_id, group_probs)

        raw_str = "".join(collapsed_tokens)
        normalized_tokens = merge_ctc_ipa_tokens(collapsed_tokens)

        if len(normalized_tokens) == len(collapsed_confs):
            confs = collapsed_confs
        elif normalized_tokens:
            mean_c = float(sum(collapsed_confs) / max(1, len(collapsed_confs)))
            confs = [mean_c] * len(normalized_tokens)
        else:
            confs = []

        return raw_str, normalized_tokens, confs, collapsed_raw_vocab_tokens

    def _apply_vocab_mask(self, logits_cpu: torch.Tensor) -> Optional[torch.Tensor]:
        if self.allowed_mask is None:
            return None
        mask = self.allowed_mask
        if logits_cpu.shape[-1] != mask.shape[0]:
            # Align safely if model head differs slightly from vocab.json size
            aligned = torch.zeros(logits_cpu.shape[-1], dtype=torch.bool)
            n = min(logits_cpu.shape[-1], mask.shape[0])
            aligned[:n] = mask[:n]
            mask = aligned
        return logits_cpu.float().masked_fill(~mask.view(1, 1, -1), -1e9)

    def recognize(
        self,
        samples: np.ndarray,
        sample_rate: int = 16000,
        restrict_vocab: Optional[bool] = None,
    ) -> RecognitionResult:
        """Run inference on preprocessed 16kHz mono float32 audio."""
        inputs = self.feature_extractor(
            samples,
            sampling_rate=sample_rate,
            return_tensors="pt",
            padding=False,
        )
        input_values = inputs["input_values"]

        start_t = time.perf_counter()
        try:
            x = input_values.to(device=self.device, dtype=self.dtype)
            with torch.inference_mode():
                logits = self.model(x).logits
            if self.device == "cuda":
                torch.cuda.synchronize()
        except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
            if self.device == "cuda" and "out of memory" in str(exc).lower():
                self._demote_to_cpu("CUDA OOM during inference; fell back to CPU.")
                start_t = time.perf_counter()
                x = input_values.to(device="cpu", dtype=torch.float32)
                with torch.inference_mode():
                    logits = self.model(x).logits
            else:
                raise

        latency_ms = (time.perf_counter() - start_t) * 1000.0
        logits_cpu = logits.cpu()

        # Always decode unrestricted first to track any foreign tokens emitted
        unr_raw, unr_phonemes, unr_confs, unr_vocab_toks = self._decode_ctc(logits_cpu)
        foreign_tokens = (
            [tok for tok in unr_vocab_toks if tok not in self.allowed_tokens]
            if self.allowed_tokens
            else []
        )
        if foreign_tokens:
            logger.info("Unrestricted CTC emitted non-allowed tokens: %s", foreign_tokens)

        masked_logits = self._apply_vocab_mask(logits_cpu)
        if masked_logits is not None:
            res_raw, res_phonemes, res_confs, _ = self._decode_ctc(masked_logits)
        else:
            res_raw, res_phonemes, res_confs = unr_raw, unr_phonemes, unr_confs

        use_restricted = self.cfg.restrict_vocab if restrict_vocab is None else restrict_vocab
        if use_restricted and masked_logits is not None:
            active_raw, active_phonemes, active_confs = res_raw, res_phonemes, res_confs
            was_restricted = True
        else:
            active_raw, active_phonemes, active_confs = unr_raw, unr_phonemes, unr_confs
            was_restricted = False

        return RecognitionResult(
            raw_ipa_string=active_raw,
            phonemes=active_phonemes,
            token_confidences=active_confs,
            device_used=self.device,
            latency_ms=latency_ms,
            vocab_restricted=was_restricted,
            foreign_tokens_unrestricted=foreign_tokens,
            unrestricted_phonemes=unr_phonemes,
            restricted_phonemes=res_phonemes if masked_logits is not None else None,
            fallback_reason=self.fallback_reason,
        )
