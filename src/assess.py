"""End-to-end single-word pronunciation assessment pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Optional

from src.aligner import AccentAwareAligner, AlignmentResult
from src.audio import ProcessedAudio, load_and_preprocess_audio
from src.config import AppConfig, load_config
from src.g2p import G2PResult, word_to_phonemes
from src.recognizer import PhonemeRecognizer, RecognitionResult


@dataclass
class AssessmentReport:
    word: str
    g2p_source: str
    audio: ProcessedAudio
    recognition: RecognitionResult
    alignment: AlignmentResult
    unrestricted_alignment: Optional[AlignmentResult] = None


class PronunciationAssessor:
    """Reusable pipeline object holding loaded acoustic model, G2P, and aligner."""

    def __init__(
        self,
        cfg: Optional[AppConfig] = None,
        force_device: Optional[str] = None,
    ) -> None:
        self.cfg = cfg or load_config()
        self.recognizer = PhonemeRecognizer(self.cfg.model, force_device=force_device)
        self.aligner = AccentAwareAligner(self.cfg)

    def assess(
        self,
        word: str,
        audio_source: str | Path | BinaryIO,
        restrict_vocab: Optional[bool] = None,
        include_unrestricted_comparison: bool = False,
    ) -> AssessmentReport:
        g2p: G2PResult = word_to_phonemes(word)
        processed: ProcessedAudio = load_and_preprocess_audio(
            audio_source,
            audio_cfg=self.cfg.audio,
            min_seconds=self.cfg.model.min_audio_seconds,
            max_seconds=self.cfg.model.max_audio_seconds,
        )
        recognition: RecognitionResult = self.recognizer.recognize(
            processed.samples,
            sample_rate=processed.sample_rate,
            restrict_vocab=restrict_vocab,
        )
        alignment: AlignmentResult = self.aligner.align_best_variant(
            g2p.variants_ipa, recognition.phonemes, word=g2p.word
        )
        unr_alignment = None
        if include_unrestricted_comparison:
            unr_alignment = self.aligner.align_best_variant(
                g2p.variants_ipa, recognition.unrestricted_phonemes, word=g2p.word
            )
        return AssessmentReport(
            word=g2p.word,
            g2p_source=g2p.source,
            audio=processed,
            recognition=recognition,
            alignment=alignment,
            unrestricted_alignment=unr_alignment,
        )
