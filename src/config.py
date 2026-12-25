"""Configuration models and YAML loader for Pronunciator."""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional, Tuple

import yaml
from pydantic import BaseModel, Field


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.yaml"


class ModelConfig(BaseModel):
    model_id: str = "facebook/wav2vec2-lv-60-espeak-cv-ft"
    revision: Optional[str] = "ae45363bf3413b374fecd9dc8bc1df0e24c3b7f4"
    device_preference: str = "auto"  # "auto" | "cuda" | "cpu"
    use_fp16_on_cuda: bool = True
    max_audio_seconds: float = 6.0
    min_audio_seconds: float = 0.15
    restrict_vocab: bool = True
    allowed_ipa_tokens: List[str] = Field(default_factory=list)


class AudioConfig(BaseModel):
    target_sample_rate: int = 16000
    vad_trim_enabled: bool = True
    vad_top_db: float = 28.0
    vad_pad_ms: int = 80
    min_rms: float = 0.003


class ScoringConfig(BaseModel):
    pass_threshold: float = 75.0
    critical_error_score_cap: float = 72.0
    critical_cost_threshold: float = 0.85
    accent_cost_threshold: float = 0.05
    not_recognized_threshold: float = 25.0
    not_recognized_message: str = "That didn't sound like {word}. Try again."
    insertion_cost: float = 0.65
    deletion_cost: float = 1.0
    default_substitution_cost: float = 1.0
    default_substitution_tip: str = "Expected /{exp}/, heard /{hrd}/."
    default_insertion_tip: str = "Extra sound /{heard}/ heard."
    default_deletion_tip: str = "Missing /{exp}/ sound."
    vowels: List[str] = Field(
        default_factory=lambda: [
            "a", "æ", "æː", "ɑ", "ɑː", "ɒ", "ʌ", "ɐ", "ə", "ɚ", "ɜ", "ɜː",
            "ɛ", "e", "eː", "eɪ", "ɪ", "i", "iː", "ᵻ", "ɔ", "ɔː", "ɔɪ",
            "o", "oː", "oʊ", "əʊ", "ʊ", "u", "uː", "aɪ", "aʊ",
        ]
    )
    rhotic_phonemes: List[str] = Field(default_factory=lambda: ["ɹ", "r"])
    non_rhotic_r_deletion_cost: float = 0.15
    non_rhotic_r_deletion_tip: str = (
        "Non-rhotic /{exp}/ after vowel (understood in Indian/British English; "
        "pronounce /{exp}/ gently for General American)."
    )
    initial_sc_consonants: List[str] = Field(
        default_factory=lambda: ["k", "p", "t", "m", "n", "l", "w", "f"]
    )
    epenthetic_vowels: List[str] = Field(default_factory=lambda: ["ɪ", "ə", "i", "ɛ", "e"])
    epenthetic_insertion_cost: float = 0.85
    epenthetic_before_sc_tip: str = (
        "Extra vowel /{heard}/ heard before /s/ cluster. "
        "Start smoothly on the 'sss' sound without an 'i' before it."
    )
    epenthetic_inside_sc_tip: str = (
        "Extra vowel /{heard}/ heard inside /s/ cluster. "
        "Blend /s/ smoothly into the next consonant without adding a vowel between them."
    )
    final_vowel_insertion_cost: float = 0.85
    final_vowel_insertion_tip: str = (
        "Extra vowel /{heard}/ heard after final /{prev}/. "
        "Finish cleanly on /{prev}/ without adding a trailing vowel."
    )


class AccentToleranceConfig(BaseModel):
    equivalences: List[Tuple[str, str]] = Field(default_factory=list)
    acceptable_variations: List[Tuple[str, str, float, Optional[str]]] = Field(default_factory=list)
    critical_errors: List[Tuple[str, str, float, Optional[str]]] = Field(default_factory=list)


class AppConfig(BaseModel):
    model: ModelConfig = Field(default_factory=ModelConfig)
    audio: AudioConfig = Field(default_factory=AudioConfig)
    scoring: ScoringConfig = Field(default_factory=ScoringConfig)
    accent_tolerance: AccentToleranceConfig = Field(default_factory=AccentToleranceConfig)


def load_config(path: Optional[str | Path] = None) -> AppConfig:
    """Load AppConfig from YAML file, falling back to PRONUNCIATOR_CONFIG env or default."""
    resolved = Path(path or os.environ.get("PRONUNCIATOR_CONFIG") or DEFAULT_CONFIG_PATH)
    if not resolved.exists():
        return AppConfig()
    with resolved.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    return AppConfig.model_validate(raw)
