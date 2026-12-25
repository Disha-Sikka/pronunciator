"""Grapheme-to-phoneme lookup (CMUdict + g2p_en fallback) and IPA token normalization."""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, List, Sequence, Tuple

import cmudict

# ARPAbet -> IPA table tuned to match standard English IPA and wav2vec2 phoneme vocabularies
ARPABET_TO_IPA: Dict[str, str] = {
    "AA": "ɑː",
    "AE": "æ",
    "AH": "ʌ",
    "AH0": "ə",
    "AO": "ɔː",
    "AW": "aʊ",
    "AY": "aɪ",
    "B": "b",
    "CH": "tʃ",
    "D": "d",
    "DH": "ð",
    "EH": "ɛ",
    "ER": "ɜː",
    "ER0": "ɚ",
    "EY": "eɪ",
    "F": "f",
    "G": "ɡ",
    "HH": "h",
    "IH": "ɪ",
    "IY": "iː",
    "JH": "dʒ",
    "K": "k",
    "L": "l",
    "M": "m",
    "N": "n",
    "NG": "ŋ",
    "OW": "oʊ",
    "OY": "ɔɪ",
    "P": "p",
    "R": "ɹ",
    "S": "s",
    "SH": "ʃ",
    "T": "t",
    "TH": "θ",
    "UH": "ʊ",
    "UW": "uː",
    "V": "v",
    "W": "w",
    "Y": "j",
    "Z": "z",
    "ZH": "ʒ",
}

# Longest-first multi-character IPA symbols so both character-level CTC models
# (like l2-arctic-phoneme) and ligature-level models (like espeak-cv-ft) produce
# matching phoneme token lists.
MULTI_CHAR_IPA: Tuple[str, ...] = tuple(
    sorted(
        [
            "tʃ",
            "dʒ",
            "aɪ",
            "eɪ",
            "oʊ",
            "əʊ",
            "aʊ",
            "ɔɪ",
            "iː",
            "uː",
            "ɑː",
            "ɔː",
            "ɜː",
            "eː",
            "oː",
            "æː",
            "t̪",
            "t̪ː",
            "d̪",
            "tʰ",
            "dʰ",
            "dʰː",
            "pʰ",
            "kʰ",
            "ʈʰ",
            "ɖʰ",
            "tʃʰ",
        ],
        key=len,
        reverse=True,
    )
)

STRIP_CHARS = set(" ˈˌ͡.|~[]()<>0123456789\t\n\r")
WORD_RE = re.compile(r"^[a-z]+(?:['-][a-z]+)*$")


@dataclass(frozen=True)
class G2PResult:
    word: str
    source: str  # "cmudict" | "g2p_en"
    variants_arpabet: List[List[str]]
    variants_ipa: List[List[str]]


@lru_cache(maxsize=1)
def _load_cmudict() -> Dict[str, List[List[str]]]:
    return cmudict.dict()


@lru_cache(maxsize=1)
def _load_g2p_en():
    from g2p_en import G2p

    return G2p()


def normalize_word(raw_word: str) -> str:
    """Validate and normalize a single English word."""
    cleaned = raw_word.strip().lower().strip(".,!?;:\"'()[]{}")
    if not cleaned:
        raise ValueError("Please enter a non-empty English word.")
    if any(ch.isspace() for ch in cleaned):
        raise ValueError(f"v1 supports single words only (got '{raw_word.strip()}').")
    if not WORD_RE.match(cleaned):
        raise ValueError(f"Unsupported characters in word '{raw_word.strip()}'. Use English letters only.")
    return cleaned


def arpabet_to_ipa(arpabet_seq: Sequence[str]) -> List[str]:
    """Convert a sequence of ARPAbet tokens (with optional stress digits) to IPA phonemes."""
    ipa: List[str] = []
    for token in arpabet_seq:
        tok = token.strip().upper()
        if not tok or not tok[0].isalpha():
            continue
        if tok in ARPABET_TO_IPA:
            ipa.append(ARPABET_TO_IPA[tok])
            continue
        base = re.sub(r"[012]$", "", tok)
        if base in ARPABET_TO_IPA:
            ipa.append(ARPABET_TO_IPA[base])
    return ipa


def tokenize_ipa_string(ipa_str: str) -> List[str]:
    """Split a raw decoded IPA string into normalized phoneme tokens."""
    # Remove known CTC special tokens before character-level stripping
    cleaned = re.sub(r"<[^>]+>|\[[^\]]+\]", " ", ipa_str)
    # Strip stress/tie/separator chars
    compact = "".join(ch for ch in cleaned if ch not in STRIP_CHARS)

    tokens: List[str] = []
    i = 0
    n = len(compact)
    while i < n:
        matched = None
        for sym in MULTI_CHAR_IPA:
            if compact.startswith(sym, i):
                matched = sym
                break
        if matched is not None:
            tokens.append(matched)
            i += len(matched)
        else:
            tokens.append(compact[i])
            i += 1
    return tokens


PAIR_MERGES = {
    ("t", "ʃ"): "tʃ",
    ("d", "ʒ"): "dʒ",
    ("a", "ɪ"): "aɪ",
    ("e", "ɪ"): "eɪ",
    ("o", "ʊ"): "oʊ",
    ("ə", "ʊ"): "əʊ",
    ("a", "ʊ"): "aʊ",
    ("ɔ", "ɪ"): "ɔɪ",
}

SPLIT_CTC_TOKENS: Dict[str, Tuple[str, ...]] = {
    "ɑːɹ": ("ɑː", "ɹ"),
    "ɔːɹ": ("ɔː", "ɹ"),
    "oːɹ": ("oː", "ɹ"),
    "ɛɹ": ("ɛ", "ɹ"),
    "ɪɹ": ("ɪ", "ɹ"),
    "ʊɹ": ("ʊ", "ɹ"),
    "əl": ("ə", "l"),
    "aɪɚ": ("aɪ", "ɚ"),
    "aɪə": ("aɪ", "ə"),
    "iə": ("i", "ə"),
    "eə": ("e", "ə"),
    "ʊə": ("ʊ", "ə"),
}


def merge_ctc_ipa_tokens(raw_tokens: Sequence[str]) -> List[str]:
    """Normalize CTC vocab tokens: split merged rhotic/schwa ligatures and merge split diphthongs/affricates."""
    cleaned: List[str] = []
    for tok in raw_tokens:
        t = "".join(ch for ch in tok if ch not in STRIP_CHARS)
        if not t:
            continue
        if t in SPLIT_CTC_TOKENS:
            cleaned.extend(SPLIT_CTC_TOKENS[t])
        else:
            cleaned.append(t)

    merged: List[str] = []
    i = 0
    n = len(cleaned)
    while i < n:
        if i + 1 < n and (cleaned[i], cleaned[i + 1]) in PAIR_MERGES:
            merged.append(PAIR_MERGES[(cleaned[i], cleaned[i + 1])])
            i += 2
        else:
            merged.append(cleaned[i])
            i += 1
    return merged


def word_to_phonemes(raw_word: str) -> G2PResult:
    """Return all valid IPA pronunciations for a single English word."""
    word = normalize_word(raw_word)
    cmu = _load_cmudict()

    if word in cmu:
        variants_arpa = cmu[word]
        variants_ipa = [arpabet_to_ipa(v) for v in variants_arpa]
        return G2PResult(
            word=word,
            source="cmudict",
            variants_arpabet=variants_arpa,
            variants_ipa=variants_ipa,
        )

    # OOV fallback with g2p_en
    g2p = _load_g2p_en()
    raw_arpa = [tok for tok in g2p(word) if tok.strip() and tok[0].isalpha()]
    if not raw_arpa:
        raise ValueError(f"Could not derive phonemes for word '{word}'.")
    return G2PResult(
        word=word,
        source="g2p_en",
        variants_arpabet=[raw_arpa],
        variants_ipa=[arpabet_to_ipa(raw_arpa)],
    )
