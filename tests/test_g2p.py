"""Unit tests for G2P lookup and IPA normalization."""

import pytest

from src.g2p import (
    arpabet_to_ipa,
    merge_ctc_ipa_tokens,
    normalize_word,
    tokenize_ipa_string,
    word_to_phonemes,
)


def test_normalize_word_valid():
    assert normalize_word("  Think! ") == "think"
    assert normalize_word("don't") == "don't"


def test_normalize_word_rejects_phrases():
    with pytest.raises(ValueError):
        normalize_word("hello world")
    with pytest.raises(ValueError):
        normalize_word("   ")


def test_cmudict_lookup_variants():
    res = word_to_phonemes("either")
    assert res.source == "cmudict"
    assert len(res.variants_ipa) >= 2


def test_arpabet_to_ipa_core_words():
    assert arpabet_to_ipa(["TH", "IH1", "NG", "K"]) == ["θ", "ɪ", "ŋ", "k"]
    assert arpabet_to_ipa(["V", "AY1", "N"]) == ["v", "aɪ", "n"]
    assert arpabet_to_ipa(["SH", "IH1", "P"]) == ["ʃ", "ɪ", "p"]


def test_tokenize_ipa_string_unifies_tie_bars_and_diphthongs():
    assert tokenize_ipa_string("t͡ʃaɪld") == ["tʃ", "aɪ", "l", "d"]
    assert tokenize_ipa_string("v a ɪ n") == ["v", "aɪ", "n"]


def test_tokenize_ipa_string_and_merge_ctc_handle_vocab_merged_tokens():
    expected_tokenizations = {
        "kɑːɹ": ["k", "ɑː", "ɹ"],
        "bɔːɹ": ["b", "ɔː", "ɹ"],
        "poːɹ": ["p", "oː", "ɹ"],
        "fɛɹ": ["f", "ɛ", "ɹ"],
        "fɪɹ": ["f", "ɪ", "ɹ"],
        "pʊɹ": ["p", "ʊ", "ɹ"],
        "bɑːtəl": ["b", "ɑː", "t", "ə", "l"],
        "faɪɚ": ["f", "aɪ", "ɚ"],
        "faɪə": ["f", "aɪ", "ə"],
        "nəʊ": ["n", "əʊ"],
        "hiə": ["h", "i", "ə"],
        "keə": ["k", "e", "ə"],
        "pʊə": ["p", "ʊ", "ə"],
    }
    for ipa_str, expected in expected_tokenizations.items():
        assert tokenize_ipa_string(ipa_str) == expected

    ctc_cases = {
        ("k", "ɑːɹ"): ["k", "ɑː", "ɹ"],
        ("b", "ɔːɹ"): ["b", "ɔː", "ɹ"],
        ("p", "oːɹ"): ["p", "oː", "ɹ"],
        ("f", "ɛɹ"): ["f", "ɛ", "ɹ"],
        ("f", "ɪɹ"): ["f", "ɪ", "ɹ"],
        ("p", "ʊɹ"): ["p", "ʊ", "ɹ"],
        ("b", "ɑː", "t", "əl"): ["b", "ɑː", "t", "ə", "l"],
        ("f", "aɪɚ"): ["f", "aɪ", "ɚ"],
        ("f", "aɪə"): ["f", "aɪ", "ə"],
        ("n", "əʊ"): ["n", "əʊ"],
        ("n", "ə", "ʊ"): ["n", "əʊ"],
        ("h", "iə"): ["h", "i", "ə"],
        ("k", "eə"): ["k", "e", "ə"],
        ("p", "ʊə"): ["p", "ʊ", "ə"],
    }
    for raw_tokens, expected in ctc_cases.items():
        assert merge_ctc_ipa_tokens(raw_tokens) == expected
