"""Unit tests for accent-aware phoneme alignment and scoring."""

from src.aligner import AccentAwareAligner
from src.config import load_config
from src.g2p import word_to_phonemes


def _assess_phonemes(aligner: AccentAwareAligner, word: str, heard: list[str]):
    g2p = word_to_phonemes(word)
    return aligner.align_best_variant(g2p.variants_ipa, heard)


def test_exact_match_scores_100():
    aligner = AccentAwareAligner(load_config())
    res = aligner.align_single(["θ", "ɪ", "ŋ", "k"], ["θ", "ɪ", "ŋ", "k"])
    assert res.overall_score == 100.0
    assert res.passed is True
    assert res.fix_count == 0


def test_indian_dental_th_is_accent_ok_and_passes():
    aligner = AccentAwareAligner(load_config())
    res = aligner.align_single(["θ", "ɪ", "ŋ", "k"], ["t", "ɪ", "ŋ", "k"])
    assert res.passed is True
    assert res.fix_count == 0
    assert res.accent_ok_count == 1
    assert res.alignment[0].status == "accent_ok"


def test_th_to_s_is_fix_and_capped():
    aligner = AccentAwareAligner(load_config())
    res = aligner.align_single(["θ", "ɪ", "ŋ", "k"], ["s", "ɪ", "ŋ", "k"])
    assert res.passed is False
    assert res.fix_count == 1
    assert res.overall_score <= aligner.cfg.scoring.critical_error_score_cap
    assert res.alignment[0].status == "fix"


def test_v_to_w_merger_fails():
    aligner = AccentAwareAligner(load_config())
    res = aligner.align_single(["v", "aɪ", "n"], ["w", "aɪ", "n"])
    assert res.passed is False
    assert res.fix_count == 1
    assert res.alignment[0].status == "fix"


def test_epenthetic_vowel_before_sc_cluster_flagged():
    aligner = AccentAwareAligner(load_config())
    res = aligner.align_single(["s", "k", "uː", "l"], ["ɪ", "s", "k", "uː", "l"])
    assert res.passed is False
    assert res.fix_count >= 1
    assert res.alignment[0].expected is None
    assert res.alignment[0].heard == "ɪ"
    assert res.alignment[0].status == "fix"


def test_chip_and_tip_must_not_pass():
    aligner = AccentAwareAligner(load_config())
    res_chip = _assess_phonemes(aligner, "chip", ["t", "ɪ", "p"])
    assert res_chip.passed is False
    assert res_chip.fix_count >= 1

    res_tip = _assess_phonemes(aligner, "tip", ["tʃ", "ɪ", "p"])
    assert res_tip.passed is False
    assert res_tip.fix_count >= 1


def test_epenthetic_vowel_inside_initial_sc_cluster_is_fix_with_tip():
    aligner = AccentAwareAligner(load_config())
    res = _assess_phonemes(aligner, "school", ["s", "ə", "k", "uː", "l"])
    assert res.passed is False
    assert res.fix_count >= 1
    ins = [item for item in res.alignment if item.expected is None and item.heard == "ə"]
    assert ins
    assert ins[0].status == "fix"
    assert ins[0].tip


def test_extra_vowel_after_final_consonant_is_fix_with_tip():
    aligner = AccentAwareAligner(load_config())
    res = _assess_phonemes(aligner, "ship", ["ʃ", "ɪ", "p", "ə"])
    assert res.passed is False
    assert res.fix_count >= 1
    ins = [item for item in res.alignment if item.expected is None and item.heard == "ə"]
    assert ins
    assert ins[0].status == "fix"
    assert ins[0].tip


def test_ship_sheep_short_long_vowel_errors_give_tip():
    aligner = AccentAwareAligner(load_config())
    for heard in (["ʃ", "iː", "p"], ["ʃ", "i", "p"]):
        res = _assess_phonemes(aligner, "ship", heard)
        assert res.passed is False
        assert res.fix_count >= 1
        vowel_item = [item for item in res.alignment if item.expected == "ɪ"][0]
        assert vowel_item.status == "fix"
        assert vowel_item.tip
        assert "short" in vowel_item.tip.lower() or "long" in vowel_item.tip.lower()

    res_sheep = _assess_phonemes(aligner, "sheep", ["ʃ", "ɪ", "p"])
    assert res_sheep.passed is False
    assert res_sheep.fix_count >= 1
    vowel_item = [item for item in res_sheep.alignment if item.expected == "iː"][0]
    assert vowel_item.status == "fix"
    assert vowel_item.tip
    assert "short" in vowel_item.tip.lower() or "long" in vowel_item.tip.lower()


def test_vine_as_w_and_think_as_s_must_not_pass():
    aligner = AccentAwareAligner(load_config())
    res_vine = _assess_phonemes(aligner, "vine", ["w", "aɪ", "n"])
    assert res_vine.passed is False
    assert res_vine.fix_count >= 1

    res_think = _assess_phonemes(aligner, "think", ["s", "ɪ", "ŋ", "k"])
    assert res_think.passed is False
    assert res_think.fix_count >= 1


def test_indian_english_acceptable_pronunciations_must_pass():
    aligner = AccentAwareAligner(load_config())
    cases = [
        ("cup", ["k", "ɐ", "p"]),
        ("bird", ["b", "ɚ", "d"]),
        ("got", ["ɡ", "ɒ", "t"]),
        ("hot", ["h", "ɒ", "ʈ"]),
        ("no", ["n", "əʊ"]),
        ("no", ["n", "oː"]),
        ("water", ["w", "ɔː", "ɾ", "ɚ"]),
        ("water", ["w", "ɔː", "ʈ", "ə"]),
        ("red", ["ɹ", "e", "d"]),
    ]
    for word, heard in cases:
        res = _assess_phonemes(aligner, word, heard)
        assert res.passed is True, f"Expected {word} heard as {heard} to pass, got {res}"
        assert res.fix_count == 0


def test_contextual_r_deletion_car_ok_but_red_very_fix():
    aligner = AccentAwareAligner(load_config())
    res_car = _assess_phonemes(aligner, "car", ["k", "ɑː"])
    assert res_car.passed is True
    assert res_car.fix_count == 0
    r_item = [item for item in res_car.alignment if item.expected == "ɹ"][0]
    assert r_item.heard is None
    assert r_item.status == "accent_ok"

    res_red = _assess_phonemes(aligner, "red", ["ɛ", "d"])
    assert res_red.passed is False
    assert res_red.fix_count >= 1
    r_red = [item for item in res_red.alignment if item.expected == "ɹ"][0]
    assert r_red.status == "fix"

    res_very = _assess_phonemes(aligner, "very", ["v", "ɛ", "iː"])
    assert res_very.passed is False
    assert res_very.fix_count >= 1
    r_very = [item for item in res_very.alignment if item.expected == "ɹ"][0]
    assert r_very.status == "fix"


def test_labiodental_approximant_for_wine_and_vine_is_accent_ok_with_tip():
    aligner = AccentAwareAligner(load_config())
    for word in ("wine", "vine"):
        res = _assess_phonemes(aligner, word, ["ʋ", "aɪ", "n"])
        assert res.passed is True
        assert res.fix_count == 0
        first = res.alignment[0]
        assert first.heard == "ʋ"
        assert first.status == "accent_ok"
        assert first.tip


def test_unrelated_sounds_return_not_recognized_with_retry_message():
    aligner = AccentAwareAligner(load_config())
    g2p = word_to_phonemes("think")
    res = aligner.align_best_variant(g2p.variants_ipa, ["b", "ɑː", "ɡ"], word="think")
    assert res.status == "not_recognized"
    assert res.not_recognized is True
    assert res.passed is False
    assert res.alignment == []
    assert res.message == "That didn't sound like think. Try again."


def test_empty_heard_phonemes_return_not_recognized():
    aligner = AccentAwareAligner(load_config())
    g2p = word_to_phonemes("ship")
    res = aligner.align_best_variant(g2p.variants_ipa, [], word="ship")
    assert res.status == "not_recognized"
    assert res.not_recognized is True
    assert res.passed is False
    assert res.alignment == []
    assert res.message == "That didn't sound like ship. Try again."
