"""Accent-aware weighted phoneme alignment and scoring."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from src.config import AppConfig


@dataclass
class AlignedPhoneme:
    expected: Optional[str]
    heard: Optional[str]
    cost: float
    status: str  # "ok" | "accent_ok" | "fix"
    tip: Optional[str] = None


@dataclass
class AlignmentResult:
    overall_score: float
    passed: bool
    capped_by_critical_error: bool
    total_cost: float
    expected_phonemes: List[str]
    heard_phonemes: List[str]
    alignment: List[AlignedPhoneme]
    fix_count: int
    accent_ok_count: int
    status: str = "assessed"  # "assessed" | "not_recognized"
    not_recognized: bool = False
    message: Optional[str] = None


def _strip_length(phoneme: str) -> str:
    """Strip IPA length mark for consistent vowel/variant rule lookup."""
    return phoneme[:-1] if phoneme.endswith("ː") and len(phoneme) > 1 else phoneme


class AccentAwareAligner:
    """Weighted Needleman-Wunsch aligner using configurable Indian-English rules."""

    def __init__(self, cfg: AppConfig) -> None:
        self.cfg = cfg
        self.scoring = cfg.scoring

        self.equivalences: set[Tuple[str, str]] = set()
        self.norm_equivalences: set[Tuple[str, str]] = set()
        for a, b in cfg.accent_tolerance.equivalences:
            self.equivalences.add((a, b))
            self.equivalences.add((b, a))
            na, nb = _strip_length(a), _strip_length(b)
            self.norm_equivalences.add((na, nb))
            self.norm_equivalences.add((nb, na))

        self.acceptable: Dict[Tuple[str, str], Tuple[float, Optional[str]]] = {}
        self.norm_acceptable: Dict[Tuple[str, str], Tuple[float, Optional[str]]] = {}
        for exp, hrd, cost, tip in cfg.accent_tolerance.acceptable_variations:
            self.acceptable[(exp, hrd)] = (float(cost), tip)
            self.norm_acceptable.setdefault((_strip_length(exp), _strip_length(hrd)), (float(cost), tip))

        self.critical: Dict[Tuple[str, str], Tuple[float, Optional[str]]] = {}
        self.norm_critical: Dict[Tuple[str, str], Tuple[float, Optional[str]]] = {}
        for exp, hrd, cost, tip in cfg.accent_tolerance.critical_errors:
            self.critical[(exp, hrd)] = (float(cost), tip)
            self.norm_critical.setdefault((_strip_length(exp), _strip_length(hrd)), (float(cost), tip))

        self.vowels = set(cfg.scoring.vowels)
        self.rhotic_phonemes = set(cfg.scoring.rhotic_phonemes)
        self.initial_sc_consonants = set(cfg.scoring.initial_sc_consonants)
        self.epenthetic_vowels = set(cfg.scoring.epenthetic_vowels)

    def _status_for_cost(self, cost: float) -> str:
        if cost >= self.scoring.critical_cost_threshold:
            return "fix"
        if cost >= self.scoring.accent_cost_threshold:
            return "accent_ok"
        return "ok"

    def substitution_cost(self, exp: str, hrd: str) -> Tuple[float, str, Optional[str]]:
        """Return (cost, status, tip) for aligning expected phoneme exp with heard phoneme hrd."""
        if exp == hrd or (exp, hrd) in self.equivalences:
            return 0.0, "ok", None

        if (exp, hrd) in self.acceptable:
            cost, tip = self.acceptable[(exp, hrd)]
            return cost, self._status_for_cost(cost), tip

        if (exp, hrd) in self.critical:
            cost, tip = self.critical[(exp, hrd)]
            return cost, self._status_for_cost(cost), tip

        n_exp, n_hrd = _strip_length(exp), _strip_length(hrd)
        if n_exp == n_hrd or (n_exp, n_hrd) in self.norm_equivalences:
            return 0.0, "ok", None

        if (n_exp, n_hrd) in self.norm_acceptable:
            cost, tip = self.norm_acceptable[(n_exp, n_hrd)]
            return cost, self._status_for_cost(cost), tip

        if (n_exp, n_hrd) in self.norm_critical:
            cost, tip = self.norm_critical[(n_exp, n_hrd)]
            return cost, self._status_for_cost(cost), tip

        cost = self.scoring.default_substitution_cost
        tip = self.scoring.default_substitution_tip.format(exp=exp, hrd=hrd)
        return cost, self._status_for_cost(cost), tip

    def _insertion_cost_and_tip(
        self, heard: str, idx_in_expected: int, expected: Sequence[str]
    ) -> Tuple[float, str, Optional[str]]:
        has_initial_sc = (
            len(expected) >= 2
            and expected[0] == "s"
            and expected[1] in self.initial_sc_consonants
        )
        # Prothesis before initial s+C (e.g. school -> iskool) or epenthesis inside s+C (e.g. school -> sakool)
        if has_initial_sc and heard in self.epenthetic_vowels:
            if idx_in_expected == 0:
                cost = self.scoring.epenthetic_insertion_cost
                tip = self.scoring.epenthetic_before_sc_tip.format(heard=heard)
                return cost, self._status_for_cost(cost), tip
            if idx_in_expected == 1:
                cost = self.scoring.epenthetic_insertion_cost
                tip = self.scoring.epenthetic_inside_sc_tip.format(heard=heard)
                return cost, self._status_for_cost(cost), tip

        # Extra vowel after a word-final consonant (e.g. ship -> ship-uh)
        if (
            idx_in_expected == len(expected)
            and len(expected) >= 1
            and expected[-1] not in self.vowels
            and heard in self.vowels
        ):
            cost = self.scoring.final_vowel_insertion_cost
            tip = self.scoring.final_vowel_insertion_tip.format(heard=heard, prev=expected[-1])
            return cost, self._status_for_cost(cost), tip

        cost = self.scoring.insertion_cost
        return cost, self._status_for_cost(cost), self.scoring.default_insertion_tip.format(heard=heard)

    def _deletion_cost_and_tip(
        self, idx_in_expected: int, expected: Sequence[str]
    ) -> Tuple[float, str, Optional[str]]:
        exp = expected[idx_in_expected]
        if exp in self.rhotic_phonemes:
            after_vowel = idx_in_expected > 0 and expected[idx_in_expected - 1] in self.vowels
            not_before_vowel = (
                idx_in_expected + 1 >= len(expected) or expected[idx_in_expected + 1] not in self.vowels
            )
            if after_vowel and not_before_vowel:
                cost = self.scoring.non_rhotic_r_deletion_cost
                tip = self.scoring.non_rhotic_r_deletion_tip.format(exp=exp)
                return cost, self._status_for_cost(cost), tip

        cost = self.scoring.deletion_cost
        return cost, self._status_for_cost(cost), self.scoring.default_deletion_tip.format(exp=exp)

    def align_single(
        self,
        expected: Sequence[str],
        heard: Sequence[str],
        word: Optional[str] = None,
    ) -> AlignmentResult:
        """Align expected IPA sequence against heard IPA sequence."""
        n = len(expected)
        m = len(heard)

        if m == 0:
            msg = self.scoring.not_recognized_message.format(word=word or "that word")
            return AlignmentResult(
                overall_score=0.0,
                passed=False,
                capped_by_critical_error=False,
                total_cost=float(n),
                expected_phonemes=list(expected),
                heard_phonemes=[],
                alignment=[],
                fix_count=0,
                accent_ok_count=0,
                status="not_recognized",
                not_recognized=True,
                message=msg,
            )

        dp = [[0.0] * (m + 1) for _ in range(n + 1)]
        back: List[List[str]] = [[""] * (m + 1) for _ in range(n + 1)]

        for i in range(1, n + 1):
            del_c, _, _ = self._deletion_cost_and_tip(i - 1, expected)
            dp[i][0] = dp[i - 1][0] + del_c
            back[i][0] = "del"
        for j in range(1, m + 1):
            ins_c, _, _ = self._insertion_cost_and_tip(heard[j - 1], 0, expected)
            dp[0][j] = dp[0][j - 1] + ins_c
            back[0][j] = "ins"

        for i in range(1, n + 1):
            for j in range(1, m + 1):
                sub_c, _, _ = self.substitution_cost(expected[i - 1], heard[j - 1])
                ins_c, _, _ = self._insertion_cost_and_tip(heard[j - 1], i, expected)
                del_c, _, _ = self._deletion_cost_and_tip(i - 1, expected)

                best = dp[i - 1][j - 1] + sub_c
                op = "sub"
                if dp[i - 1][j] + del_c < best:
                    best = dp[i - 1][j] + del_c
                    op = "del"
                if dp[i][j - 1] + ins_c < best:
                    best = dp[i][j - 1] + ins_c
                    op = "ins"

                dp[i][j] = best
                back[i][j] = op

        # Backtrace
        aligned: List[AlignedPhoneme] = []
        i, j = n, m
        while i > 0 or j > 0:
            op = back[i][j]
            if op == "sub":
                exp, hrd = expected[i - 1], heard[j - 1]
                cost, status, tip = self.substitution_cost(exp, hrd)
                aligned.append(AlignedPhoneme(expected=exp, heard=hrd, cost=cost, status=status, tip=tip))
                i -= 1
                j -= 1
            elif op == "del":
                exp = expected[i - 1]
                cost, status, tip = self._deletion_cost_and_tip(i - 1, expected)
                aligned.append(
                    AlignedPhoneme(expected=exp, heard=None, cost=cost, status=status, tip=tip)
                )
                i -= 1
            else:  # ins
                hrd = heard[j - 1]
                cost, status, tip = self._insertion_cost_and_tip(hrd, i, expected)
                aligned.append(
                    AlignedPhoneme(expected=None, heard=hrd, cost=cost, status=status, tip=tip)
                )
                j -= 1

        aligned.reverse()
        total_cost = float(dp[n][m])
        denom = max(n, m, 1)
        raw_score = max(0.0, min(100.0, 100.0 * (1.0 - total_cost / denom)))

        if raw_score < self.scoring.not_recognized_threshold:
            msg = self.scoring.not_recognized_message.format(word=word or "that word")
            return AlignmentResult(
                overall_score=round(raw_score, 1),
                passed=False,
                capped_by_critical_error=False,
                total_cost=round(total_cost, 3),
                expected_phonemes=list(expected),
                heard_phonemes=list(heard),
                alignment=[],
                fix_count=0,
                accent_ok_count=0,
                status="not_recognized",
                not_recognized=True,
                message=msg,
            )

        fix_count = sum(1 for item in aligned if item.status == "fix")
        accent_ok_count = sum(1 for item in aligned if item.status == "accent_ok")

        capped = False
        final_score = raw_score
        if fix_count > 0 and final_score > self.scoring.critical_error_score_cap:
            final_score = self.scoring.critical_error_score_cap
            capped = True

        final_score = round(final_score, 1)
        passed = final_score >= self.scoring.pass_threshold and fix_count == 0

        return AlignmentResult(
            overall_score=final_score,
            passed=passed,
            capped_by_critical_error=capped,
            total_cost=round(total_cost, 3),
            expected_phonemes=list(expected),
            heard_phonemes=list(heard),
            alignment=aligned,
            fix_count=fix_count,
            accent_ok_count=accent_ok_count,
        )

    def align_best_variant(
        self,
        expected_variants: Sequence[Sequence[str]],
        heard: Sequence[str],
        word: Optional[str] = None,
    ) -> AlignmentResult:
        """Score against all valid dictionary pronunciations and return the best match."""
        if not expected_variants:
            raise ValueError("No expected phoneme variants provided.")
        results = [self.align_single(variant, heard, word=word) for variant in expected_variants]
        return max(results, key=lambda r: (not r.not_recognized, r.overall_score, -r.total_cost))
