"""Phase 1 CLI: assess WAV recordings, compare restricted vs unrestricted vocab, and benchmark CPU vs CUDA."""

from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path

import torch

from src.assess import PronunciationAssessor
from src.config import load_config
from src.recognizer import PhonemeRecognizer


def _print_report(report, label: str = "", show_compare: bool = True) -> None:
    aln = report.alignment
    rec = report.recognition
    tag = f" [{label}]" if label else ""
    status = "NOT RECOGNIZED" if aln.not_recognized else ("PASS" if aln.passed else "NEEDS PRACTICE")
    mode_tag = "restricted" if rec.vocab_restricted else "unrestricted"

    print(f"\n=== {report.word.upper()}{tag} ({mode_tag}) -> {aln.overall_score:.1f}/100 ({status}) ===")
    print(f"G2P source      : {report.g2p_source}")
    print(f"Expected IPA    : /{' '.join(aln.expected_phonemes)}/")
    print(f"Heard IPA       : /{' '.join(aln.heard_phonemes)}/  (raw: '{rec.raw_ipa_string}')")
    if show_compare and rec.restricted_phonemes is not None:
        unr_str = " ".join(rec.unrestricted_phonemes)
        res_str = " ".join(rec.restricted_phonemes)
        unr_score = (
            f" ({report.unrestricted_alignment.overall_score:.1f}/100)"
            if report.unrestricted_alignment is not None
            else ""
        )
        diff_note = "SAME" if rec.unrestricted_phonemes == rec.restricted_phonemes else "CHANGED"
        print(f"Unrestricted IPA: /{unr_str}/{unr_score} vs Restricted: /{res_str}/ [{diff_note}]")
    if rec.foreign_tokens_unrestricted:
        print(f"Foreign tokens  : {rec.foreign_tokens_unrestricted}")
    else:
        print("Foreign tokens  : none")
    print(
        f"Device/Latency  : {rec.device_used.upper()} in {rec.latency_ms:.1f} ms "
        f"(audio {report.audio.trimmed_duration_s:.2f}s)"
    )
    if rec.fallback_reason:
        print(f"Fallback note   : {rec.fallback_reason}")

    if aln.not_recognized:
        print(f"Retry message   : {aln.message}")
        return

    print("Phoneme alignment:")
    for item in aln.alignment:
        exp = item.expected or "-"
        hrd = item.heard or "-"
        tip = f" -> {item.tip}" if item.tip else ""
        print(f"  {exp:>3} -> {hrd:<3} [{item.status:<9}] (cost={item.cost:.2f}){tip}")


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Pronunciator Phase 1 CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    vocab_p = sub.add_parser("vocab", help="Print the model's actual IPA vocabulary tokens")
    vocab_p.add_argument("--model", default=None, help="Override model_id from config.yaml")

    assess_p = sub.add_parser("assess", help="Assess one WAV file for a target English word")
    assess_p.add_argument("--word", required=True, help="Target English word")
    assess_p.add_argument("--wav", required=True, help="Path to WAV file")
    assess_p.add_argument("--model", default=None, help="Override model_id from config.yaml")
    assess_p.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cuda", "cpu", "both"],
        help="Run on auto, cuda, cpu, or benchmark both",
    )
    assess_p.add_argument(
        "--vocab-mode",
        default="compare",
        choices=["config", "restricted", "unrestricted", "compare"],
        help="Control CTC logit masking and comparison output",
    )

    batch_p = sub.add_parser(
        "batch",
        help="Assess multiple word=wav pairs (e.g. think=samples/think.wav vine=samples/vine.wav)",
    )
    batch_p.add_argument("items", nargs="+", help="Pairs in word=path_to_wav format")
    batch_p.add_argument("--model", default=None, help="Override model_id from config.yaml")
    batch_p.add_argument("--device", default="both", choices=["auto", "cuda", "cpu", "both"])
    batch_p.add_argument(
        "--vocab-mode",
        default="compare",
        choices=["config", "restricted", "unrestricted", "compare"],
    )

    args = parser.parse_args()
    cfg = load_config()
    if getattr(args, "model", None):
        cfg.model.model_id = args.model

    if args.cmd == "vocab":
        rec = PhonemeRecognizer(cfg.model, force_device="cpu")
        tokens = rec.list_ipa_vocab()
        print(f"Model: {cfg.model.model_id}")
        print(f"Non-special tokens ({len(tokens)}): {tokens}")
        return 0

    devices = ["cuda", "cpu"] if args.device == "both" else [args.device]
    vocab_mode = getattr(args, "vocab_mode", "compare")
    restrict_override = (
        True if vocab_mode in ("restricted", "compare") else (False if vocab_mode == "unrestricted" else None)
    )
    show_compare = vocab_mode == "compare"

    if args.cmd == "assess":
        wav_path = Path(args.wav)
        for dev in devices:
            assessor = PronunciationAssessor(cfg, force_device=dev)
            report = assessor.assess(
                args.word,
                wav_path,
                restrict_vocab=restrict_override,
                include_unrestricted_comparison=show_compare,
            )
            _print_report(report, label=dev.upper(), show_compare=show_compare)
            del assessor
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return 0

    if args.cmd == "batch":
        pairs = []
        for item in args.items:
            if "=" not in item:
                raise ValueError(f"Expected word=wav_path, got '{item}'")
            w, p = item.split("=", 1)
            pairs.append((w, Path(p)))

        for dev in devices:
            assessor = PronunciationAssessor(cfg, force_device=dev)
            latencies = []
            foreign_log = []
            for word, wav_path in pairs:
                report = assessor.assess(
                    word,
                    wav_path,
                    restrict_vocab=restrict_override,
                    include_unrestricted_comparison=show_compare,
                )
                latencies.append(report.recognition.latency_ms)
                if report.recognition.foreign_tokens_unrestricted:
                    foreign_log.append((word, report.recognition.foreign_tokens_unrestricted))
                _print_report(report, label=dev.upper(), show_compare=show_compare)
            if latencies:
                avg_ms = sum(latencies) / len(latencies)
                print(
                    f"\n[{dev.upper()} Summary] clips={len(latencies)}, "
                    f"mean_latency={avg_ms:.1f} ms, max_latency={max(latencies):.1f} ms"
                )
                if foreign_log:
                    print(f"[{dev.upper()} Foreign Tokens Logged] {foreign_log}")
                else:
                    print(f"[{dev.upper()} Foreign Tokens Logged] none")
            del assessor
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
