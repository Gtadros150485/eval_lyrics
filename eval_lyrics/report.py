from __future__ import annotations

import csv
import json
from dataclasses import asdict
from pathlib import Path
from typing import List

from .models import TrackResult


THRESHOLDS = {
    "wer_warn":          0.20,   # > 20% WER is noticeable to musicians
    "hallucination_warn": 0.15,  # > 15% invented words is unacceptable
    "timestamp_mae_warn": 0.50,  # > 0.5 s sync error breaks karaoke UX
    "coverage_warn":      0.80,  # < 80% coverage means missing sections
}


def _row(label: str, val, width: int = 32) -> None:
    if val is None:
        print(f"  {label:<{width}} {'N/A':>10}")
    elif isinstance(val, float):
        print(f"  {label:<{width}} {val:>10.4f}")
    else:
        print(f"  {label:<{width}} {val:>10}")


def print_report(agg: dict) -> None:
    """Print a formatted evaluation report to stdout."""
    W = 60
    print("\n" + "=" * W)
    print("LYRICS TRANSCRIPTION EVALUATION REPORT")
    print("=" * W)

    o = agg.get("overall", {})

    print("\n[OVERALL]")
    _row("Tracks evaluated",         o.get("n"))
    _row("WER         (lower=better)", o.get("wer_mean"))
    _row("CER         (lower=better)", o.get("cer_mean"))
    _row("Hallucination rate",        o.get("hallucination_rate_mean"))
    _row("Coverage    (higher=better)", o.get("coverage_mean"))
    _row("Timestamp MAE (seconds)",   o.get("timestamp_mae_mean_s"))

    for lang, stats in agg.get("per_language", {}).items():
        print(f"\n[{lang.upper()}]  n={stats['n']}")
        _row("WER",                   stats.get("wer_mean"))
        _row("CER",                   stats.get("cer_mean"))
        _row("Hallucination rate",    stats.get("hallucination_rate_mean"))
        _row("Coverage",              stats.get("coverage_mean"))
        _row("Timestamp MAE (s)",     stats.get("timestamp_mae_mean_s"))

    # ── Quality flags ─────────────────────────────────────────────────────────
    flags: list[str] = []
    wer = o.get("wer_mean")
    hr  = o.get("hallucination_rate_mean")
    mae = o.get("timestamp_mae_mean_s")
    cov = o.get("coverage_mean")

    if wer is not None and wer > THRESHOLDS["wer_warn"]:
        flags.append(
            f"HIGH WER ({wer:.1%}) — consider a larger model or language-specific postprocessing"
        )
    if hr is not None and hr > THRESHOLDS["hallucination_warn"]:
        flags.append(
            f"HIGH HALLUCINATION ({hr:.1%}) — model is fabricating lyrics"
        )
    if mae is not None and mae > THRESHOLDS["timestamp_mae_warn"]:
        flags.append(
            f"POOR TIMESTAMP SYNC ({mae:.2f} s MAE) — will feel off in karaoke view"
        )
    if cov is not None and cov < THRESHOLDS["coverage_warn"]:
        flags.append(
            f"LOW COVERAGE ({cov:.1%}) — model is silently skipping song sections"
        )

    print()
    if flags:
        print("[QUALITY FLAGS]")
        for f in flags:
            print(f"  !! {f}")
    else:
        print("[OK] All metrics within acceptable thresholds.")

    print()



def save_csv(results: List[TrackResult], path: Path) -> None:
    if not results:
        return
    path = Path(path)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(asdict(results[0]).keys()))
        writer.writeheader()
        for r in results:
            writer.writerow(asdict(r))


def save_json(agg: dict, path: Path) -> None:
    Path(path).write_text(json.dumps(agg, indent=2, ensure_ascii=False), encoding="utf-8")
