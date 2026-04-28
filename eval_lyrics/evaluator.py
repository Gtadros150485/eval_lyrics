from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import numpy as np

from .io import load
from .metrics import (
    wer, cer,
    hallucination_rate, coverage,
    timestamp_mae_words, timestamp_mae_lines,
)
from .models import LyricsDoc, TrackResult
from .normalise import normalise, tokenise


class Evaluator:

    def __init__(self, lang_override: Optional[str] = None) -> None:
        self.lang_override = lang_override

    def evaluate_track(self, ref: LyricsDoc, hyp: LyricsDoc) -> TrackResult:
        lang = self.lang_override or ref.language
        ref_text = ref.full_text
        hyp_text = hyp.full_text

        # Timestamp MAE
        ts_mae: Optional[float]
        if ref.has_word_timestamps and hyp.has_word_timestamps:
            ts_mae = timestamp_mae_words(ref.words, hyp.words)
        elif ref.has_line_timestamps and hyp.has_line_timestamps:
            ts_mae = timestamp_mae_lines(ref.lines, hyp.lines)
        else:
            ts_mae = None

        ref_toks = tokenise(normalise(ref_text, lang), lang)
        hyp_toks = tokenise(normalise(hyp_text, lang), lang)

        return TrackResult(
            track_id=ref.track_id,
            language=lang,
            wer=round(wer(ref_text, hyp_text, lang), 4),
            cer=round(cer(ref_text, hyp_text, lang), 4),
            hallucination_rate=round(hallucination_rate(ref_text, hyp_text, lang), 4),
            coverage=round(coverage(ref_text, hyp_text, lang), 4),
            timestamp_mae=round(ts_mae, 3) if ts_mae is not None else None,
            ref_token_count=len(ref_toks),
            hyp_token_count=len(hyp_toks),
        )

    # ── Folder-level batch evaluation ─────────────────────────────────────────

    def evaluate_folder(
        self,
        ref_dir: str | Path,
        pred_dir: str | Path,
        lang_filter: Optional[str] = None,
    ) -> List[TrackResult]:
        import logging
        log = logging.getLogger(__name__)

        ref_dir  = Path(ref_dir)
        pred_dir = Path(pred_dir)
        results: List[TrackResult] = []

        for ref_path in sorted(ref_dir.iterdir()):
            if ref_path.suffix not in (".json", ".lrc"):
                continue

            pred_path = pred_dir / (ref_path.stem + ".json")
            if not pred_path.exists():
                log.warning("No prediction for %s – skipping", ref_path.stem)
                continue

            try:
                ref = load(ref_path)
                hyp = load(pred_path)

                if lang_filter and ref.language != lang_filter:
                    continue

                result = self.evaluate_track(ref, hyp)
                results.append(result)
                log.info(
                    "%-40s WER=%5.3f CER=%5.3f HR=%5.3f Cov=%5.3f MAE=%s",
                    result.track_id,
                    result.wer,
                    result.cer,
                    result.hallucination_rate,
                    result.coverage,
                    f"{result.timestamp_mae:.3f}s" if result.timestamp_mae is not None else "N/A",
                )
            except Exception as exc:
                log.error("Failed on %s: %s", ref_path.stem, exc)

        return results

    @staticmethod
    def aggregate(results: List[TrackResult]) -> dict:
        if not results:
            return {}

        def _mean(vals):
            v = [x for x in vals if x is not None]
            return round(float(np.mean(v)), 4) if v else None

        def _stats(subset: List[TrackResult]) -> dict:
            return {
                "n": len(subset),
                "wer_mean":                _mean([r.wer                for r in subset]),
                "cer_mean":                _mean([r.cer                for r in subset]),
                "hallucination_rate_mean": _mean([r.hallucination_rate for r in subset]),
                "coverage_mean":           _mean([r.coverage           for r in subset]),
                "timestamp_mae_mean_s":    _mean([r.timestamp_mae      for r in subset]),
            }

        langs = sorted({r.language for r in results})
        return {
            "overall":      _stats(results),
            "per_language": {lang: _stats([r for r in results if r.language == lang])
                             for lang in langs},
        }
