from __future__ import annotations

from typing import List, Optional

import numpy as np

from .models import Word, Line
from .normalise import normalise, tokenise
try:
    from jiwer import wer as _jiwer_wer, cer as _jiwer_cer
    _JIWER = True
except ImportError:
    _JIWER = False

def _levenshtein(a: List[str], b: List[str]) -> int:
    #Standard O(m·n) Levenshtein distance
    m, n = len(a), len(b)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev, dp[0] = dp[0], i
        for j in range(1, n + 1):
            temp = dp[j]
            dp[j] = prev if a[i - 1] == b[j - 1] else 1 + min(prev, dp[j], dp[j - 1])
            prev = temp
    return dp[n]



def wer(ref_text: str, hyp_text: str, lang: str) -> float:
    ref = normalise(ref_text, lang)
    hyp = normalise(hyp_text, lang)

    if _JIWER and lang != "jp":
        return min(1.0, float(_jiwer_wer(ref, hyp)))

    ref_toks = tokenise(ref, lang)
    hyp_toks = tokenise(hyp, lang)
    if not ref_toks:
        return 0.0 if not hyp_toks else 1.0
    return min(1.0, _levenshtein(ref_toks, hyp_toks) / len(ref_toks))


def cer(ref_text: str, hyp_text: str, lang: str) -> float:

    ref = normalise(ref_text, lang)
    hyp = normalise(hyp_text, lang)

    if _JIWER:
        return min(1.0, float(_jiwer_cer(ref, hyp)))

    ref_chars = list(ref.replace(" ", ""))
    hyp_chars = list(hyp.replace(" ", ""))
    if not ref_chars:
        return 0.0 if not hyp_chars else 1.0
    return min(1.0, _levenshtein(ref_chars, hyp_chars) / len(ref_chars))

def _ts(entry) -> float:
    #Extract start timestamp from a Word or Line, defaulting to 0.0.
    return entry.start if entry.start is not None else 0.0


def timestamp_mae_words(ref_words: List[Word], hyp_words: List[Word]) -> Optional[float]:
    if not ref_words or not hyp_words:
        return None

    def surface(w: Word) -> str:
        return normalise(w.text, "en")   # lang-neutral for matching purposes
    hyp_index: dict[str, list[Word]] = {}
    for w in hyp_words:
        hyp_index.setdefault(surface(w), []).append(w)

    errors: list[float] = []
    used_ids: set[int] = set()

    for rw in ref_words:
        key = surface(rw)
        candidates = [hw for hw in hyp_index.get(key, []) if id(hw) not in used_ids]
        if not candidates:
            continue
        ref_ts = _ts(rw)
        best = min(candidates, key=lambda hw: abs(_ts(hw) - ref_ts))
        used_ids.add(id(best))
        errors.append(abs(ref_ts - _ts(best)))

    return float(np.mean(errors)) if errors else None


def timestamp_mae_lines(ref_lines: List[Line], hyp_lines: List[Line]) -> Optional[float]:
    if not ref_lines or not hyp_lines:
        return None

    errors = [
        abs(_ts(rl) - _ts(hl))
        for rl, hl in zip(ref_lines, hyp_lines)
        if rl.start is not None and hl.start is not None
    ]
    return float(np.mean(errors)) if errors else None

def hallucination_rate(ref_text: str, hyp_text: str, lang: str) -> float:
    ref_vocab = set(tokenise(normalise(ref_text, lang), lang))
    hyp_toks  = tokenise(normalise(hyp_text, lang), lang)
    if not hyp_toks:
        return 0.0
    return sum(1 for t in hyp_toks if t not in ref_vocab) / len(hyp_toks)

def coverage(ref_text: str, hyp_text: str, lang: str) -> float:
    ref_types = set(tokenise(normalise(ref_text, lang), lang))
    hyp_types = set(tokenise(normalise(hyp_text, lang), lang))
    if not ref_types:
        return 1.0
    return len(ref_types & hyp_types) / len(ref_types)
