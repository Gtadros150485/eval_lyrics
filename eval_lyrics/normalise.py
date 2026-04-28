from __future__ import annotations

import re
import unicodedata
from typing import List

try:
    import fugashi
    _tagger = fugashi.Tagger()
    _FUGASHI_AVAILABLE = True
except Exception:
    _FUGASHI_AVAILABLE = False

_PUNCT = re.compile(r"[^\w\s]", re.UNICODE)

_DIACRITIC_STRIP_LANGS = {"fr", "pt", "es", "it", "pl"}


def _strip_diacritics(text: str) -> str:
    #NFD decompose then remove combining marks
    return "".join(
        ch for ch in unicodedata.normalize("NFD", text)
        if unicodedata.category(ch) != "Mn"
    )


def normalise(text: str, lang: str) -> str:
    lang = lang.lower().strip()
    text = text.strip()

    if lang == "jp":
        # Keep CJK unified ideographs, hiragana, katakana, fullwidth space
        text = re.sub(r"[^\u3000-\u9fff\u30a0-\u30ff\u3040-\u309f\s]", "", text)
        return re.sub(r"\s+", " ", text).strip()

    text = text.lower()

    if lang in _DIACRITIC_STRIP_LANGS:
        text = _strip_diacritics(text)

    text = _PUNCT.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


def tokenise(text: str, lang: str) -> List[str]:
    if lang == "jp":
        if _FUGASHI_AVAILABLE:
            return [w.surface for w in _tagger(text) if w.surface.strip()]
        # Fallback: character-level is still meaningful for CER
        return list(text.replace(" ", ""))

    return text.split()
