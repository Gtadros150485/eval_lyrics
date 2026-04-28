import json
import re
from pathlib import Path

from .models import LyricsDoc, Word, Line

def _words_from_raw(raw_words: list) -> list[Word]:
    words = []
    for w in raw_words:
        text = w.get("word") or w.get("text") or ""
        words.append(Word(
            text=text.strip(),
            start=w.get("start"),
            end=w.get("end"),
        ))
    return [w for w in words if w.text]


def _lines_from_raw(raw_lines: list) -> list[Line]:
    lines = []
    for l in raw_lines:
        text = l.get("text") or ""
        lines.append(Line(text=text.strip(), start=l.get("start")))
    return [l for l in lines if l.text]


def load_json(path: Path, default_lang: str = "en") -> LyricsDoc:
    data = json.loads(path.read_text(encoding="utf-8"))

    return LyricsDoc(
        track_id=data.get("track_id", path.stem),
        language=data.get("language", default_lang),
        words=_words_from_raw(data.get("words", [])),
        lines=_lines_from_raw(data.get("lines", [])),
    )


_LRC_PATTERN = re.compile(r"\[(\d+):(\d+(?:\.\d+)?)\](.*)")


def load_lrc(path: Path, lang: str = "en") -> LyricsDoc:
    lines: list[Line] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        m = _LRC_PATTERN.match(raw.strip())
        if m:
            minutes, seconds, text = m.groups()
            start = int(minutes) * 60 + float(seconds)
            if text.strip():
                lines.append(Line(text=text.strip(), start=start))

    return LyricsDoc(track_id=path.stem, language=lang, lines=lines)


# ── Unified loader ────────────────────────────────────────────────────────────

def load(path: Path, lang: str = "en") -> LyricsDoc:
    """
    Load any supported format.  Format is inferred from file extension.

    Supports: .json  .lrc
    """
    path = Path(path)
    if path.suffix == ".lrc":
        return load_lrc(path, lang=lang)
    if path.suffix == ".json":
        return load_json(path, default_lang=lang)
    raise ValueError(f"Unsupported file format: {path.suffix!r}")
