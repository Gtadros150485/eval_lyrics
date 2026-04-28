from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class Word:
    text: str
    start: Optional[float] = None   # seconds
    end: Optional[float] = None     # seconds


@dataclass
class Line:
    text: str
    start: Optional[float] = None   # seconds


@dataclass
class LyricsDoc:
    track_id: str
    language: str
    words: List[Word] = field(default_factory=list)
    lines: List[Line] = field(default_factory=list)

    @property
    def full_text(self) -> str:
        if self.words:
            return " ".join(w.text for w in self.words)
        return " ".join(l.text for l in self.lines)

    @property
    def has_word_timestamps(self) -> bool:
        return bool(self.words) and self.words[0].start is not None

    @property
    def has_line_timestamps(self) -> bool:
        return bool(self.lines) and self.lines[0].start is not None


@dataclass
class TrackResult:
    track_id: str
    language: str


    wer: float
    cer: float
    hallucination_rate: float
    coverage: float

    timestamp_mae: Optional[float]      # Mean |ref_ts - hyp_ts| in seconds

    ref_token_count: int
    hyp_token_count: int
