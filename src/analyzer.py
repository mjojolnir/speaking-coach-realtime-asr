import re
import time
from dataclasses import dataclass, field
from typing import Optional

from src.asr_engine import PauseEvent, TranscriptEvent

LEXICAL_FILLERS = [
    "actually",
    "basically",
    "literally",
    "you know",
    "i mean",
    "sort of",
    "kind of",
]


@dataclass
class SessionSummary:
    mode: str
    prompt: str
    elapsed_seconds: float
    total_words: int
    wpm: float
    wpm_status: str
    total_fillers: int
    fillers_per_min: float
    filler_counts: dict[str, int]
    pause_count: int
    long_pauses: list[float]
    avg_latency_ms: float
    full_transcript: str
    timestamp: str = ""

    def to_dict(self) -> dict:
        return {
            "timestamp": self.timestamp,
            "mode": self.mode,
            "prompt": self.prompt,
            "elapsed_seconds": round(self.elapsed_seconds, 1),
            "total_words": self.total_words,
            "wpm": round(self.wpm, 1),
            "wpm_status": self.wpm_status,
            "total_fillers": self.total_fillers,
            "fillers_per_min": round(self.fillers_per_min, 2),
            "filler_counts": self.filler_counts,
            "pause_count": self.pause_count,
            "long_pauses": [round(p, 2) for p in self.long_pauses],
            "avg_latency_ms": round(self.avg_latency_ms, 1),
            "full_transcript": self.full_transcript,
        }


def detect_fillers(text: str) -> dict[str, int]:
    lower_text = text.lower()
    found: dict[str, int] = {}
    for filler in LEXICAL_FILLERS:
        matches = re.findall(rf"\b{re.escape(filler)}\b", lower_text)
        if matches:
            found[filler] = len(matches)
    return found


def highlight_fillers_html(text: str) -> str:
    """Menandai lexical fillers dengan highlight kuning-oranye untuk UI."""
    highlighted = text
    for filler in sorted(LEXICAL_FILLERS, key=len, reverse=True):
        pattern = re.compile(rf"(\b{re.escape(filler)}\b)", re.IGNORECASE)
        highlighted = pattern.sub(
            r'<mark style="background-color:#ffe082;color:#000;padding:0 4px;border-radius:3px;">\1</mark>',
            highlighted,
        )
    return highlighted


class FluencyAnalyzer:
    def __init__(self):
        self.reset()

    def reset(self, mode: str = "General Practice", prompt: str = ""):
        self.mode = mode
        self.prompt = prompt
        self.start_time: Optional[float] = None
        self.end_time: Optional[float] = None
        self.segments: list[str] = []
        self.latencies_ms: list[float] = []
        self.filler_counts: dict[str, int] = {}
        self.long_pauses: list[float] = []
        self.total_words: int = 0

    def start_session(self, mode: str = "General Practice", prompt: str = ""):
        self.reset(mode=mode, prompt=prompt)
        self.start_time = time.time()

    def add_transcript(self, event: TranscriptEvent) -> dict[str, int]:
        if self.start_time is None:
            self.start_time = time.time()

        text = event.text.strip()
        if not text:
            return {}

        self.segments.append(text)
        self.latencies_ms.append(event.latency_ms)

        words = re.findall(r"\b[\w']+\b", text)
        self.total_words += len(words)

        found = detect_fillers(text)
        for k, v in found.items():
            self.filler_counts[k] = self.filler_counts.get(k, 0) + v
        return found

    def add_pause(self, event: PauseEvent):
        self.long_pauses.append(event.duration_s)

    def _classify_wpm(self, wpm: float) -> str:
        if self.total_words == 0:
            return "Waiting..."
        if wpm < 120:
            return "Too Slow"
        if wpm <= 150:
            return "Ideal"
        return "Too Fast"

    def get_summary(self, finalize: bool = False) -> SessionSummary:
        now = time.time()
        if finalize and self.end_time is None:
            self.end_time = now

        ref_end = self.end_time if self.end_time is not None else now
        elapsed = max(0.0, ref_end - self.start_time) if self.start_time else 0.0

        # Hindari lonjakan WPM ekstrem pada 3 detik pertama
        minutes = max(elapsed / 60.0, 3.0 / 60.0) if self.total_words > 0 else 1.0
        wpm = (self.total_words / minutes) if self.total_words > 0 else 0.0
        total_fillers = sum(self.filler_counts.values())
        fillers_per_min = (total_fillers / minutes) if elapsed > 0 else 0.0
        avg_latency = (
            sum(self.latencies_ms) / len(self.latencies_ms)
            if self.latencies_ms
            else 0.0
        )

        return SessionSummary(
            mode=self.mode,
            prompt=self.prompt,
            elapsed_seconds=elapsed,
            total_words=self.total_words,
            wpm=wpm,
            wpm_status=self._classify_wpm(wpm),
            total_fillers=total_fillers,
            fillers_per_min=fillers_per_min,
            filler_counts=dict(self.filler_counts),
            pause_count=len(self.long_pauses),
            long_pauses=list(self.long_pauses),
            avg_latency_ms=avg_latency,
            full_transcript=" ".join(self.segments),
            timestamp=time.strftime("%Y-%m-%d %H:%M:%S"),
        )