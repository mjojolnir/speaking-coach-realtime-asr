from dataclasses import dataclass


@dataclass
class TranscriptEvent:
    text: str
    latency_ms: float
    audio_duration_s: float
    timestamp: float


@dataclass
class PauseEvent:
    duration_s: float
    timestamp: float
