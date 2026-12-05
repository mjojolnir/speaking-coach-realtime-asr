"""QA-01 Automated Stress Test & Regression Suite.

Run from repository root:
    python experiments/qa_stress_test.py
"""

from __future__ import annotations

import argparse
import html
import sys
import tempfile
import threading
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analyzer import (
    LEXICAL_FILLERS,
    FluencyAnalyzer,
    SessionSummary,
    detect_fillers,
    highlight_fillers_html,
)
from src.asr_engine import PauseEvent, RealtimeASREngine, TranscriptEvent
from src.feedback import generate_feedback, get_last_session, load_sessions, save_session


def test_analyzer_unit() -> None:
    assert len(LEXICAL_FILLERS) == 7, f"Expected 7 fillers, got {len(LEXICAL_FILLERS)}"
    sample = (
        "Actually, I am basically working on this, you know, I mean it is literally "
        "sort of ready and kind of clean, like so well right."
    )
    found = detect_fillers(sample)
    for filler in LEXICAL_FILLERS:
        assert found.get(filler) == 1, f"Missing filler {filler!r} in {found}"
    for forbidden in ("like", "so", "well", "right"):
        assert forbidden not in found, f"Ambiguous word {forbidden!r} must not be counted"

    escaped = html.escape("Actually <script>alert(1)</script> you know")
    hl = highlight_fillers_html(escaped)
    assert "<mark " in hl and "&lt;script&gt;" in hl

    analyzer = FluencyAnalyzer()
    analyzer.start_session(mode="IELTS Speaking Part 2", prompt="Test prompt")
    assert analyzer.get_summary().wpm_status == "Waiting..."

    # Verify 3-second floor avoids extreme early WPM spikes
    analyzer.start_time = time.time() - 0.5
    analyzer.add_transcript(
        TranscriptEvent(
            text="one two three four five six",
            latency_ms=180.0,
            audio_duration_s=1.0,
            timestamp=time.time(),
        )
    )
    early_summary = analyzer.get_summary()
    assert 115.0 <= early_summary.wpm <= 125.0, f"Unexpected early WPM: {early_summary.wpm}"

    assert analyzer._classify_wpm(119.9) == "Too Slow"
    assert analyzer._classify_wpm(120.0) == "Ideal"
    assert analyzer._classify_wpm(150.0) == "Ideal"
    assert analyzer._classify_wpm(150.1) == "Too Fast"


def test_feedback_and_persistence() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        log_path = Path(tmpdir) / "sessions.json"
        s1 = SessionSummary(
            mode="IELTS Speaking Part 2",
            prompt="Prompt 1",
            elapsed_seconds=120.0,
            total_words=270,
            wpm=135.0,
            wpm_status="Ideal",
            total_fillers=0,
            fillers_per_min=0.0,
            filler_counts={},
            pause_count=0,
            long_pauses=[],
            avg_latency_ms=210.0,
            full_transcript="Clean fluent speech.",
            timestamp="2026-12-04 10:00:00",
        )
        fb1 = generate_feedback(s1)
        assert len(fb1) == 3
        assert all(item["level"] == "good" for item in fb1)
        save_session(s1, log_path=log_path)

        prev = get_last_session(log_path=log_path)
        assert prev is not None and prev["wpm"] == 135.0

        s2 = SessionSummary(
            mode="LPDP Scholarship Interview",
            prompt="Prompt 2",
            elapsed_seconds=120.0,
            total_words=340,
            wpm=170.0,
            wpm_status="Too Fast",
            total_fillers=5,
            fillers_per_min=2.5,
            filler_counts={"actually": 3, "you know": 2},
            pause_count=3,
            long_pauses=[1.7, 2.1, 1.9],
            avg_latency_ms=245.0,
            full_transcript="Fast speech with fillers.",
            timestamp="2026-12-04 10:05:00",
        )
        fb2 = generate_feedback(s2, prev)
        assert len(fb2) == 4
        levels = {item["category"]: item["level"] for item in fb2}
        assert levels["Pacing (WPM)"] == "warning"
        assert levels["Lexical Fillers"] == "alert"
        assert levels["Pause & Hesitation"] == "alert"
        assert levels["Progress vs Sesi Sebelumnya"] == "warning"
        save_session(s2, log_path=log_path)

        assert len(load_sessions(log_path=log_path)) == 2


def test_overlap_deduplication() -> None:
    dummy = object.__new__(RealtimeASREngine)
    dummy._last_words = []
    assert dummy._deduplicate_overlap("We are building local AI tools.") == "We are building local AI tools."
    assert dummy._deduplicate_overlap("Local AI tools are very fast.") == "are very fast."
    assert dummy._deduplicate_overlap("very fast, and totally offline.") == "and totally offline."
    assert dummy._deduplicate_overlap("New unrelated sentence.") == "New unrelated sentence."


def test_three_session_controller_stress() -> None:
    import app as app_mod

    class FakeEngine:
        def __init__(self, *args, **kwargs):
            self._running = False
            self._thread = None
            self._on_transcript = None

        def start(self, on_transcript, on_pause=None, input_device=None):
            self._running = True
            self._on_transcript = on_transcript

            def worker():
                # Simulate callback concurrency while start/stop/poll run
                time.sleep(0.02)
                if self._running:
                    on_transcript(
                        TranscriptEvent(
                            text="Actually this is a simulated chunk for stress testing.",
                            latency_ms=190.0,
                            audio_duration_s=2.0,
                            timestamp=time.time(),
                        )
                    )
                    if on_pause:
                        on_pause(PauseEvent(duration_s=1.8, timestamp=time.time()))

            self._thread = threading.Thread(target=worker, daemon=True)
            self._thread.start()

        def stop(self):
            self._running = False
            if self._thread is not None:
                self._thread.join(timeout=2.0)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_log = Path(tmpdir) / "sessions.json"
        with (
            patch.object(app_mod, "RealtimeASREngine", FakeEngine),
            patch.object(app_mod, "load_sessions", lambda: load_sessions(log_path=tmp_log)),
            patch.object(app_mod, "save_session", lambda s: save_session(s, log_path=tmp_log)),
            patch.object(app_mod, "get_last_session", lambda: get_last_session(log_path=tmp_log)),
        ):
            ctrl = app_mod.CoachController()
            durations = [120, 150, 180]
            for idx, dur in enumerate(durations, start=1):
                ctrl.start("IELTS Speaking Part 2", f"Prompt {idx}", "", dur, -1)
                # Exercise concurrent polling + callback traffic
                for _ in range(15):
                    ctrl.poll()
                    time.sleep(0.005)
                # Also verify calling start() while recording doesn't deadlock
                if idx == 1:
                    ctrl.start("IELTS Speaking Part 2", f"Restarted {idx}", "", dur, -1)
                    time.sleep(0.04)
                metrics_html, transcript_html, feedback_html, history_rows, *_ = ctrl.stop()
                assert "IDLE" in metrics_html
                assert "simulated chunk" in transcript_html
                assert "Pacing (WPM)" in feedback_html
                assert len(history_rows) == idx

            saved = load_sessions(log_path=tmp_log)
            assert len(saved) == 3, f"Expected 3 saved sessions, got {len(saved)}"


def test_cuda_asr_smoke() -> None:
    import torch

    assert torch.cuda.is_available(), "CUDA is required for RealtimeASREngine default configuration"
    engine = RealtimeASREngine(model_size="small.en", device="cuda", compute_type="float16")
    captured: list[TranscriptEvent] = []
    # 1.0s low-amplitude sine wave (tests pipeline path without hanging)
    t = np.linspace(0, 1.0, 16000, endpoint=False, dtype=np.float32)
    audio_block = 0.02 * np.sin(2 * np.pi * 220 * t)
    # Verify CUDA encoder & decoder actually execute (not skipped by VAD)
    segments, _ = engine.model.transcribe(audio_block, language="en", beam_size=1, vad_filter=False)
    list(segments)
    engine._transcribe_chunk([audio_block], captured.append)
    del engine
    torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description="QA-01 Automated Stress Test & Regression Suite")
    parser.add_argument("--skip-cuda", action="store_true", help="Skip live CUDA model load smoke test")
    args = parser.parse_args()

    tests = [
        ("Analyzer unit checks", test_analyzer_unit),
        ("Feedback & JSON persistence", test_feedback_and_persistence),
        ("Overlap deduplication", test_overlap_deduplication),
        ("3x controller stress & deadlock check", test_three_session_controller_stress),
    ]
    if not args.skip_cuda:
        tests.append(("Live CUDA small.en smoke test", test_cuda_asr_smoke))

    print("=== QA-01 Stress Test Suite ===")
    for name, fn in tests:
        t0 = time.perf_counter()
        fn()
        dt = (time.perf_counter() - t0) * 1000
        print(f"[PASS] {name} ({dt:.1f} ms)")

    print("\nAll QA-01 automated checks passed.")


if __name__ == "__main__":
    main()
