"""Session controller bridging Gradio frontend sections with src/* core modules."""

from __future__ import annotations

import threading
from typing import Callable

import gradio as gr

from page.feedback import render_feedback_html
from page.history import (
    get_history_rows,
    get_recent_sessions,
    render_history_overview_html,
    render_session_inspector_html,
)
from page.monitor import (
    export_session_file,
    render_metrics_html,
    render_prompt_card_html,
    render_transcript_html,
)
from page.setup import get_cue_points, resolve_active_prompt
from src.analyzer import FluencyAnalyzer
from src.asr_engine import PauseEvent, RealtimeASREngine, TranscriptEvent
from src.feedback import generate_feedback, get_last_session, load_sessions, save_session


class CoachController:
    def __init__(
        self,
        engine_cls: type = RealtimeASREngine,
        load_sessions_fn: Callable[[], list[dict]] = load_sessions,
        save_session_fn: Callable = save_session,
        get_last_session_fn: Callable = get_last_session,
    ):
        self._load_sessions = load_sessions_fn
        self._save_session = save_session_fn
        self._get_last_session = get_last_session_fn

        self.engine = engine_cls(model_size="small.en")
        self.analyzer = FluencyAnalyzer()
        self.lock = threading.Lock()
        self.is_recording = False
        self.target_duration = 120
        self.active_mode = "General Practice"
        self.active_prompt = ""
        self.focus_mode = False
        self.auto_stop = False
        self.timer_chime = True
        self.show_cue_points = True
        self.session_seq = 0

    def _read_mic_level(self) -> tuple[float, float]:
        getter = getattr(self.engine, "get_current_rms", None)
        if callable(getter):
            rms = float(getter() or 0.0)
        else:
            rms = float(getattr(self.engine, "current_rms", 0.0) or 0.0)
        threshold = float(getattr(self.engine, "rms_threshold", 0.012) or 0.012)
        return rms, threshold

    def _on_transcript(self, ev: TranscriptEvent) -> None:
        with self.lock:
            self.analyzer.add_transcript(ev)

    def _on_pause(self, ev: PauseEvent) -> None:
        with self.lock:
            self.analyzer.add_pause(ev)

    def load_all_sessions(self) -> list[dict]:
        return self._load_sessions()

    def start(
        self,
        mode: str,
        selected_prompt: str,
        custom_prompt: str,
        duration_s: int,
        mic_id: int,
        focus_mode: bool = False,
        auto_stop: bool = False,
        timer_chime: bool = True,
        show_cue_points: bool = True,
    ):
        prompt = resolve_active_prompt(selected_prompt, custom_prompt)
        device = None if mic_id == -1 else int(mic_id)

        with self.lock:
            was_recording = self.is_recording
            self.is_recording = False

        if was_recording:
            self.engine.stop()

        with self.lock:
            self.target_duration = int(duration_s)
            self.active_mode = mode
            self.active_prompt = prompt
            self.focus_mode = bool(focus_mode)
            self.auto_stop = bool(auto_stop)
            self.timer_chime = bool(timer_chime)
            self.show_cue_points = bool(show_cue_points)
            self.session_seq += 1
            self.analyzer.start_session(mode=mode, prompt=prompt)
            self.is_recording = True

        self.engine.start(
            on_transcript=self._on_transcript,
            on_pause=self._on_pause,
            input_device=device,
        )

        with self.lock:
            summary = self.analyzer.get_summary()
            target = self.target_duration
            active_focus = self.focus_mode
            active_chime = self.timer_chime
            active_cues = self.show_cue_points
            seq = self.session_seq

        mic_rms, rms_threshold = self._read_mic_level()

        return (
            render_metrics_html(
                summary,
                target,
                True,
                mic_rms=mic_rms,
                rms_threshold=rms_threshold,
                focus_mode=active_focus,
                timer_chime=active_chime,
                session_seq=seq,
            ),
            render_transcript_html(summary.full_transcript, is_recording=True, focus_mode=active_focus),
            render_feedback_html([]),
            render_prompt_card_html(
                mode,
                prompt,
                is_recording=True,
                elapsed_s=summary.elapsed_seconds,
                target_s=target,
                focus_mode=active_focus,
                cue_points=get_cue_points(mode, prompt),
                show_cue_points=active_cues,
            ),
            "",
            '<div class="sc-copy-status"></div>',
            gr.update(interactive=False),
            gr.update(value=None, interactive=False),
            gr.update(value=None, interactive=False),
            gr.update(active=True),
            gr.update(interactive=False),
            gr.update(interactive=True),
        )

    def poll(self):
        with self.lock:
            summary = self.analyzer.get_summary()
            recording = self.is_recording
            target = self.target_duration
            mode = self.active_mode
            prompt = self.active_prompt
            active_focus = self.focus_mode
            active_auto_stop = self.auto_stop
            active_chime = self.timer_chime
            active_cues = self.show_cue_points
            seq = self.session_seq

        if recording and active_auto_stop and summary.elapsed_seconds >= max(1, target):
            return self.stop()

        mic_rms, rms_threshold = self._read_mic_level() if recording else (0.0, 0.012)
        return (
            render_metrics_html(
                summary,
                target,
                recording,
                mic_rms=mic_rms,
                rms_threshold=rms_threshold,
                focus_mode=active_focus,
                timer_chime=active_chime,
                session_seq=seq,
            ),
            render_transcript_html(summary.full_transcript, is_recording=recording, focus_mode=active_focus),
            gr.skip(),
            gr.skip(),
            render_prompt_card_html(
                mode,
                prompt,
                is_recording=recording,
                elapsed_s=summary.elapsed_seconds,
                target_s=target,
                focus_mode=active_focus,
                cue_points=get_cue_points(mode, prompt),
                show_cue_points=active_cues,
            ),
            "" if (recording and active_focus) else summary.full_transcript,
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
        )

    def update_options(
        self,
        focus_mode: bool,
        auto_stop: bool,
        timer_chime: bool,
        show_cue_points: bool = True,
        selected_mode: str = "",
        selected_prompt: str = "",
        custom_prompt: str = "",
    ):
        with self.lock:
            self.focus_mode = bool(focus_mode)
            self.auto_stop = bool(auto_stop)
            self.timer_chime = bool(timer_chime)
            self.show_cue_points = bool(show_cue_points)
            recording = self.is_recording
            if not recording:
                idle_mode = selected_mode or self.active_mode
                idle_prompt = resolve_active_prompt(selected_prompt, custom_prompt) or self.active_prompt
                return (
                    gr.skip(),
                    gr.skip(),
                    render_prompt_card_html(
                        idle_mode,
                        idle_prompt,
                        is_recording=False,
                        cue_points=get_cue_points(idle_mode, idle_prompt),
                        show_cue_points=self.show_cue_points,
                    ),
                )
            summary = self.analyzer.get_summary()
            target = self.target_duration
            mode = self.active_mode
            prompt = self.active_prompt
            active_focus = self.focus_mode
            active_chime = self.timer_chime
            active_cues = self.show_cue_points
            seq = self.session_seq

        mic_rms, rms_threshold = self._read_mic_level()
        return (
            render_metrics_html(
                summary,
                target,
                True,
                mic_rms=mic_rms,
                rms_threshold=rms_threshold,
                focus_mode=active_focus,
                timer_chime=active_chime,
                session_seq=seq,
            ),
            render_transcript_html(summary.full_transcript, is_recording=True, focus_mode=active_focus),
            render_prompt_card_html(
                mode,
                prompt,
                is_recording=True,
                elapsed_s=summary.elapsed_seconds,
                target_s=target,
                focus_mode=active_focus,
                cue_points=get_cue_points(mode, prompt),
                show_cue_points=active_cues,
            ),
        )

    def stop(self):
        with self.lock:
            was_recording = self.is_recording
            self.is_recording = False

        if was_recording:
            self.engine.stop()

        with self.lock:
            final_summary = self.analyzer.get_summary(finalize=True)
            target = self.target_duration
            mode = self.active_mode
            prompt = self.active_prompt
            active_chime = self.timer_chime
            active_cues = self.show_cue_points
            seq = self.session_seq

        prev_session = self._get_last_session()
        feedback_items = generate_feedback(final_summary, prev_session)
        if final_summary.total_words > 0:
            self._save_session(final_summary)

        sessions = self._load_sessions()
        has_sessions = bool(sessions)
        history_rows = get_history_rows(sessions)
        recent = get_recent_sessions(sessions)

        has_text = bool(final_summary.full_transcript.strip())
        md_path = export_session_file(final_summary, feedback_items, fmt="md") if has_text else None
        txt_path = export_session_file(final_summary, feedback_items, fmt="txt") if has_text else None

        # Indices 0..3 stay (metrics_html, transcript_html, feedback_html, history_rows) for QA-01.
        return (
            render_metrics_html(
                final_summary,
                target,
                False,
                mic_rms=0.0,
                focus_mode=False,
                timer_chime=active_chime,
                session_seq=seq,
            ),
            render_transcript_html(final_summary.full_transcript, is_recording=False, focus_mode=False),
            render_feedback_html(feedback_items),
            history_rows,
            render_prompt_card_html(
                mode,
                prompt,
                is_recording=False,
                target_s=target,
                focus_mode=False,
                cue_points=get_cue_points(mode, prompt),
                show_cue_points=active_cues,
            ),
            final_summary.full_transcript,
            gr.update(interactive=has_text),
            gr.update(value=md_path, interactive=bool(md_path)),
            gr.update(value=txt_path, interactive=bool(txt_path)),
            gr.update(visible=not has_sessions),
            gr.update(visible=has_sessions),
            render_history_overview_html(sessions),
            render_session_inspector_html(recent[0] if recent else None),
            gr.update(active=False),
            gr.update(interactive=True),
            gr.update(interactive=False),
        )

    def inspect_session(self, selected_idx: int | None) -> str:
        recent = get_recent_sessions(self._load_sessions())
        if selected_idx is None or not recent:
            return render_session_inspector_html(None)
        idx = max(0, min(int(selected_idx), len(recent) - 1))
        return render_session_inspector_html(recent[idx])

    def refresh_history(self):
        sessions = self._load_sessions()
        has_sessions = bool(sessions)
        recent = get_recent_sessions(sessions)
        return (
            gr.update(visible=not has_sessions),
            gr.update(visible=has_sessions),
            render_history_overview_html(sessions),
            get_history_rows(sessions),
            render_session_inspector_html(recent[0] if recent else None),
        )
