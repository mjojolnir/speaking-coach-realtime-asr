import html
import json
import threading
from pathlib import Path

import gradio as gr

from src.analyzer import FluencyAnalyzer, SessionSummary, highlight_fillers_html
from src.asr_engine import (
    PauseEvent,
    RealtimeASREngine,
    TranscriptEvent,
    list_input_devices,
)
from src.feedback import (
    generate_feedback,
    get_last_session,
    load_sessions,
    save_session,
)

PROMPTS_PATH = Path("data/prompts.json")


def load_prompts() -> dict[str, list[str]]:
    if PROMPTS_PATH.exists():
        with open(PROMPTS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"General Practice": ["Tell me about yourself and your goals."]}


def get_mic_choices() -> list[tuple[str, int]]:
    choices = [("Default System Microphone", -1)]
    for dev in list_input_devices():
        choices.append((f"[{dev['id']}] {dev['name']}", dev["id"]))
    return choices


def format_time(seconds: float) -> str:
    mins = int(seconds // 60)
    secs = int(seconds % 60)
    return f"{mins:02d}:{secs:02d}"


def render_metrics_html(summary: SessionSummary, target_s: int, is_recording: bool) -> str:
    if summary.wpm_status == "Ideal":
        wpm_color = "#22c55e"
    elif summary.wpm_status in ("Too Slow", "Too Fast"):
        wpm_color = "#f59e0b"
    else:
        wpm_color = "#9ca3af"

    filler_color = "#ef4444" if summary.total_fillers >= 4 else ("#f59e0b" if summary.total_fillers > 0 else "#22c55e")
    pause_color = "#ef4444" if summary.pause_count >= 3 else ("#f59e0b" if summary.pause_count > 0 else "#22c55e")

    status_badge = "🔴 RECORDING" if is_recording else "⚪ IDLE"
    time_warn = (
        " — Target tercapai, silakan klik Stop & Review"
        if (is_recording and summary.elapsed_seconds >= target_s)
        else ""
    )

    top_fillers = (
        ", ".join(
            f"{k} ({v}x)"
            for k, v in sorted(summary.filler_counts.items(), key=lambda x: x[1], reverse=True)[:3]
        )
        if summary.filler_counts
        else "None"
    )

    return f"""
    <div style="font-family: system-ui, -apple-system, sans-serif; color: var(--body-text-color);">
      <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; margin-bottom:12px; padding:10px 14px; background:var(--background-fill-secondary); border:1px solid var(--border-color-primary); border-radius:10px;">
        <span style="font-weight:700; color:var(--body-text-color);">{status_badge} | {format_time(summary.elapsed_seconds)} / {format_time(target_s)}{time_warn}</span>
        <span style="font-size:0.9em; color:var(--body-text-color-subdued);">Avg Latency: <span style="font-weight:700; color:var(--body-text-color);">{summary.avg_latency_ms:.0f} ms</span> &nbsp;|&nbsp; Words: <span style="font-weight:700; color:var(--body-text-color);">{summary.total_words}</span></span>
      </div>
      <div style="display:grid; grid-template-columns: repeat(3, 1fr); gap:12px;">
        <div style="padding:16px; border-radius:10px; border:1px solid var(--border-color-primary); background:var(--background-fill-secondary); text-align:center;">
          <div style="font-size:0.85em; color:var(--body-text-color-subdued); margin-bottom:4px;">Speaking Pace (WPM)</div>
          <div style="font-size:2.1em; font-weight:700; color:{wpm_color}; line-height:1.2;">{summary.wpm:.1f}</div>
          <div style="font-size:0.85em; font-weight:600; color:{wpm_color}; margin-top:4px;">{summary.wpm_status} (Target 120–150)</div>
        </div>
        <div style="padding:16px; border-radius:10px; border:1px solid var(--border-color-primary); background:var(--background-fill-secondary); text-align:center;">
          <div style="font-size:0.85em; color:var(--body-text-color-subdued); margin-bottom:4px;">Lexical Fillers</div>
          <div style="font-size:2.1em; font-weight:700; color:{filler_color}; line-height:1.2;">{summary.total_fillers}</div>
          <div style="font-size:0.85em; color:var(--body-text-color-subdued); margin-top:4px;">{html.escape(top_fillers)}</div>
        </div>
        <div style="padding:16px; border-radius:10px; border:1px solid var(--border-color-primary); background:var(--background-fill-secondary); text-align:center;">
          <div style="font-size:0.85em; color:var(--body-text-color-subdued); margin-bottom:4px;">Long Pauses (≥1.5s)</div>
          <div style="font-size:2.1em; font-weight:700; color:{pause_color}; line-height:1.2;">{summary.pause_count}</div>
          <div style="font-size:0.85em; color:var(--body-text-color-subdued); margin-top:4px;">Hesitation Counter</div>
        </div>
      </div>
    </div>
    """


def render_transcript_html(transcript: str) -> str:
    if not transcript.strip():
        body = '<span style="color:var(--body-text-color-subdued);">Transkrip real-time akan muncul di sini saat kamu mulai berbicara...</span>'
    else:
        safe_text = html.escape(transcript)
        body = highlight_fillers_html(safe_text)
    return f"""
    <div style="min-height:160px; max-height:300px; overflow-y:auto; padding:16px; border-radius:10px; border:1px solid var(--border-color-primary); background:var(--background-fill-secondary); color:var(--body-text-color); font-size:1.05em; line-height:1.7;">
      {body}
    </div>
    """


def render_feedback_html(feedback_items: list[dict]) -> str:
    if not feedback_items:
        return (
            '<div style="color:var(--body-text-color-subdued); padding:14px; border-radius:10px; '
            'border:1px dashed var(--border-color-primary); background:var(--background-fill-secondary);">'
            'Selesaikan sesi bicara lalu klik <span style="font-weight:700; color:var(--body-text-color);">Stop & Review</span> '
            'untuk melihat diagnosis & saran perbaikan.</div>'
        )

    color_map = {
        "good": ("#22c55e", "rgba(34, 197, 94, 0.12)"),
        "warning": ("#f59e0b", "rgba(245, 158, 11, 0.12)"),
        "alert": ("#ef4444", "rgba(239, 68, 68, 0.12)"),
    }
    cards = []
    for item in feedback_items:
        border_c, bg_c = color_map.get(item["level"], ("#9ca3af", "rgba(156, 163, 175, 0.12)"))
        cards.append(
            f"""
            <div style="padding:14px 16px; margin-bottom:10px; border-left:4px solid {border_c}; background:{bg_c}; border-radius:8px;">
              <div style="font-weight:700; color:{border_c}; margin-bottom:4px; font-size:0.95em;">{html.escape(item['category'])}</div>
              <div style="font-size:0.95em; line-height:1.55; color:var(--body-text-color);">{html.escape(item['message'])}</div>
            </div>
            """
        )
    return "".join(cards)


def get_history_rows(limit: int = 5) -> list[list]:
    sessions = load_sessions()
    rows = []
    for s in reversed(sessions[-limit:]):
        rows.append([
            s.get("timestamp", "-"),
            s.get("mode", "-"),
            s.get("elapsed_seconds", 0),
            s.get("wpm", 0),
            s.get("total_fillers", 0),
            s.get("pause_count", 0),
            s.get("avg_latency_ms", 0),
        ])
    return rows


class CoachController:
    def __init__(self):
        self.engine = RealtimeASREngine(model_size="small.en")
        self.analyzer = FluencyAnalyzer()
        self.lock = threading.Lock()
        self.is_recording = False
        self.target_duration = 120

    def _on_transcript(self, ev: TranscriptEvent):
        with self.lock:
            self.analyzer.add_transcript(ev)

    def _on_pause(self, ev: PauseEvent):
        with self.lock:
            self.analyzer.add_pause(ev)

    def start(self, mode: str, selected_prompt: str, custom_prompt: str, duration_s: int, mic_id: int):
        prompt = custom_prompt.strip() if custom_prompt and custom_prompt.strip() else selected_prompt
        device = None if mic_id == -1 else int(mic_id)

        with self.lock:
            if self.is_recording:
                self.engine.stop()
            self.target_duration = int(duration_s)
            self.analyzer.start_session(mode=mode, prompt=prompt)
            self.is_recording = True

        self.engine.start(
            on_transcript=self._on_transcript,
            on_pause=self._on_pause,
            input_device=device,
        )

        with self.lock:
            summary = self.analyzer.get_summary()

        return (
            render_metrics_html(summary, self.target_duration, True),
            render_transcript_html(summary.full_transcript),
            render_feedback_html([]),
            gr.update(active=True),
            gr.update(interactive=False),
            gr.update(interactive=True),
        )

    def poll(self):
        with self.lock:
            summary = self.analyzer.get_summary()
            recording = self.is_recording
            target = self.target_duration
        return (
            render_metrics_html(summary, target, recording),
            render_transcript_html(summary.full_transcript),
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

        prev_session = get_last_session()
        feedback_items = generate_feedback(final_summary, prev_session)
        if final_summary.total_words > 0:
            save_session(final_summary)

        return (
            render_metrics_html(final_summary, target, False),
            render_transcript_html(final_summary.full_transcript),
            render_feedback_html(feedback_items),
            get_history_rows(),
            gr.update(active=False),
            gr.update(interactive=True),
            gr.update(interactive=False),
        )


def build_app():
    prompts_map = load_prompts()
    modes = list(prompts_map.keys())
    initial_mode = modes[0]
    initial_prompts = prompts_map[initial_mode]
    controller = CoachController()

    with gr.Blocks(title="Local Real-Time English Speaking Coach") as demo:
        gr.Markdown(
            "# 🎙️ Local Real-Time English Speaking Coach\n"
            "100% Offline ASR (`faster-whisper small.en` + CUDA + VAD) — IELTS, LPDP, & Job Interview Practice"
        )

        # Panel 1: Setup Sesi
        with gr.Group():
            with gr.Row():
                mode_dd = gr.Dropdown(choices=modes, value=initial_mode, label="Mode Latihan", scale=2)
                duration_dd = gr.Dropdown(
                    choices=[
                        ("1 Menit (60s)", 60),
                        ("1,5 Menit (90s)", 90),
                        ("2 Menit (120s)", 120),
                        ("3 Menit (180s)", 180),
                    ],
                    value=120,
                    label="Durasi Target",
                    scale=1,
                )
                mic_dd = gr.Dropdown(choices=get_mic_choices(), value=-1, label="Input Mikrofon", scale=2)

            prompt_dd = gr.Dropdown(
                choices=initial_prompts,
                value=initial_prompts[0],
                label="Pertanyaan Latihan (Prompt)",
            )
            custom_prompt_tb = gr.Textbox(
                label="Custom Prompt (Opsional — isi jika ingin pakai pertanyaan sendiri)",
                placeholder="Ketik pertanyaan kustom di sini...",
            )

            with gr.Row():
                start_btn = gr.Button("▶️ Start Practice", variant="primary")
                stop_btn = gr.Button("⏹️ Stop & Review", variant="stop", interactive=False)

        # Panel 2: Live Monitor & Transcript
        metrics_html = gr.HTML(
            value=render_metrics_html(controller.analyzer.get_summary(), 120, False)
        )
        gr.Markdown("### Live Transcript *(lexical fillers di-highlight kuning)*")
        transcript_html = gr.HTML(value=render_transcript_html(""))

        # Panel 3: Post-Session Diagnostic Feedback
        gr.Markdown("### Post-Session Actionable Feedback")
        feedback_html = gr.HTML(value=render_feedback_html([]))

        # Panel 4: Riwayat Sesi Lokal
        with gr.Accordion("📊 Riwayat 5 Sesi Terakhir (data/sessions.json)", open=False):
            history_df = gr.Dataframe(
                headers=["Timestamp", "Mode", "Durasi (s)", "WPM", "Fillers", "Long Pauses", "Avg Latency (ms)"],
                value=get_history_rows(),
                interactive=False,
            )

        timer = gr.Timer(value=0.5, active=False)

        def update_prompts(selected_mode):
            items = prompts_map.get(selected_mode, [])
            return gr.update(choices=items, value=items[0] if items else "")

        mode_dd.change(fn=update_prompts, inputs=[mode_dd], outputs=[prompt_dd])

        start_btn.click(
            fn=controller.start,
            inputs=[mode_dd, prompt_dd, custom_prompt_tb, duration_dd, mic_dd],
            outputs=[metrics_html, transcript_html, feedback_html, timer, start_btn, stop_btn],
        )

        timer.tick(fn=controller.poll, outputs=[metrics_html, transcript_html])

        stop_btn.click(
            fn=controller.stop,
            outputs=[metrics_html, transcript_html, feedback_html, history_df, timer, start_btn, stop_btn],
        )

    return demo


if __name__ == "__main__":
    app = build_app()
    app.launch(server_name="127.0.0.1", server_port=7860, inbrowser=True)