"""Right-column Live Stage: cue card, 1+2 metrics HUD, transcript, and export."""

from __future__ import annotations

import html
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import gradio as gr

from src.analyzer import SessionSummary, highlight_fillers_html


def format_time(seconds: float) -> str:
    total = max(0, int(seconds))
    return f"{total // 60:02d}:{total % 60:02d}"


def render_prompt_card_html(mode: str, prompt: str, is_recording: bool = False) -> str:
    safe_mode = html.escape(mode or "Practice Mode")
    safe_prompt = html.escape(
        prompt.strip() if prompt and prompt.strip() else "Pilih pertanyaan latihan atau tulis Custom Prompt di panel kiri."
    )
    cls = " is-recording" if is_recording else ""
    state = "LIVE CUE CARD" if is_recording else "ACTIVE PROMPT"
    return f"""
    <div class="sc-cue-card{cls}">
      <div class="sc-cue-meta">
        <span class="sc-mode-badge">{safe_mode}</span>
        <span class="sc-cue-tag sc-mono">{state}</span>
      </div>
      <div class="sc-cue-text">{safe_prompt}</div>
    </div>
    """


def render_metrics_html(summary: SessionSummary, target_s: int, is_recording: bool) -> str:
    if summary.wpm_status == "Ideal":
        wpm_color, wpm_bg = "var(--sc-green)", "var(--sc-green-soft)"
    elif summary.wpm_status in ("Too Slow", "Too Fast"):
        wpm_color, wpm_bg = "var(--sc-amber-ink)", "var(--sc-amber-soft)"
    else:
        wpm_color, wpm_bg = "var(--sc-muted)", "var(--sc-surface)"

    if summary.total_fillers >= 4:
        filler_color, filler_bg, filler_state = "var(--sc-danger)", "var(--sc-danger-soft)", "High"
    elif summary.total_fillers > 0:
        filler_color, filler_bg, filler_state = "var(--sc-amber-ink)", "var(--sc-amber-soft)", "Watch"
    else:
        filler_color, filler_bg, filler_state = "var(--sc-green)", "var(--sc-green-soft)", "Clean"

    if summary.pause_count >= 3:
        pause_color, pause_bg, pause_state = "var(--sc-danger)", "var(--sc-danger-soft)", "Frequent"
    elif summary.pause_count > 0:
        pause_color, pause_bg, pause_state = "var(--sc-amber-ink)", "var(--sc-amber-soft)", "Mild"
    else:
        pause_color, pause_bg, pause_state = "var(--sc-green)", "var(--sc-green-soft)", "Smooth"

    status_html = (
        '<span class="sc-rec-badge live"><span class="sc-pulse-dot"></span>RECORDING</span>'
        if is_recording
        else '<span class="sc-rec-badge idle"><span class="sc-dot"></span>IDLE</span>'
    )

    safe_target = max(1, int(target_s))
    progress_pct = min(100.0, (summary.elapsed_seconds / safe_target) * 100.0)
    target_reached = summary.elapsed_seconds >= safe_target

    if target_reached and is_recording:
        progress_color = "var(--sc-amber)"
        target_badge = '<span class="sc-target-alert">Target tercapai &mdash; klik Stop &amp; Review</span>'
    else:
        progress_color = "var(--sc-brand)" if is_recording else "var(--sc-green)"
        target_badge = ""

    marker_html = ""
    if summary.total_words > 0:
        marker_pct = max(2.0, min(98.0, (summary.wpm / 200.0) * 100.0))
        marker_color = "var(--sc-green)" if summary.wpm_status == "Ideal" else "var(--sc-amber)"
        marker_html = f'<div class="sc-gauge-marker" style="left:{marker_pct:.1f}%; background:{marker_color};"></div>'

    if summary.filler_counts:
        top_items = sorted(summary.filler_counts.items(), key=lambda x: x[1], reverse=True)[:4]
        filler_detail_html = (
            '<div class="sc-filler-pills">'
            + "".join(f'<span class="sc-filler-tag sc-mono">{html.escape(k)} &times;{v}</span>' for k, v in top_items)
            + "</div>"
        )
    else:
        filler_detail_html = '<div class="sc-metric-sub">Tidak ada filler terdeteksi</div>'

    pause_detail = (
        f"Terlama {max(summary.long_pauses):.1f}s &middot; Hesitation Counter"
        if summary.long_pauses
        else "Hesitation Counter (&ge;1.5s)"
    )

    return f"""
    <div>
      <div class="sc-status-shell">
        <div class="sc-status-top">
          <div class="sc-status-left">
            {status_html}
            <span class="sc-timer-readout sc-mono">
              {format_time(summary.elapsed_seconds)} <span class="sc-timer-target">/ {format_time(safe_target)}</span>
            </span>
            {target_badge}
          </div>
          <div class="sc-status-right sc-mono">
            <span>Latency: <strong>{summary.avg_latency_ms:.0f} ms</strong></span>
            <span>Words: <strong>{summary.total_words}</strong></span>
          </div>
        </div>
        <div class="sc-progress-track">
          <div class="sc-progress-fill" style="width:{progress_pct:.1f}%; background:{progress_color};"></div>
        </div>
      </div>

      <div class="sc-metrics-stack">
        <div class="sc-metric-card">
          <div class="sc-metric-head">
            <span class="sc-metric-label">Speaking Pace</span>
            <span class="sc-metric-chip" style="color:{wpm_color}; background:{wpm_bg};">{html.escape(summary.wpm_status)}</span>
          </div>
          <div class="sc-pace-row">
            <div class="sc-metric-value sc-mono" style="color:{wpm_color};">{summary.wpm:.1f}<span class="sc-metric-unit">WPM</span></div>
            <div class="sc-metric-sub">Zona ideal IELTS &amp; interview: <strong style="color:var(--sc-green);">120&ndash;150 WPM</strong></div>
          </div>
          <div>
            <div class="sc-gauge-track">
              <div class="sc-gauge-ideal" title="Ideal Band: 120-150 WPM"></div>
              {marker_html}
            </div>
            <div class="sc-gauge-ticks sc-mono">
              <span>0</span>
              <span>60</span>
              <span style="color:var(--sc-green); font-weight:700;">120&ndash;150 Ideal</span>
              <span>200+</span>
            </div>
          </div>
        </div>

        <div class="sc-metrics-pair">
          <div class="sc-metric-card">
            <div class="sc-metric-head">
              <span class="sc-metric-label">Lexical Fillers</span>
              <span class="sc-metric-chip" style="color:{filler_color}; background:{filler_bg};">{filler_state}</span>
            </div>
            <div class="sc-metric-value sc-mono" style="color:{filler_color};">{summary.total_fillers}</div>
            {filler_detail_html}
          </div>

          <div class="sc-metric-card">
            <div class="sc-metric-head">
              <span class="sc-metric-label">Long Pauses</span>
              <span class="sc-metric-chip" style="color:{pause_color}; background:{pause_bg};">{pause_state}</span>
            </div>
            <div class="sc-metric-value sc-mono" style="color:{pause_color};">{summary.pause_count}</div>
            <div class="sc-metric-sub">{pause_detail}</div>
          </div>
        </div>
      </div>
    </div>
    """


def render_transcript_html(transcript: str, is_recording: bool = False) -> str:
    if not transcript.strip():
        title = "Mendengarkan suara mikrofon..." if is_recording else "Belum ada transkrip sesi"
        detail = (
            "Mulai jawab pertanyaan di atas dalam Bahasa Inggris. Transkrip muncul otomatis per frasa."
            if is_recording
            else "Klik <strong>Start Practice</strong> lalu mulai berbicara. Lexical fillers akan otomatis ditandai."
        )
        body = f'<div class="sc-empty-state"><div class="sc-empty-title">{title}</div><div>{detail}</div></div>'
    else:
        body = highlight_fillers_html(html.escape(transcript))
    return f'<div class="sc-transcript-box">{body}</div>'


def export_session_file(summary: SessionSummary, feedback_items: list[dict], fmt: str = "md") -> Optional[str]:
    if not summary.full_transcript.strip():
        return None

    export_dir = Path(tempfile.gettempdir()) / "speaking_coach_exports"
    export_dir.mkdir(parents=True, exist_ok=True)
    ext = "md" if fmt == "md" else "txt"
    out_path = export_dir / f"speaking_session_{time.strftime('%Y%m%d_%H%M%S')}.{ext}"

    fillers_line = (
        ", ".join(f"{k} ({v}x)" for k, v in sorted(summary.filler_counts.items(), key=lambda x: x[1], reverse=True))
        if summary.filler_counts
        else "None"
    )

    if ext == "md":
        lines = [
            "# English Speaking Coach — Session Report",
            "",
            f"- **Timestamp:** {summary.timestamp}",
            f"- **Mode:** {summary.mode}",
            f"- **Prompt:** {summary.prompt}",
            f"- **Duration:** {format_time(summary.elapsed_seconds)} ({summary.elapsed_seconds:.1f}s)",
            f"- **Speaking Pace:** {summary.wpm:.1f} WPM ({summary.wpm_status})",
            f"- **Total Words:** {summary.total_words}",
            f"- **Lexical Fillers:** {summary.total_fillers} ({fillers_line})",
            f"- **Long Pauses (>=1.5s):** {summary.pause_count}",
            f"- **Avg ASR Latency:** {summary.avg_latency_ms:.0f} ms",
            "",
            "## Transcript",
            "",
            summary.full_transcript,
            "",
            "## Diagnostic Feedback",
            "",
            *[f"- **{item['category']} [{item['level'].upper()}]:** {item['message']}" for item in feedback_items],
        ]
    else:
        lines = [
            "ENGLISH SPEAKING COACH - SESSION REPORT",
            "=" * 44,
            f"Timestamp     : {summary.timestamp}",
            f"Mode          : {summary.mode}",
            f"Prompt        : {summary.prompt}",
            f"Duration      : {format_time(summary.elapsed_seconds)} ({summary.elapsed_seconds:.1f}s)",
            f"Speaking Pace : {summary.wpm:.1f} WPM ({summary.wpm_status})",
            f"Total Words   : {summary.total_words}",
            f"Fillers       : {summary.total_fillers} ({fillers_line})",
            f"Long Pauses   : {summary.pause_count}",
            f"Avg Latency   : {summary.avg_latency_ms:.0f} ms",
            "",
            "TRANSCRIPT",
            "-" * 44,
            summary.full_transcript,
            "",
            "DIAGNOSTIC FEEDBACK",
            "-" * 44,
            *[f"[{item['level'].upper()}] {item['category']}: {item['message']}" for item in feedback_items],
        ]

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(out_path)


@dataclass
class MonitorSection:
    prompt_card_html: gr.HTML
    metrics_html: gr.HTML


@dataclass
class TranscriptSection:
    transcript_html: gr.HTML
    raw_transcript_tb: gr.Textbox
    copy_btn: gr.Button
    copy_status_html: gr.HTML
    export_md_btn: gr.DownloadButton
    export_txt_btn: gr.DownloadButton


def build_monitor_section(
    initial_mode: str,
    initial_prompt: str,
    initial_summary: SessionSummary,
    initial_target_s: int = 120,
) -> MonitorSection:
    return MonitorSection(
        prompt_card_html=gr.HTML(value=render_prompt_card_html(initial_mode, initial_prompt, is_recording=False)),
        metrics_html=gr.HTML(value=render_metrics_html(initial_summary, initial_target_s, is_recording=False)),
    )


def build_transcript_section() -> TranscriptSection:
    gr.HTML(
        '<div class="sc-section-title-row" style="margin-top:8px;">'
        '<span class="sc-section-title">Live Transcript</span>'
        '<span class="sc-section-hint">Lexical fillers otomatis ditandai</span>'
        '</div>'
    )

    transcript_html = gr.HTML(value=render_transcript_html("", is_recording=False))
    raw_transcript_tb = gr.Textbox(value="", visible=False, interactive=False)

    with gr.Row():
        copy_btn = gr.Button("Copy Transcript", variant="secondary", size="sm", interactive=False, elem_classes=["sc-compact-btn"])
        export_md_btn = gr.DownloadButton("Export .md", value=None, variant="secondary", size="sm", interactive=False, elem_classes=["sc-compact-btn"])
        export_txt_btn = gr.DownloadButton("Export .txt", value=None, variant="secondary", size="sm", interactive=False, elem_classes=["sc-compact-btn"])

    copy_status_html = gr.HTML(value='<div class="sc-copy-status"></div>')

    return TranscriptSection(
        transcript_html=transcript_html,
        raw_transcript_tb=raw_transcript_tb,
        copy_btn=copy_btn,
        copy_status_html=copy_status_html,
        export_md_btn=export_md_btn,
        export_txt_btn=export_txt_btn,
    )
