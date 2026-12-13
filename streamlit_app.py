"""Streamlit Community Cloud edition of Local Real-Time English Speaking Coach.

Uses st.audio_input() + faster-whisper (base.en, CPU int8) while preserving
the core fluency analysis (src/analyzer.py) and feedback engine (src/feedback.py).
"""

from __future__ import annotations

import gc
import hashlib
import html
import io
import json
import random
import subprocess
import time
from pathlib import Path
from typing import Optional

import numpy as np
import streamlit as st
from faster_whisper import WhisperModel
from faster_whisper.audio import decode_audio

from src.analyzer import FluencyAnalyzer, SessionSummary, highlight_fillers_html
from src.events import PauseEvent, TranscriptEvent
from src.feedback import generate_feedback

SAMPLE_RATE = 16000
LONG_PAUSE_SECONDS = 1.5
PROMPTS_PATH = Path("data/prompts.json")
CUE_POINTS_PATH = Path("data/cue_points.json")
ICON_PATH = Path("assets/icon.png")

DURATION_OPTIONS: list[tuple[str, int]] = [
    ("1 Menit (60s)", 60),
    ("1,5 Menit (90s)", 90),
    ("2 Menit (120s)", 120),
    ("3 Menit (180s)", 180),
]

DEFAULT_FALLBACK_CUES: list[str] = [
    "Point — state your main answer clearly",
    "Reason — explain why you hold this view",
    "Example — back it up with a real experience",
    "Point — wrap up with a concise takeaway",
]


# ---------------------------------------------------------------------------
# Cached resources & data loaders
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner="Memuat model Whisper base.en (CPU int8)...")
def load_whisper_model() -> WhisperModel:
    """Load quantized base.en once per server process to stay well under 2.7 GB RAM."""
    return WhisperModel("base.en", device="cpu", compute_type="int8")


@st.cache_data(show_spinner=False)
def load_prompts() -> dict[str, list[str]]:
    if PROMPTS_PATH.exists():
        try:
            with open(PROMPTS_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, dict) and data:
                    return data
        except (OSError, json.JSONDecodeError):
            pass
    return {"General Practice": ["Tell me about yourself and your goals."]}


@st.cache_data(show_spinner=False)
def load_cue_points() -> dict:
    if CUE_POINTS_PATH.exists():
        try:
            with open(CUE_POINTS_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, dict):
                    return data
        except (OSError, json.JSONDecodeError):
            pass
    return {}


def get_cue_points(mode: str, prompt: str) -> list[str]:
    data = load_cue_points()
    prompt_key = (prompt or "").strip()
    prompts_map = data.get("prompts") or {}
    if prompt_key and prompt_key in prompts_map and isinstance(prompts_map[prompt_key], list):
        return [str(x) for x in prompts_map[prompt_key]]

    mode_defaults = data.get("mode_defaults") or {}
    if mode in mode_defaults and isinstance(mode_defaults[mode], list):
        return [str(x) for x in mode_defaults[mode]]

    fallback = data.get("fallback")
    if isinstance(fallback, list) and fallback:
        return [str(x) for x in fallback]
    return list(DEFAULT_FALLBACK_CUES)


# ---------------------------------------------------------------------------
# Audio decoding & ASR analysis pipeline (reuses src/analyzer & src/feedback)
# ---------------------------------------------------------------------------

def decode_audio_bytes(audio_bytes: bytes, sampling_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Decode browser recording bytes into 16 kHz mono float32 numpy array."""
    try:
        audio = decode_audio(io.BytesIO(audio_bytes), sampling_rate=sampling_rate)
        return np.asarray(audio, dtype=np.float32)
    except Exception:
        # Fallback to system ffmpeg (installed via packages.txt on Streamlit Cloud)
        proc = subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-i",
                "pipe:0",
                "-f",
                "f32le",
                "-acodec",
                "pcm_f32le",
                "-ac",
                "1",
                "-ar",
                str(sampling_rate),
                "pipe:1",
            ],
            input=audio_bytes,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
        )
        return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def analyze_recording(
    audio_bytes: bytes,
    mode: str,
    prompt: str,
    previous_session: Optional[dict] = None,
) -> tuple[SessionSummary, list[dict]]:
    """Run base.en CPU int8 transcription and feed results into FluencyAnalyzer + generate_feedback."""
    audio = decode_audio_bytes(audio_bytes, sampling_rate=SAMPLE_RATE)
    audio_duration_s = float(len(audio)) / float(SAMPLE_RATE) if len(audio) > 0 else 0.0

    model = load_whisper_model()
    analyzer = FluencyAnalyzer()
    analyzer.start_session(mode=mode, prompt=prompt)

    t0 = time.perf_counter()
    segments_iter, _ = model.transcribe(
        audio,
        language="en",
        beam_size=1,
        vad_filter=True,
        vad_parameters=dict(min_silence_duration_ms=400),
        condition_on_previous_text=False,
    )
    segments = list(segments_iter)
    inference_ms = (time.perf_counter() - t0) * 1000.0
    now = time.time()

    # Release audio array early to keep peak RAM low on Streamlit Community Cloud
    del audio
    gc.collect()

    texts: list[str] = []
    prev_end: Optional[float] = None
    for seg in segments:
        seg_text = seg.text.strip()
        if not seg_text:
            continue
        if prev_end is not None:
            gap_s = float(seg.start) - prev_end
            if gap_s >= LONG_PAUSE_SECONDS:
                analyzer.add_pause(PauseEvent(duration_s=gap_s, timestamp=now))
        prev_end = float(seg.end)
        texts.append(seg_text)

    combined_text = " ".join(texts).strip()
    if combined_text:
        analyzer.add_transcript(
            TranscriptEvent(
                text=combined_text,
                latency_ms=inference_ms,
                audio_duration_s=audio_duration_s,
                timestamp=now,
            )
        )

    # Align analyzer elapsed time with actual spoken recording duration (not CPU inference time)
    analyzer.start_time = now - audio_duration_s
    analyzer.end_time = now

    summary = analyzer.get_summary(finalize=True)
    feedback_items = generate_feedback(summary, previous_session)
    return summary, feedback_items


# ---------------------------------------------------------------------------
# Formatting & HTML helpers
# ---------------------------------------------------------------------------

def format_time(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    return f"{total // 60:02d}:{total % 60:02d}"


def get_mode_style_key(mode: str) -> str:
    lower = (mode or "").lower()
    if "ielts" in lower:
        return "ielts"
    if "lpdp" in lower:
        return "lpdp"
    if "job" in lower:
        return "job"
    return "default"


def get_cue_heading(mode: str) -> str:
    lower = (mode or "").lower()
    if "ielts" in lower:
        return "You should say:"
    if "job" in lower:
        return "Key points (STAR):"
    if "lpdp" in lower:
        return "Key points to cover:"
    return "Talking points (PREP):"


def build_export_text(summary: SessionSummary, feedback_items: list[dict], fmt: str = "md") -> str:
    fillers_line = (
        ", ".join(f"{k} ({v}x)" for k, v in sorted(summary.filler_counts.items(), key=lambda x: x[1], reverse=True))
        if summary.filler_counts
        else "None"
    )
    if fmt == "md":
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
            f"- **ASR Processing Time:** {summary.avg_latency_ms:.0f} ms",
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
            f"ASR Time      : {summary.avg_latency_ms:.0f} ms",
            "",
            "TRANSCRIPT",
            "-" * 44,
            summary.full_transcript,
            "",
            "DIAGNOSTIC FEEDBACK",
            "-" * 44,
            *[f"[{item['level'].upper()}] {item['category']}: {item['message']}" for item in feedback_items],
        ]
    return "\n".join(lines) + "\n"


def render_cue_card_html(
    mode: str,
    prompt: str,
    target_s: int,
    cue_points: list[str],
    show_cue_points: bool,
) -> str:
    style_key = get_mode_style_key(mode)
    safe_mode = html.escape(mode or "Practice Mode")
    safe_prompt = html.escape(
        prompt.strip() if prompt and prompt.strip() else "Pilih pertanyaan latihan atau tulis Custom Prompt di panel kiri."
    )

    points_html = ""
    if show_cue_points and cue_points:
        heading = html.escape(get_cue_heading(mode))
        items_html = "".join(
            f'<li class="sc-cue-item">{html.escape(pt)}</li>' for pt in cue_points if pt.strip()
        )
        if items_html:
            points_html = (
                f'<div class="sc-cue-points">'
                f'<div class="sc-cue-points-label">{heading}</div>'
                f'<ul class="sc-cue-list">{items_html}</ul>'
                f"</div>"
            )

    return f"""
    <div class="sc-cue-card sc-mode-{style_key}">
      <div class="sc-cue-meta">
        <span class="sc-mode-badge sc-mode-{style_key}">{safe_mode}</span>
        <span class="sc-cue-tag">TARGET &middot; {format_time(target_s)}</span>
      </div>
      <div class="sc-cue-text">{safe_prompt}</div>
      {points_html}
    </div>
    """


def render_metrics_hud_html(summary: SessionSummary, target_s: int) -> str:
    if summary.wpm_status == "Ideal":
        wpm_color, wpm_bg = "#2f7d4b", "rgba(47, 125, 75, 0.14)"
    elif summary.wpm_status in ("Too Slow", "Too Fast"):
        wpm_color, wpm_bg = "#b26a19", "rgba(198, 134, 58, 0.16)"
    else:
        wpm_color, wpm_bg = "#6f5748", "rgba(128, 128, 128, 0.14)"

    if summary.total_fillers >= 4:
        filler_color, filler_bg, filler_state = "#c62828", "rgba(198, 40, 40, 0.14)", "High"
    elif summary.total_fillers > 0:
        filler_color, filler_bg, filler_state = "#b26a19", "rgba(198, 134, 58, 0.16)", "Watch"
    else:
        filler_color, filler_bg, filler_state = "#2f7d4b", "rgba(47, 125, 75, 0.14)", "Clean"

    if summary.pause_count >= 3:
        pause_color, pause_bg, pause_state = "#c62828", "rgba(198, 40, 40, 0.14)", "Frequent"
    elif summary.pause_count > 0:
        pause_color, pause_bg, pause_state = "#b26a19", "rgba(198, 134, 58, 0.16)", "Mild"
    else:
        pause_color, pause_bg, pause_state = "#2f7d4b", "rgba(47, 125, 75, 0.14)", "Smooth"

    safe_target = max(1, int(target_s))
    progress_pct = min(100.0, (summary.elapsed_seconds / safe_target) * 100.0)

    marker_html = ""
    if summary.total_words > 0:
        marker_pct = max(2.0, min(98.0, (summary.wpm / 200.0) * 100.0))
        marker_color = "#2f7d4b" if summary.wpm_status == "Ideal" else "#c6863a"
        marker_html = f'<div class="sc-gauge-marker" style="left:{marker_pct:.1f}%; background:{marker_color};"></div>'

    if summary.filler_counts:
        top_items = sorted(summary.filler_counts.items(), key=lambda x: x[1], reverse=True)[:4]
        filler_detail = (
            '<div class="sc-filler-pills">'
            + "".join(f'<span class="sc-filler-tag">{html.escape(k)} &times;{v}</span>' for k, v in top_items)
            + "</div>"
        )
    else:
        filler_detail = '<div class="sc-sub">Tidak ada lexical filler terdeteksi</div>'

    pause_detail = (
        f"Terlama {max(summary.long_pauses):.1f}s &middot; Hesitation Counter"
        if summary.long_pauses
        else "Hesitation Counter (&ge;1.5s)"
    )

    return f"""
    <div class="sc-status-bar">
      <div class="sc-status-row">
        <div>
          <span class="sc-done-badge">ANALYZED</span>
          <span class="sc-timer-val">{format_time(summary.elapsed_seconds)}</span>
          <span class="sc-timer-sub">/ {format_time(safe_target)}</span>
        </div>
        <div class="sc-status-meta">
          <span>ASR CPU Time: <strong>{summary.avg_latency_ms:.0f} ms</strong></span>
          <span>Words: <strong>{summary.total_words}</strong></span>
        </div>
      </div>
      <div class="sc-progress-track">
        <div class="sc-progress-fill" style="width:{progress_pct:.1f}%;"></div>
      </div>
    </div>

    <div class="sc-metric-card">
      <div class="sc-metric-head">
        <span class="sc-metric-label">Speaking Pace</span>
        <span class="sc-chip" style="color:{wpm_color}; background:{wpm_bg};">{html.escape(summary.wpm_status)}</span>
      </div>
      <div class="sc-pace-row">
        <div class="sc-metric-val" style="color:{wpm_color};">{summary.wpm:.1f}<span class="sc-metric-unit">WPM</span></div>
        <div class="sc-sub">Zona ideal IELTS &amp; interview: <strong style="color:#2f7d4b;">120&ndash;150 WPM</strong></div>
      </div>
      <div class="sc-gauge-track">
        <div class="sc-gauge-ideal"></div>
        {marker_html}
      </div>
      <div class="sc-gauge-ticks">
        <span>0</span>
        <span>60</span>
        <span style="color:#2f7d4b; font-weight:700;">120&ndash;150 Ideal</span>
        <span>200+</span>
      </div>
    </div>

    <div class="sc-metrics-pair">
      <div class="sc-metric-card">
        <div class="sc-metric-head">
          <span class="sc-metric-label">Lexical Fillers</span>
          <span class="sc-chip" style="color:{filler_color}; background:{filler_bg};">{filler_state}</span>
        </div>
        <div class="sc-metric-val" style="color:{filler_color};">{summary.total_fillers}</div>
        {filler_detail}
      </div>
      <div class="sc-metric-card">
        <div class="sc-metric-head">
          <span class="sc-metric-label">Long Pauses</span>
          <span class="sc-chip" style="color:{pause_color}; background:{pause_bg};">{pause_state}</span>
        </div>
        <div class="sc-metric-val" style="color:{pause_color};">{summary.pause_count}</div>
        <div class="sc-sub">{pause_detail}</div>
      </div>
    </div>
    """


def render_feedback_cards_html(feedback_items: list[dict]) -> str:
    level_map = {
        "good": ("#2f7d4b", "rgba(47, 125, 75, 0.14)", "Ideal"),
        "warning": ("#b26a19", "rgba(198, 134, 58, 0.16)", "Perhatian"),
        "alert": ("#c62828", "rgba(198, 40, 40, 0.14)", "Fokus Perbaikan"),
    }
    cards = []
    for item in feedback_items:
        accent, bg, label = level_map.get(item.get("level", "warning"), ("#6f5748", "rgba(128,128,128,0.14)", "Info"))
        cards.append(
            f"""
            <div class="sc-fb-card" style="border-left-color:{accent};">
              <div class="sc-fb-head">
                <span class="sc-fb-cat" style="color:{accent};">{html.escape(item.get('category', 'Feedback'))}</span>
                <span class="sc-fb-badge" style="color:{accent}; background:{bg};">{label}</span>
              </div>
              <div class="sc-fb-msg">{html.escape(item.get('message', ''))}</div>
            </div>
            """
        )
    return f'<div class="sc-fb-grid">{"".join(cards)}</div>'


def render_trend_svg(sessions: list[dict], max_points: int = 12) -> str:
    recent = sessions[-max_points:]
    width, height = 760, 176
    pad_l, pad_r, pad_t, pad_b = 42, 22, 18, 28
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    wpm_vals = [float(s.get("wpm", 0) or 0) for s in recent]
    filler_vals = [int(s.get("total_fillers", 0) or 0) for s in recent]
    max_wpm = max(200.0, max(wpm_vals, default=160.0) + 15.0)
    max_fillers = max(6, max(filler_vals, default=4))

    def y_wpm(val: float) -> float:
        return pad_t + plot_h * (1.0 - max(0.0, min(max_wpm, val)) / max_wpm)

    n = len(recent)
    xs = [pad_l + plot_w / 2.0] if n == 1 else [pad_l + i * (plot_w / (n - 1)) for i in range(n)]
    ideal_top = y_wpm(150.0)
    ideal_h = max(2.0, y_wpm(120.0) - ideal_top)

    grid = []
    for tick in (50, 100, 150, 200):
        if tick <= max_wpm:
            gy = y_wpm(tick)
            grid.append(
                f'<line x1="{pad_l}" y1="{gy:.1f}" x2="{width - pad_r}" y2="{gy:.1f}" '
                f'stroke="rgba(128,128,128,0.28)" stroke-dasharray="3 4" stroke-width="1" />'
                f'<text x="{pad_l - 8}" y="{gy + 3.5:.1f}" text-anchor="end" font-size="10" fill="#8c7a6b">{tick}</text>'
            )

    bar_w = min(22.0, max(8.0, (plot_w / max(n, 2)) * 0.34))
    bars, nodes, x_labels = [], [], []
    for idx, (x, wv, fv, s) in enumerate(zip(xs, wpm_vals, filler_vals, recent)):
        ts = html.escape(str(s.get("timestamp", "")))
        if fv > 0:
            bh = (fv / max_fillers) * (plot_h * 0.40)
            bars.append(
                f'<rect x="{x - bar_w / 2:.1f}" y="{pad_t + plot_h - bh:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" '
                f'rx="3" fill="#c6863a" opacity="0.40"><title>{ts} — Fillers: {fv}</title></rect>'
            )
        cy = y_wpm(wv)
        fill = "#2f7d4b" if 120 <= wv <= 150 else "#d8291b"
        nodes.append(
            f'<circle cx="{x:.1f}" cy="{cy:.1f}" r="4.5" fill="{fill}" stroke="#ffffff" stroke-width="1.8">'
            f'<title>{ts} · {wv:.1f} WPM · {fv} fillers</title></circle>'
        )
        x_labels.append(
            f'<text x="{x:.1f}" y="{height - 8}" text-anchor="middle" font-size="10" fill="#8c7a6b">S{len(sessions) - n + idx + 1}</text>'
        )

    pts = " ".join(f"{x:.1f},{y_wpm(v):.1f}" for x, v in zip(xs, wpm_vals))
    polyline = (
        f'<polyline fill="none" stroke="#2c6e8d" stroke-width="2.5" stroke-linejoin="round" '
        f'stroke-linecap="round" points="{pts}" />'
        if n > 1
        else ""
    )

    return f"""
    <div class="sc-chart-card">
      <div class="sc-chart-head">
        <strong>Progress Trend (12 Sesi Terakhir)</strong>
        <span class="sc-sub">Biru: WPM &middot; Hijau: Zona 120&ndash;150 &middot; Amber: Fillers</span>
      </div>
      <svg viewBox="0 0 {width} {height}" width="100%" style="display:block; max-height:190px; overflow:visible;">
        <rect x="{pad_l}" y="{ideal_top:.1f}" width="{plot_w}" height="{ideal_h:.1f}" fill="rgba(47,125,75,0.14)" rx="4" />
        <text x="{width - pad_r - 4}" y="{ideal_top + 11:.1f}" text-anchor="end" font-size="9.5" font-weight="600" fill="#2f7d4b">Ideal 120–150 WPM</text>
        {"".join(grid)}
        {"".join(bars)}
        {polyline}
        {"".join(nodes)}
        {"".join(x_labels)}
      </svg>
    </div>
    """


# ---------------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------------

CUSTOM_CSS = """
<style>
  .block-container {
    max-width: 1180px;
    padding-top: 1.4rem;
    padding-bottom: 2.5rem;
  }

  .sc-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 12px;
    padding: 16px 20px;
    border-radius: 16px;
    border: 1px solid rgba(128, 128, 128, 0.22);
    background: var(--secondary-background-color);
    margin-bottom: 14px;
  }

  .sc-brand-title {
    font-size: 1.25rem;
    font-weight: 700;
    line-height: 1.2;
  }

  .sc-brand-sub {
    font-size: 0.85rem;
    opacity: 0.74;
    margin-top: 3px;
  }

  .sc-header-pills {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
  }

  .sc-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 5px 12px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    border: 1px solid rgba(128, 128, 128, 0.25);
  }

  .sc-pill-green {
    background: rgba(47, 125, 75, 0.14);
    color: #2f7d4b;
    border-color: rgba(47, 125, 75, 0.30);
  }

  .sc-cue-card {
    padding: 18px 22px;
    border-radius: 16px;
    border: 1px solid rgba(128, 128, 128, 0.24);
    border-left-width: 4px;
    background: var(--secondary-background-color);
    margin-bottom: 14px;
  }

  .sc-cue-card.sc-mode-ielts { border-left-color: #2c6e8d; --sc-accent: #2c6e8d; }
  .sc-cue-card.sc-mode-lpdp  { border-left-color: #c6863a; --sc-accent: #c6863a; }
  .sc-cue-card.sc-mode-job   { border-left-color: #2f7d4b; --sc-accent: #2f7d4b; }
  .sc-cue-card.sc-mode-default { border-left-color: #72508a; --sc-accent: #72508a; }

  .sc-cue-meta {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 8px;
    margin-bottom: 10px;
  }

  .sc-mode-badge {
    display: inline-flex;
    padding: 3px 10px;
    border-radius: 10px;
    font-size: 0.76rem;
    font-weight: 700;
    border: 1px solid transparent;
  }

  .sc-mode-badge.sc-mode-ielts   { background: rgba(44, 110, 141, 0.15); color: #2c6e8d; border-color: rgba(44, 110, 141, 0.32); }
  .sc-mode-badge.sc-mode-lpdp    { background: rgba(198, 134, 58, 0.16); color: #b26a19; border-color: rgba(198, 134, 58, 0.34); }
  .sc-mode-badge.sc-mode-job     { background: rgba(47, 125, 75, 0.15);  color: #2f7d4b; border-color: rgba(47, 125, 75, 0.32); }
  .sc-mode-badge.sc-mode-default { background: rgba(114, 80, 138, 0.15); color: #72508a; border-color: rgba(114, 80, 138, 0.32); }

  .sc-cue-tag {
    font-size: 0.75rem;
    font-weight: 700;
    letter-spacing: 0.05em;
    opacity: 0.75;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  }

  .sc-cue-text {
    font-size: 1.22rem;
    font-weight: 600;
    line-height: 1.48;
  }

  .sc-cue-points {
    margin-top: 12px;
    padding: 10px 14px;
    border-radius: 12px;
    border: 1px solid rgba(128, 128, 128, 0.20);
    background: var(--background-color);
  }

  .sc-cue-points-label {
    font-size: 0.72rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    opacity: 0.70;
    margin-bottom: 7px;
  }

  .sc-cue-list {
    list-style: none;
    margin: 0;
    padding: 0;
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 6px 16px;
  }

  @media (max-width: 720px) {
    .sc-cue-list { grid-template-columns: 1fr; }
  }

  .sc-cue-item {
    position: relative;
    padding-left: 14px;
    font-size: 0.87rem;
    line-height: 1.42;
  }

  .sc-cue-item::before {
    content: "";
    position: absolute;
    left: 0;
    top: 0.52em;
    width: 6px;
    height: 6px;
    border-radius: 999px;
    background: var(--sc-accent, #2c6e8d);
  }

  .sc-status-bar {
    padding: 12px 16px;
    border-radius: 14px;
    border: 1px solid rgba(128, 128, 128, 0.22);
    background: var(--secondary-background-color);
    margin-bottom: 12px;
  }

  .sc-status-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 10px;
  }

  .sc-done-badge {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.05em;
    background: rgba(47, 125, 75, 0.16);
    color: #2f7d4b;
    margin-right: 10px;
  }

  .sc-timer-val {
    font-size: 1.05rem;
    font-weight: 700;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  }

  .sc-timer-sub {
    opacity: 0.65;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  }

  .sc-status-meta {
    display: flex;
    gap: 14px;
    font-size: 0.85rem;
    opacity: 0.85;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  }

  .sc-progress-track {
    margin-top: 10px;
    height: 6px;
    border-radius: 999px;
    background: rgba(128, 128, 128, 0.18);
    overflow: hidden;
  }

  .sc-progress-fill {
    height: 100%;
    border-radius: 999px;
    background: #2f7d4b;
  }

  .sc-metric-card {
    padding: 16px 20px;
    border-radius: 16px;
    border: 1px solid rgba(128, 128, 128, 0.22);
    background: var(--secondary-background-color);
    margin-bottom: 12px;
  }

  .sc-metrics-pair {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 12px;
  }

  @media (max-width: 640px) {
    .sc-metrics-pair { grid-template-columns: 1fr; }
  }

  .sc-metric-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 6px;
  }

  .sc-metric-label {
    font-size: 0.78rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    opacity: 0.72;
  }

  .sc-chip {
    font-size: 0.74rem;
    font-weight: 700;
    padding: 3px 10px;
    border-radius: 10px;
  }

  .sc-pace-row {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    flex-wrap: wrap;
    gap: 10px;
    margin-bottom: 10px;
  }

  .sc-metric-val {
    font-size: 2.05rem;
    font-weight: 700;
    line-height: 1.1;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  }

  .sc-metric-unit {
    font-size: 0.44em;
    font-weight: 600;
    opacity: 0.7;
    margin-left: 5px;
  }

  .sc-sub {
    font-size: 0.83rem;
    opacity: 0.78;
  }

  .sc-gauge-track {
    position: relative;
    height: 10px;
    border-radius: 999px;
    background: rgba(128, 128, 128, 0.16);
    border: 1px solid rgba(128, 128, 128, 0.24);
  }

  .sc-gauge-ideal {
    position: absolute;
    left: 60%;
    width: 15%;
    top: -1px;
    bottom: -1px;
    border-radius: 999px;
    background: rgba(47, 125, 75, 0.22);
    border: 1px solid #2f7d4b;
  }

  .sc-gauge-marker {
    position: absolute;
    top: 50%;
    width: 14px;
    height: 14px;
    border-radius: 999px;
    transform: translate(-50%, -50%);
    border: 2px solid #ffffff;
  }

  .sc-gauge-ticks {
    display: flex;
    justify-content: space-between;
    font-size: 0.72rem;
    opacity: 0.72;
    margin-top: 6px;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  }

  .sc-filler-pills {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin-top: 6px;
  }

  .sc-filler-tag {
    font-size: 0.76rem;
    font-weight: 600;
    padding: 3px 8px;
    border-radius: 8px;
    background: rgba(198, 134, 58, 0.16);
    color: #b26a19;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  }

  .sc-transcript-box {
    padding: 18px 20px;
    border-radius: 16px;
    border: 1px solid rgba(128, 128, 128, 0.22);
    background: var(--secondary-background-color);
    font-size: 1.02rem;
    line-height: 1.75;
    min-height: 110px;
  }

  .sc-fb-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 12px;
  }

  @media (max-width: 760px) {
    .sc-fb-grid { grid-template-columns: 1fr; }
  }

  .sc-fb-card {
    padding: 15px 18px;
    border-radius: 16px;
    border: 1px solid rgba(128, 128, 128, 0.22);
    border-left-width: 4px;
    background: var(--secondary-background-color);
  }

  .sc-fb-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
    margin-bottom: 6px;
  }

  .sc-fb-cat {
    font-size: 0.88rem;
    font-weight: 700;
  }

  .sc-fb-badge {
    font-size: 0.72rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    padding: 2px 8px;
    border-radius: 10px;
  }

  .sc-fb-msg {
    font-size: 0.90rem;
    line-height: 1.55;
  }

  .sc-chart-card {
    padding: 16px 20px;
    border-radius: 16px;
    border: 1px solid rgba(128, 128, 128, 0.22);
    background: var(--secondary-background-color);
    margin-bottom: 14px;
  }

  .sc-chart-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 8px;
    margin-bottom: 10px;
  }
</style>
"""


# ---------------------------------------------------------------------------
# Main Streamlit UI
# ---------------------------------------------------------------------------

def _init_session_state(prompts_map: dict[str, list[str]]) -> None:
    if "sessions" not in st.session_state:
        st.session_state["sessions"] = []
    if "last_audio_hash" not in st.session_state:
        st.session_state["last_audio_hash"] = None
    if "latest_summary" not in st.session_state:
        st.session_state["latest_summary"] = None
    if "latest_feedback" not in st.session_state:
        st.session_state["latest_feedback"] = []
    if "latest_target_s" not in st.session_state:
        st.session_state["latest_target_s"] = 120

    first_mode = next(iter(prompts_map))
    if "selected_mode" not in st.session_state:
        st.session_state["selected_mode"] = first_mode
    if "selected_prompt" not in st.session_state:
        first_list = prompts_map.get(first_mode, [])
        st.session_state["selected_prompt"] = first_list[0] if first_list else ""
    if "custom_prompt" not in st.session_state:
        st.session_state["custom_prompt"] = ""


def main() -> None:
    st.set_page_config(
        page_title="English Speaking Coach",
        page_icon=str(ICON_PATH) if ICON_PATH.exists() else "🎙️",
        layout="wide",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    prompts_map = load_prompts()
    _init_session_state(prompts_map)

    st.markdown(
        """
        <div class="sc-header">
          <div>
            <div class="sc-brand-title">🎙️ English Speaking Coach</div>
            <div class="sc-brand-sub">IELTS Part 2, LPDP Scholarship, &amp; English Job Interview Practice</div>
          </div>
          <div class="sc-header-pills">
            <span class="sc-pill sc-pill-green">Whisper base.en &middot; CPU int8</span>
            <span class="sc-pill">Ideal Pace: 120&ndash;150 WPM</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_studio, tab_history = st.tabs(["Practice Studio", "Session History"])

    # ------------------------------------------------------------------
    # TAB 1: PRACTICE STUDIO
    # ------------------------------------------------------------------
    with tab_studio:
        col_setup, col_stage = st.columns([4, 8], gap="large")

        with col_setup:
            st.subheader("Session Setup")
            modes = list(prompts_map.keys())
            mode = st.selectbox("Mode Latihan", modes, key="selected_mode")

            mode_prompts = prompts_map.get(mode, [])
            if st.session_state.get("selected_prompt") not in mode_prompts:
                st.session_state["selected_prompt"] = mode_prompts[0] if mode_prompts else ""

            selected_prompt = st.selectbox(
                "Pertanyaan Latihan (Prompt)",
                mode_prompts,
                key="selected_prompt",
            )

            if st.button("Shuffle Prompt", use_container_width=True):
                candidates = [p for p in mode_prompts if p != selected_prompt] or mode_prompts
                if candidates:
                    st.session_state["selected_prompt"] = random.choice(candidates)
                    st.session_state["custom_prompt"] = ""
                    st.rerun()

            custom_prompt = st.text_area(
                "Custom Prompt (Opsional)",
                placeholder="Ketik pertanyaan kustom di sini...",
                height=80,
                key="custom_prompt",
            )

            duration_labels = [lbl for lbl, _ in DURATION_OPTIONS]
            duration_label = st.selectbox("Durasi Target", duration_labels, index=2)
            target_s = dict(DURATION_OPTIONS)[duration_label]

            show_cue_points = st.checkbox(
                "Cue Card Bullet Points",
                value=True,
                help="Tampilkan 4 poin panduan bicara (IELTS / LPDP / STAR / PREP) di Cue Card.",
            )

        active_prompt = custom_prompt.strip() if custom_prompt.strip() else selected_prompt
        cue_points = get_cue_points(mode, active_prompt)

        with col_stage:
            st.markdown(
                render_cue_card_html(
                    mode=mode,
                    prompt=active_prompt,
                    target_s=target_s,
                    cue_points=cue_points,
                    show_cue_points=show_cue_points,
                ),
                unsafe_allow_html=True,
            )

            st.markdown("#### Rekam Jawaban")
            audio_file = st.audio_input(
                "Klik ikon mikrofon untuk mulai berbicara, lalu klik Stop untuk transkripsi & analisis otomatis."
            )

            if audio_file is not None:
                audio_bytes = audio_file.getvalue()
                if audio_bytes:
                    audio_hash = hashlib.sha256(audio_bytes).hexdigest()
                    if audio_hash != st.session_state["last_audio_hash"]:
                        prev_session = (
                            st.session_state["sessions"][-1]
                            if st.session_state["sessions"]
                            else None
                        )
                        with st.spinner("Mentranskripsi dengan Whisper base.en (CPU int8) & menganalisis kelancaran..."):
                            try:
                                summary, feedback_items = analyze_recording(
                                    audio_bytes=audio_bytes,
                                    mode=mode,
                                    prompt=active_prompt,
                                    previous_session=prev_session,
                                )
                            except Exception as exc:
                                st.error(f"Gagal memproses audio rekaman: {exc}")
                            else:
                                st.session_state["last_audio_hash"] = audio_hash
                                st.session_state["latest_summary"] = summary
                                st.session_state["latest_feedback"] = feedback_items
                                st.session_state["latest_target_s"] = target_s
                                if summary.total_words > 0:
                                    st.session_state["sessions"].append(summary.to_dict())

            latest_summary: Optional[SessionSummary] = st.session_state.get("latest_summary")
            latest_feedback: list[dict] = st.session_state.get("latest_feedback", [])
            latest_target_s: int = st.session_state.get("latest_target_s", target_s)

            if latest_summary is not None:
                st.markdown(
                    render_metrics_hud_html(latest_summary, latest_target_s),
                    unsafe_allow_html=True,
                )
            else:
                st.info(
                    "Siap berlatih. Baca Cue Card di atas, lalu klik tombol mikrofon pada perekam audio untuk memulai."
                )

        # Full-width Transcript & Post-Session Diagnostic Feedback
        st.divider()
        latest_summary = st.session_state.get("latest_summary")
        latest_feedback = st.session_state.get("latest_feedback", [])

        st.markdown("### Transcript *(lexical fillers di-highlight kuning)*")
        if latest_summary and latest_summary.full_transcript.strip():
            highlighted_html = highlight_fillers_html(html.escape(latest_summary.full_transcript))
            st.markdown(f'<div class="sc-transcript-box">{highlighted_html}</div>', unsafe_allow_html=True)

            dl_col1, dl_col2, _ = st.columns([1, 1, 4])
            ts_slug = time.strftime("%Y%m%d_%H%M%S")
            with dl_col1:
                st.download_button(
                    "Export .md",
                    data=build_export_text(latest_summary, latest_feedback, fmt="md"),
                    file_name=f"speaking_session_{ts_slug}.md",
                    mime="text/markdown",
                    use_container_width=True,
                )
            with dl_col2:
                st.download_button(
                    "Export .txt",
                    data=build_export_text(latest_summary, latest_feedback, fmt="txt"),
                    file_name=f"speaking_session_{ts_slug}.txt",
                    mime="text/plain",
                    use_container_width=True,
                )
        else:
            st.markdown(
                '<div class="sc-transcript-box" style="opacity:0.72;">Belum ada transkrip sesi. Rekam jawaban Bahasa Inggris di atas untuk melihat transkrip dengan highlight lexical fillers.</div>',
                unsafe_allow_html=True,
            )

        st.markdown("### Post-Session Actionable Feedback")
        if latest_feedback:
            st.markdown(render_feedback_cards_html(latest_feedback), unsafe_allow_html=True)
        else:
            st.caption("Selesaikan satu rekaman untuk melihat diagnosis Pacing (WPM), Lexical Fillers, Long Pauses, dan perbandingan progres antar-sesi.")

    # ------------------------------------------------------------------
    # TAB 2: SESSION HISTORY
    # ------------------------------------------------------------------
    with tab_history:
        sessions: list[dict] = st.session_state.get("sessions", [])
        if not sessions:
            st.info(
                "Belum ada riwayat sesi di browser ini. Selesaikan satu rekaman di tab **Practice Studio** untuk melihat grafik tren WPM, daftar sesi, dan transkrip lengkap."
            )
        else:
            total = len(sessions)
            wpms = [float(s.get("wpm", 0) or 0) for s in sessions]
            fillers = [int(s.get("total_fillers", 0) or 0) for s in sessions]
            avg_wpm = sum(wpms) / total
            avg_fillers = sum(fillers) / total
            ideal_pct = (sum(1 for w in wpms if 120 <= w <= 150) / total) * 100.0

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Total Sessions", total)
            k2.metric("Average Pace", f"{avg_wpm:.1f} WPM")
            k3.metric("Avg Fillers / Sesi", f"{avg_fillers:.1f}")
            k4.metric("Ideal Pace Rate", f"{ideal_pct:.0f}%")

            st.markdown(render_trend_svg(sessions), unsafe_allow_html=True)

            recent = list(reversed(sessions[-20:]))
            table_rows = [
                {
                    "Timestamp": s.get("timestamp", "-"),
                    "Mode": s.get("mode", "-"),
                    "Durasi (s)": s.get("elapsed_seconds", 0),
                    "WPM": s.get("wpm", 0),
                    "Fillers": s.get("total_fillers", 0),
                    "Long Pauses": s.get("pause_count", 0),
                    "ASR Time (ms)": s.get("avg_latency_ms", 0),
                }
                for s in recent
            ]
            st.dataframe(table_rows, use_container_width=True, hide_index=True)

            st.markdown("#### Session Inspector")
            labels = [
                f"#{len(recent) - i} · {s.get('timestamp', '-')} · {s.get('mode', '-')} ({s.get('wpm', 0)} WPM)"
                for i, s in enumerate(recent)
            ]
            selected_label = st.selectbox("Pilih sesi untuk membaca ulang transkrip", labels)
            sel = recent[labels.index(selected_label)]

            sel_mode = str(sel.get("mode", "Practice"))
            sel_style = get_mode_style_key(sel_mode)
            sel_transcript = str(sel.get("full_transcript", "") or "")
            sel_highlighted = (
                highlight_fillers_html(html.escape(sel_transcript))
                if sel_transcript.strip()
                else "<em>Transkrip kosong.</em>"
            )
            st.markdown(
                f"""
                <div class="sc-cue-card sc-mode-{sel_style}">
                  <div class="sc-cue-meta">
                    <span class="sc-mode-badge sc-mode-{sel_style}">{html.escape(sel_mode)}</span>
                    <span class="sc-cue-tag">{html.escape(str(sel.get('timestamp', '-')))}</span>
                  </div>
                  <div class="sc-cue-text" style="font-size:1.02rem; margin-bottom:10px;">{html.escape(str(sel.get('prompt', '-')))}</div>
                  <div class="sc-transcript-box">{sel_highlighted}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if st.button("Clear Session History"):
                st.session_state["sessions"] = []
                st.session_state["latest_summary"] = None
                st.session_state["latest_feedback"] = []
                st.session_state["last_audio_hash"] = None
                st.rerun()

            st.caption("Riwayat sesi disimpan di memori browser (`st.session_state`) agar privasi setiap pengguna terjaga di Streamlit Community Cloud.")


if __name__ == "__main__":
    main()
