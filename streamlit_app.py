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
import uuid
from pathlib import Path
from typing import Optional

import numpy as np
import streamlit as st
import streamlit.components.v1 as components
from faster_whisper import WhisperModel
from faster_whisper.audio import decode_audio

from src.analyzer import LEXICAL_FILLERS, FluencyAnalyzer, SessionSummary, highlight_fillers_html
from src.events import PauseEvent, TranscriptEvent
from src.feedback import generate_feedback

SAMPLE_RATE = 16000
LONG_PAUSE_SECONDS = 1.5
MAX_UPLOAD_BYTES = 15 * 1024 * 1024  # 15 MB guard for 2.7 GB Cloud RAM limit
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
# HTML utility (prevents Markdown 4-space indented code-block leaks)
# ---------------------------------------------------------------------------

def _compact_html(raw: str) -> str:
    """Collapse leading indentation and newlines so st.markdown never parses HTML/SVG as code blocks."""
    return " ".join(line.strip() for line in raw.splitlines() if line.strip())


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
# Formatting & HTML renderers (all compacted to prevent code-block leakage)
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


def render_header_html() -> str:
    return _compact_html(
        """
        <div class="sc-header-brand-wrap">
          <div class="sc-brand-mark" aria-hidden="true">
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
              <rect x="9" y="2" width="6" height="12" rx="3"></rect>
              <path d="M5 10a7 7 0 0 0 14 0"></path>
              <line x1="12" y1="17" x2="12" y2="22"></line>
              <line x1="8" y1="22" x2="16" y2="22"></line>
            </svg>
          </div>
          <div>
            <div class="sc-brand-title">English Speaking Coach</div>
            <div class="sc-brand-sub">IELTS Part 2, LPDP Scholarship, &amp; English Job Interview Practice</div>
          </div>
          <div class="sc-header-pills">
            <span class="sc-pill sc-pill-green"><span class="sc-dot"></span>Whisper base.en &middot; CPU int8</span>
            <span class="sc-pill sc-mono">Ideal: 120&ndash;150 WPM</span>
          </div>
        </div>
        """
    )


def render_cue_card_html(
    mode: str,
    prompt: str,
    target_s: int,
    cue_points: list[str],
    show_cue_points: bool,
    focus_mode: bool = False,
    is_custom: bool = False,
) -> str:
    style_key = get_mode_style_key(mode)
    safe_mode = html.escape(mode or "Practice Mode")
    safe_prompt = html.escape(
        prompt.strip() if prompt and prompt.strip() else "Pilih pertanyaan latihan atau tulis Custom Prompt di panel kiri."
    )
    focus_cls = " is-focus" if focus_mode else ""
    focus_chip = '<span class="sc-focus-chip">EXAM FOCUS</span>' if focus_mode else ""
    custom_chip = '<span class="sc-custom-chip">CUSTOM PROMPT</span>' if is_custom else ""

    points_html = ""
    if show_cue_points and cue_points and not is_custom:
        heading = html.escape(get_cue_heading(mode))
        items_html = "".join(
            f'<li class="sc-cue-item">'
            f'<span class="sc-cue-bullet" aria-hidden="true"></span>'
            f'<span class="sc-cue-item-text">{html.escape(pt)}</span>'
            f"</li>"
            for pt in cue_points
            if pt.strip()
        )
        if items_html:
            points_html = (
                f'<div class="sc-cue-points">'
                f'<div class="sc-cue-points-label">{heading}</div>'
                f'<ul class="sc-cue-list">{items_html}</ul>'
                f"</div>"
            )

    return _compact_html(
        f"""
        <div class="sc-cue-card sc-mode-{style_key}{focus_cls}">
          <div class="sc-cue-meta">
            <div class="sc-cue-badges">
              <span class="sc-mode-badge sc-mode-{style_key}">{safe_mode}</span>
              {custom_chip}
              {focus_chip}
            </div>
            <span class="sc-cue-tag sc-mono">TARGET &middot; {format_time(target_s)}</span>
          </div>
          <div class="sc-cue-text">{safe_prompt}</div>
          {points_html}
        </div>
        """
    )


def render_fillers_guide_html() -> str:
    pills = "".join(
        f'<span class="sc-filler-tag sc-mono">{html.escape(word)}</span>'
        for word in LEXICAL_FILLERS
    )
    return _compact_html(
        f"""
        <div class="sc-guide-box">
          <div class="sc-guide-desc">
            <strong>Lexical fillers</strong> adalah kata atau frasa pengisi kebiasaan (<em>verbal crutches</em>) yang sering terucap saat berpikir tanpa menambah makna inti kalimat.
          </div>
          <div class="sc-guide-sub">7 kata/frasa yang otomatis dideteksi &amp; di-highlight:</div>
          <div class="sc-filler-pills" style="margin:6px 0 10px 0;">{pills}</div>
          <div class="sc-guide-note">
            Catatan: suara jeda akustik seperti <em>"um"</em> atau <em>"uh"</em> biasanya dinormalisasi keluar oleh Whisper, sehingga keraguan diukur melalui <strong>Long Pauses (&ge; 1,5 detik)</strong>.
          </div>
        </div>
        """
    )


def render_quick_flow_html() -> str:
    return _compact_html(
        """
        <div class="sc-quick-flow">
          <div class="sc-qf-step">
            <span class="sc-qf-num sc-mono">1</span>
            <div>
              <div class="sc-qf-title">Baca Cue Card</div>
              <div class="sc-qf-desc">Pilih mode latihan dan gunakan Prep Timer (30s / 60s) untuk menyusun ide.</div>
            </div>
          </div>
          <div class="sc-qf-step">
            <span class="sc-qf-num sc-mono">2</span>
            <div>
              <div class="sc-qf-title">Rekam atau Upload</div>
              <div class="sc-qf-desc">Rekam langsung dari browser atau unggah file audio (.wav / .mp3 / .m4a).</div>
            </div>
          </div>
          <div class="sc-qf-step">
            <span class="sc-qf-num sc-mono">3</span>
            <div>
              <div class="sc-qf-title">Evaluasi Instan</div>
              <div class="sc-qf-desc">Lihat tempo WPM (120&ndash;150), highlight 7 lexical fillers, long pauses, &amp; feedback.</div>
            </div>
          </div>
        </div>
        """
    )


def render_prep_timer_component_html(theme_mode: str) -> str:
    """Self-contained client-side 30s / 60s IELTS Prep Countdown (zero server reruns)."""
    if theme_mode == "dark":
        c = {
            "bg": "#272019",
            "surface": "#1e1813",
            "ink": "#f4eadb",
            "muted": "#b7a390",
            "line": "#3b2f25",
            "brand": "#ff5c48",
            "brand_soft": "#3a1b16",
            "amber": "#e0a85c",
            "amber_soft": "#3a2a16",
            "amber_ink": "#f0c98a",
            "green": "#7cc08d",
            "green_soft": "rgba(124, 192, 141, 0.18)",
        }
    else:
        c = {
            "bg": "#fffdf9",
            "surface": "#fbf7ed",
            "ink": "#2e1b10",
            "muted": "#6f5748",
            "line": "#ddd1be",
            "brand": "#d8291b",
            "brand_soft": "#f6d9d3",
            "amber": "#c6863a",
            "amber_soft": "#f4e1be",
            "amber_ink": "#6b4413",
            "green": "#3f7a4f",
            "green_soft": "rgba(63, 122, 79, 0.14)",
        }

    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    background: transparent;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    color: {c["ink"]};
    overflow: hidden;
  }}
  .card {{
    position: relative;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    padding: 10px 14px 13px 14px;
    border-radius: 14px;
    border: 1px solid {c["line"]};
    background: {c["bg"]};
    overflow: hidden;
    transition: border-color 0.2s ease;
  }}
  .card.is-warn {{ border-color: {c["amber"]}; }}
  .card.is-done {{ border-color: {c["green"]}; }}
  .left {{
    display: flex;
    align-items: center;
    gap: 10px;
    min-width: 0;
  }}
  .badge {{
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    padding: 3px 8px;
    border-radius: 999px;
    background: {c["surface"]};
    border: 1px solid {c["line"]};
    color: {c["muted"]};
    white-space: nowrap;
  }}
  .time {{
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-variant-numeric: tabular-nums;
    font-size: 19px;
    font-weight: 700;
    color: {c["ink"]};
    min-width: 58px;
  }}
  .card.is-warn .time {{ color: {c["amber_ink"]}; }}
  .card.is-done .time {{ color: {c["green"]}; }}
  .status {{
    font-size: 12px;
    color: {c["muted"]};
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }}
  .card.is-done .status {{
    color: {c["green"]};
    font-weight: 600;
  }}
  .controls {{
    display: flex;
    align-items: center;
    gap: 6px;
    flex-shrink: 0;
  }}
  button {{
    appearance: none;
    border: 1px solid {c["line"]};
    background: {c["surface"]};
    color: {c["ink"]};
    border-radius: 999px;
    padding: 4px 10px;
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
    transition: background 0.15s ease, border-color 0.15s ease, color 0.15s ease;
  }}
  button:hover {{
    background: {c["amber_soft"]};
    border-color: {c["amber"]};
    color: {c["amber_ink"]};
  }}
  button.preset.active {{
    background: {c["amber_soft"]};
    border-color: {c["amber"]};
    color: {c["amber_ink"]};
  }}
  button.primary {{
    background: {c["brand"]};
    border-color: {c["brand"]};
    color: #ffffff;
    padding: 4px 13px;
  }}
  button.primary:hover {{
    opacity: 0.92;
    background: {c["brand"]};
    border-color: {c["brand"]};
    color: #ffffff;
  }}
  .bar-track {{
    position: absolute;
    left: 0;
    right: 0;
    bottom: 0;
    height: 3px;
    background: {c["surface"]};
  }}
  .bar-fill {{
    height: 100%;
    width: 100%;
    background: {c["brand"]};
    transition: width 0.25s linear, background-color 0.2s ease;
  }}
  .card.is-warn .bar-fill {{ background: {c["amber"]}; }}
  .card.is-done .bar-fill {{ background: {c["green"]}; }}
</style>
</head>
<body>
  <div class="card" id="card">
    <div class="left">
      <span class="badge">Prep Timer</span>
      <span class="time" id="display">01:00</span>
      <span class="status" id="status">Susun ide sebelum merekam</span>
    </div>
    <div class="controls">
      <button type="button" class="preset" data-sec="30">30s</button>
      <button type="button" class="preset active" data-sec="60">60s</button>
      <button type="button" class="primary" id="toggleBtn">Start</button>
      <button type="button" id="resetBtn">Reset</button>
    </div>
    <div class="bar-track"><div class="bar-fill" id="bar"></div></div>
  </div>
<script>
(() => {{
  let totalSec = 60;
  let remaining = 60;
  let timerId = null;

  const card = document.getElementById("card");
  const display = document.getElementById("display");
  const statusEl = document.getElementById("status");
  const toggleBtn = document.getElementById("toggleBtn");
  const resetBtn = document.getElementById("resetBtn");
  const bar = document.getElementById("bar");
  const presets = Array.from(document.querySelectorAll("button.preset"));

  function fmt(sec) {{
    const s = Math.max(0, sec);
    const m = String(Math.floor(s / 60)).padStart(2, "0");
    const r = String(s % 60).padStart(2, "0");
    return m + ":" + r;
  }}

  function playChime() {{
    try {{
      const Ctx = window.AudioContext || window.webkitAudioContext;
      if (!Ctx) return;
      const ctx = new Ctx();
      const now = ctx.currentTime;
      [523.25, 659.25].forEach((freq, idx) => {{
        const osc = ctx.createOscillator();
        const gain = ctx.createGain();
        osc.type = "sine";
        osc.frequency.setValueAtTime(freq, now + idx * 0.14);
        gain.gain.setValueAtTime(0.0001, now + idx * 0.14);
        gain.gain.exponentialRampToValueAtTime(0.08, now + idx * 0.14 + 0.02);
        gain.gain.exponentialRampToValueAtTime(0.0001, now + idx * 0.14 + 0.28);
        osc.connect(gain);
        gain.connect(ctx.destination);
        osc.start(now + idx * 0.14);
        osc.stop(now + idx * 0.14 + 0.30);
      }});
    }} catch (_) {{}}
  }}

  function render() {{
    display.textContent = fmt(remaining);
    const pct = totalSec > 0 ? (remaining / totalSec) * 100 : 0;
    bar.style.width = pct.toFixed(1) + "%";
    card.classList.remove("is-warn", "is-done");
    if (remaining <= 0) {{
      card.classList.add("is-done");
      statusEl.textContent = "Waktu persiapan selesai — mulai rekam!";
      toggleBtn.textContent = "Start";
    }} else if (timerId && remaining <= 10) {{
      card.classList.add("is-warn");
      statusEl.textContent = "10 detik terakhir — bersiap bicara";
      toggleBtn.textContent = "Pause";
    }} else if (timerId) {{
      statusEl.textContent = "Menyusun poin jawaban...";
      toggleBtn.textContent = "Pause";
    }} else {{
      statusEl.textContent = remaining < totalSec ? "Dijeda" : "Susun ide sebelum merekam";
      toggleBtn.textContent = "Start";
    }}
  }}

  function stopTimer() {{
    if (timerId) {{
      clearInterval(timerId);
      timerId = null;
    }}
  }}

  toggleBtn.addEventListener("click", () => {{
    if (timerId) {{
      stopTimer();
      render();
      return;
    }}
    if (remaining <= 0) remaining = totalSec;
    timerId = setInterval(() => {{
      remaining = Math.max(0, remaining - 1);
      if (remaining <= 0) {{
        stopTimer();
        playChime();
      }}
      render();
    }}, 1000);
    render();
  }});

  resetBtn.addEventListener("click", () => {{
    stopTimer();
    remaining = totalSec;
    render();
  }});

  presets.forEach((btn) => {{
    btn.addEventListener("click", () => {{
      stopTimer();
      totalSec = Number(btn.getAttribute("data-sec") || "60");
      remaining = totalSec;
      presets.forEach((b) => b.classList.toggle("active", b === btn));
      render();
    }});
  }});

  render();
}})();
</script>
</body>
</html>"""


def render_metrics_hud_html(summary: SessionSummary, target_s: int) -> str:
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

    safe_target = max(1, int(target_s))
    progress_pct = min(100.0, (summary.elapsed_seconds / safe_target) * 100.0)

    marker_html = ""
    if summary.total_words > 0:
        marker_pct = max(2.0, min(98.0, (summary.wpm / 200.0) * 100.0))
        marker_color = "var(--sc-green)" if summary.wpm_status == "Ideal" else "var(--sc-amber)"
        marker_html = f'<div class="sc-gauge-marker" style="left:{marker_pct:.1f}%; background:{marker_color};"></div>'

    if summary.filler_counts:
        top_items = sorted(summary.filler_counts.items(), key=lambda x: x[1], reverse=True)[:4]
        filler_detail = (
            '<div class="sc-filler-pills">'
            + "".join(f'<span class="sc-filler-tag sc-mono">{html.escape(k)} &times;{v}</span>' for k, v in top_items)
            + "</div>"
        )
    else:
        filler_detail = '<div class="sc-sub">Tidak ada lexical filler terdeteksi</div>'

    pause_detail = (
        f"Terlama {max(summary.long_pauses):.1f}s &middot; Hesitation Counter"
        if summary.long_pauses
        else "Hesitation Counter (&ge;1.5s)"
    )

    return _compact_html(
        f"""
        <div class="sc-hud-wrap">
          <div class="sc-status-bar">
            <div class="sc-status-row">
              <div class="sc-status-left">
                <span class="sc-done-badge">ANALYZED</span>
                <span class="sc-timer-val sc-mono">{format_time(summary.elapsed_seconds)}</span>
                <span class="sc-timer-sub sc-mono">/ {format_time(safe_target)}</span>
              </div>
              <div class="sc-status-meta sc-mono">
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
              <div class="sc-metric-val sc-mono" style="color:{wpm_color};">{summary.wpm:.1f}<span class="sc-metric-unit">WPM</span></div>
              <div class="sc-sub">Zona ideal IELTS &amp; interview: <strong style="color:var(--sc-green);">120&ndash;150 WPM</strong></div>
            </div>
            <div class="sc-gauge-track">
              <div class="sc-gauge-ideal"></div>
              {marker_html}
            </div>
            <div class="sc-gauge-ticks sc-mono">
              <span>0</span>
              <span>60</span>
              <span style="color:var(--sc-green); font-weight:700;">120&ndash;150 Ideal</span>
              <span>200+</span>
            </div>
          </div>
          <div class="sc-metrics-pair">
            <div class="sc-metric-card">
              <div class="sc-metric-head">
                <span class="sc-metric-label">Lexical Fillers</span>
                <span class="sc-chip" style="color:{filler_color}; background:{filler_bg};">{filler_state}</span>
              </div>
              <div class="sc-metric-val sc-mono" style="color:{filler_color};">{summary.total_fillers}</div>
              {filler_detail}
            </div>
            <div class="sc-metric-card">
              <div class="sc-metric-head">
                <span class="sc-metric-label">Long Pauses</span>
                <span class="sc-chip" style="color:{pause_color}; background:{pause_bg};">{pause_state}</span>
              </div>
              <div class="sc-metric-val sc-mono" style="color:{pause_color};">{summary.pause_count}</div>
              <div class="sc-sub">{pause_detail}</div>
            </div>
          </div>
        </div>
        """
    )


def render_focus_shield_html(summary: SessionSummary, target_s: int) -> str:
    return _compact_html(
        f"""
        <div class="sc-focus-shield">
          <div class="sc-focus-shield-head">
            <span class="sc-focus-chip">EXAM FOCUS MODE</span>
            <span class="sc-cue-tag sc-mono">RECORDED &middot; {format_time(summary.elapsed_seconds)} / {format_time(target_s)}</span>
          </div>
          <div class="sc-focus-shield-title">Analisis selesai dan tersimpan — hasil disembunyikan sementara</div>
          <div class="sc-focus-shield-sub">
            Metrik WPM, Lexical Fillers, Long Pauses, transkrip, dan feedback tetap disimpan ke riwayat.
            Klik <strong>Tampilkan Hasil &amp; Feedback</strong> di bawah saat kamu siap melakukan review.
          </div>
        </div>
        """
    )


def render_feedback_cards_html(feedback_items: list[dict]) -> str:
    level_map = {
        "good": ("var(--sc-green)", "var(--sc-green-soft)", "Ideal"),
        "warning": ("var(--sc-amber-ink)", "var(--sc-amber-soft)", "Perhatian"),
        "alert": ("var(--sc-danger)", "var(--sc-danger-soft)", "Fokus Perbaikan"),
    }
    cards: list[str] = []
    for item in feedback_items:
        accent, bg, label = level_map.get(item.get("level", "warning"), ("var(--sc-muted)", "var(--sc-surface)", "Info"))
        cards.append(
            _compact_html(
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

    grid: list[str] = []
    for tick in (50, 100, 150, 200):
        if tick <= max_wpm:
            gy = y_wpm(tick)
            grid.append(
                f'<line x1="{pad_l}" y1="{gy:.1f}" x2="{width - pad_r}" y2="{gy:.1f}" '
                f'stroke="var(--sc-line)" stroke-dasharray="3 4" stroke-width="1" />'
                f'<text x="{pad_l - 8}" y="{gy + 3.5:.1f}" text-anchor="end" font-size="10" '
                f'fill="var(--sc-muted)" class="sc-mono">{tick}</text>'
            )

    bar_w = min(22.0, max(8.0, (plot_w / max(n, 2)) * 0.34))
    bars: list[str] = []
    nodes: list[str] = []
    x_labels: list[str] = []
    for idx, (x, wv, fv, s) in enumerate(zip(xs, wpm_vals, filler_vals, recent)):
        ts = html.escape(str(s.get("timestamp", "")))
        if fv > 0:
            bh = (fv / max_fillers) * (plot_h * 0.40)
            bars.append(
                f'<rect x="{x - bar_w / 2:.1f}" y="{pad_t + plot_h - bh:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" '
                f'rx="3" fill="var(--sc-amber)" opacity="0.40"><title>{ts} — Fillers: {fv}</title></rect>'
            )
        cy = y_wpm(wv)
        fill = "var(--sc-green)" if 120 <= wv <= 150 else "var(--sc-brand)"
        nodes.append(
            f'<circle cx="{x:.1f}" cy="{cy:.1f}" r="4.5" fill="{fill}" stroke="var(--sc-raised)" stroke-width="2">'
            f'<title>{ts} · {wv:.1f} WPM · {fv} fillers</title></circle>'
        )
        x_labels.append(
            f'<text x="{x:.1f}" y="{height - 8}" text-anchor="middle" font-size="10" '
            f'fill="var(--sc-muted)" class="sc-mono">S{len(sessions) - n + idx + 1}</text>'
        )

    pts = " ".join(f"{x:.1f},{y_wpm(v):.1f}" for x, v in zip(xs, wpm_vals))
    polyline = (
        f'<polyline fill="none" stroke="var(--sc-blue)" stroke-width="2.5" stroke-linejoin="round" '
        f'stroke-linecap="round" points="{pts}" />'
        if n > 1
        else ""
    )

    return _compact_html(
        f"""
        <div class="sc-chart-card">
          <div class="sc-chart-head">
            <div>
              <div class="sc-chart-title">Progress Trend (12 Sesi Terakhir)</div>
              <div class="sc-sub">Arahkan kursor ke titik/batang untuk detail sesi</div>
            </div>
            <div class="sc-chart-legend">
              <span class="sc-legend-item"><span class="sc-legend-swatch" style="background:var(--sc-blue);"></span>WPM</span>
              <span class="sc-legend-item"><span class="sc-legend-swatch" style="background:var(--sc-green);"></span>Zona 120&ndash;150</span>
              <span class="sc-legend-item"><span class="sc-legend-swatch" style="background:var(--sc-amber);"></span>Fillers</span>
            </div>
          </div>
          <svg viewBox="0 0 {width} {height}" width="100%" style="display:block; max-height:190px; overflow:visible;" role="img" aria-label="WPM and Fillers trend chart">
            <rect x="{pad_l}" y="{ideal_top:.1f}" width="{plot_w}" height="{ideal_h:.1f}" fill="var(--sc-green-soft)" rx="4" />
            <text x="{width - pad_r - 4}" y="{ideal_top + 11:.1f}" text-anchor="end" font-size="9.5" font-weight="600" fill="var(--sc-green)">Ideal 120&ndash;150 WPM</text>
            {"".join(grid)}
            {"".join(bars)}
            {polyline}
            {"".join(nodes)}
            {"".join(x_labels)}
          </svg>
        </div>
        """
    )


def render_session_inspector_html(session: dict) -> str:
    sel_mode = str(session.get("mode", "Practice"))
    sel_style = get_mode_style_key(sel_mode)
    sel_transcript = str(session.get("full_transcript", "") or "")
    sel_highlighted = (
        highlight_fillers_html(html.escape(sel_transcript))
        if sel_transcript.strip()
        else '<span class="sc-sub">Transkrip kosong.</span>'
    )
    filler_counts = session.get("filler_counts") or {}
    filler_pills = (
        '<div class="sc-filler-pills" style="margin-bottom:10px;">'
        + "".join(
            f'<span class="sc-filler-tag sc-mono">{html.escape(str(k))} &times;{int(v)}</span>'
            for k, v in sorted(filler_counts.items(), key=lambda x: x[1], reverse=True)
        )
        + "</div>"
        if filler_counts
        else ""
    )
    return _compact_html(
        f"""
        <div class="sc-cue-card sc-mode-{sel_style}">
          <div class="sc-cue-meta">
            <span class="sc-mode-badge sc-mode-{sel_style}">{html.escape(sel_mode)}</span>
            <span class="sc-cue-tag sc-mono">{html.escape(str(session.get('timestamp', '-')))}</span>
          </div>
          <div class="sc-cue-text" style="font-size:1.02rem; margin-bottom:10px;">{html.escape(str(session.get('prompt', '-') or '-'))}</div>
          <div class="sc-inspector-meta sc-mono">
            <span class="sc-mini-stat">Durasi: <strong>{format_time(float(session.get('elapsed_seconds', 0) or 0))}</strong></span>
            <span class="sc-mini-stat">Pace: <strong>{float(session.get('wpm', 0) or 0):.1f} WPM ({html.escape(str(session.get('wpm_status', '-')))})</strong></span>
            <span class="sc-mini-stat">Words: <strong>{int(session.get('total_words', 0) or 0)}</strong></span>
            <span class="sc-mini-stat">Fillers: <strong>{int(session.get('total_fillers', 0) or 0)}</strong></span>
            <span class="sc-mini-stat">Long Pauses: <strong>{int(session.get('pause_count', 0) or 0)}</strong></span>
            <span class="sc-mini-stat">ASR Time: <strong>{float(session.get('avg_latency_ms', 0) or 0):.0f} ms</strong></span>
          </div>
          {filler_pills}
          <div class="sc-transcript-box">{sel_highlighted}</div>
        </div>
        """
    )


# ---------------------------------------------------------------------------
# Theme CSS (ported from page/theme.py light & dark design tokens)
# ---------------------------------------------------------------------------

def build_theme_css(theme_mode: str) -> str:
    if theme_mode == "dark":
        tokens = """
        :root {
          --sc-canvas: #14100c;
          --sc-surface: #1e1813;
          --sc-raised: #272019;
          --sc-ink: #f4eadb;
          --sc-muted: #b7a390;
          --sc-line: #3b2f25;
          --sc-brand: #ff5c48;
          --sc-brand-deep: #ff8a79;
          --sc-brand-soft: #3a1b16;
          --sc-on-brand: #1c1510;
          --sc-amber: #e0a85c;
          --sc-amber-soft: #3a2a16;
          --sc-amber-ink: #f0c98a;
          --sc-amber-border: rgba(224, 168, 92, 0.36);
          --sc-blue: #6fb3d1;
          --sc-blue-soft: rgba(111, 179, 209, 0.18);
          --sc-blue-ink: #96d4ef;
          --sc-blue-border: rgba(111, 179, 209, 0.34);
          --sc-green: #7cc08d;
          --sc-green-soft: rgba(124, 192, 141, 0.18);
          --sc-green-ink: #9be0ac;
          --sc-green-border: rgba(124, 192, 141, 0.34);
          --sc-plum: #bd9ad1;
          --sc-plum-soft: rgba(189, 154, 209, 0.17);
          --sc-plum-ink: #dec2f2;
          --sc-plum-border: rgba(189, 154, 209, 0.32);
          --sc-danger: #ff7b72;
          --sc-danger-soft: rgba(255, 123, 114, 0.16);
          --sc-card-shadow: none;
        }
        """
    else:
        tokens = """
        :root {
          --sc-canvas: #f6efe2;
          --sc-surface: #fbf7ed;
          --sc-raised: #fffdf9;
          --sc-ink: #2e1b10;
          --sc-muted: #6f5748;
          --sc-line: #ddd1be;
          --sc-brand: #d8291b;
          --sc-brand-deep: #a81e14;
          --sc-brand-soft: #f6d9d3;
          --sc-on-brand: #ffffff;
          --sc-amber: #c6863a;
          --sc-amber-soft: #f4e1be;
          --sc-amber-ink: #6b4413;
          --sc-amber-border: rgba(198, 134, 58, 0.38);
          --sc-blue: #2c6e8d;
          --sc-blue-soft: rgba(44, 110, 141, 0.14);
          --sc-blue-ink: #1b506a;
          --sc-blue-border: rgba(44, 110, 141, 0.30);
          --sc-green: #3f7a4f;
          --sc-green-soft: rgba(63, 122, 79, 0.14);
          --sc-green-ink: #245733;
          --sc-green-border: rgba(63, 122, 79, 0.32);
          --sc-plum: #72508a;
          --sc-plum-soft: rgba(114, 80, 138, 0.13);
          --sc-plum-ink: #533368;
          --sc-plum-border: rgba(114, 80, 138, 0.28);
          --sc-danger: #b3261e;
          --sc-danger-soft: rgba(179, 38, 30, 0.12);
          --sc-card-shadow: 0 1px 2px rgba(46, 27, 16, 0.05);
        }
        """

    rules = """
    html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
      background-color: var(--sc-canvas) !important;
      color: var(--sc-ink) !important;
    }

    [data-testid="stHeader"] {
      background: transparent !important;
    }

    .block-container {
      max-width: 1180px;
      padding-top: 4.0rem !important;
      padding-bottom: 2.8rem !important;
    }

    h1, h2, h3, h4, p, label, .stMarkdown, [data-testid="stWidgetLabel"] p {
      color: var(--sc-ink) !important;
    }

    [data-testid="stHeaderActionElements"],
    h1 a, h2 a, h3 a, h4 a {
      display: none !important;
    }

    .stCaption, [data-testid="stCaptionContainer"] p {
      color: var(--sc-muted) !important;
    }

    [data-testid="stTooltipIcon"] svg {
      color: var(--sc-muted) !important;
      stroke: var(--sc-muted) !important;
    }

    [data-testid="stMetric"] {
      background: var(--sc-raised) !important;
      border: 1px solid var(--sc-line) !important;
      border-radius: 14px !important;
      padding: 12px 14px !important;
      box-shadow: var(--sc-card-shadow);
    }

    [data-testid="stMetricLabel"] p {
      color: var(--sc-muted) !important;
    }

    [data-testid="stMetricValue"] {
      color: var(--sc-ink) !important;
    }

    [data-testid="stSelectbox"] [data-baseweb="select"],
    [data-testid="stSelectbox"] [data-baseweb="select"] > div,
    [data-testid="stSelectbox"] [data-baseweb="select"] > div > div {
      background-color: var(--sc-raised) !important;
      color: var(--sc-ink) !important;
      border-color: var(--sc-line) !important;
      border-radius: 12px !important;
    }

    [data-testid="stSelectbox"] [data-baseweb="select"] span,
    [data-testid="stSelectbox"] [data-baseweb="select"] div,
    [data-testid="stSelectbox"] [data-baseweb="select"] input {
      color: var(--sc-ink) !important;
    }

    [data-testid="stSelectbox"] [data-baseweb="select"] svg {
      color: var(--sc-muted) !important;
      fill: var(--sc-muted) !important;
    }

    .stTextArea textarea,
    .stTextInput input {
      background-color: var(--sc-raised) !important;
      color: var(--sc-ink) !important;
      caret-color: var(--sc-ink) !important;
      border: 1px solid var(--sc-line) !important;
      border-radius: 12px !important;
    }

    .stTextArea textarea::placeholder,
    .stTextInput input::placeholder {
      color: var(--sc-muted) !important;
      opacity: 0.80 !important;
    }

    div[data-baseweb="popover"] ul,
    div[data-baseweb="menu"],
    [data-testid="stPopoverBody"] {
      background-color: var(--sc-raised) !important;
      color: var(--sc-ink) !important;
      border: 1px solid var(--sc-line) !important;
      border-radius: 14px !important;
    }

    div[data-baseweb="menu"] li {
      color: var(--sc-ink) !important;
    }

    div[data-baseweb="menu"] li:hover {
      background-color: var(--sc-amber-soft) !important;
      color: var(--sc-amber-ink) !important;
    }

    .stButton button,
    .stDownloadButton button,
    button[data-testid="stBaseButton-secondary"],
    button[data-testid="stBaseButton-minimal"] {
      background-color: var(--sc-raised) !important;
      color: var(--sc-ink) !important;
      border: 1px solid var(--sc-line) !important;
      border-radius: 12px !important;
      font-weight: 600 !important;
      box-shadow: var(--sc-card-shadow) !important;
    }

    [data-testid="stPopover"] {
      display: flex !important;
      justify-content: flex-end !important;
    }

    [data-testid="stPopover"] > div {
      width: auto !important;
    }

    [data-testid="stPopover"] button {
      background-color: var(--sc-surface) !important;
      color: var(--sc-muted) !important;
      border: 1px solid var(--sc-line) !important;
      border-radius: 999px !important;
      padding: 0.22rem 0.85rem !important;
      min-height: 2rem !important;
      font-size: 0.78rem !important;
      font-weight: 600 !important;
      box-shadow: none !important;
      width: auto !important;
    }

    .stButton button p,
    .stButton button span,
    .stDownloadButton button p,
    .stDownloadButton button span,
    button[data-testid="stBaseButton-secondary"] p,
    button[data-testid="stBaseButton-secondary"] span {
      color: var(--sc-ink) !important;
    }

    [data-testid="stPopover"] button p,
    [data-testid="stPopover"] button span {
      color: var(--sc-muted) !important;
      font-size: 0.78rem !important;
    }

    [data-testid="stPopover"] button svg {
      color: var(--sc-muted) !important;
      fill: var(--sc-muted) !important;
    }

    .stButton button:hover:not(:disabled),
    .stDownloadButton button:hover:not(:disabled),
    [data-testid="stPopover"] button:hover:not(:disabled),
    button[data-testid="stBaseButton-secondary"]:hover:not(:disabled) {
      background-color: var(--sc-amber-soft) !important;
      color: var(--sc-amber-ink) !important;
      border-color: var(--sc-amber) !important;
    }

    .stButton button:hover:not(:disabled) p,
    .stButton button:hover:not(:disabled) span,
    [data-testid="stPopover"] button:hover:not(:disabled) p,
    [data-testid="stPopover"] button:hover:not(:disabled) span {
      color: var(--sc-amber-ink) !important;
    }

    [data-testid="stFileUploaderDropzone"] {
      background-color: var(--sc-raised) !important;
      border: 1px dashed var(--sc-line) !important;
      border-radius: 14px !important;
      color: var(--sc-ink) !important;
    }

    [data-testid="stFileUploaderDropzone"] small,
    [data-testid="stFileUploaderDropzone"] span {
      color: var(--sc-muted) !important;
    }

    .stButton button[kind="primary"],
    button[data-testid="stBaseButton-primary"] {
      background-color: var(--sc-brand) !important;
      color: var(--sc-on-brand) !important;
      border-color: var(--sc-brand) !important;
    }

    .stButton button[kind="primary"] p,
    .stButton button[kind="primary"] span,
    button[data-testid="stBaseButton-primary"] p,
    button[data-testid="stBaseButton-primary"] span {
      color: var(--sc-on-brand) !important;
    }

    .stButton button[kind="primary"]:hover:not(:disabled),
    button[data-testid="stBaseButton-primary"]:hover:not(:disabled) {
      background-color: var(--sc-brand-deep) !important;
      color: var(--sc-on-brand) !important;
      border-color: var(--sc-brand-deep) !important;
    }

    .stButton button:disabled,
    button[data-testid="stBaseButton-primary"]:disabled,
    button[data-testid="stBaseButton-secondary"]:disabled {
      opacity: 0.48 !important;
    }

    .stTabs [data-baseweb="tab-list"] {
      border-bottom: 1px solid var(--sc-line) !important;
      gap: 6px;
    }

    .stTabs [data-baseweb="tab"] {
      color: var(--sc-muted) !important;
      font-weight: 600 !important;
    }

    .stTabs [aria-selected="true"] {
      color: var(--sc-ink) !important;
      border-bottom-color: var(--sc-brand) !important;
    }

    .sc-mono {
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-variant-numeric: tabular-nums;
    }

    .sc-header-brand-wrap {
      display: flex;
      align-items: center;
      flex-wrap: wrap;
      gap: 12px;
      padding: 14px 18px;
      border-radius: 16px;
      border: 1px solid var(--sc-line);
      background: var(--sc-raised);
      box-shadow: var(--sc-card-shadow);
    }

    .sc-brand-mark {
      width: 40px;
      height: 40px;
      border-radius: 12px;
      display: flex;
      align-items: center;
      justify-content: center;
      background: var(--sc-brand-soft);
      border: 1px solid var(--sc-line);
      color: var(--sc-brand-deep);
      flex-shrink: 0;
    }

    .sc-brand-title {
      font-size: 1.2rem;
      font-weight: 700;
      color: var(--sc-ink);
      line-height: 1.2;
    }

    .sc-brand-sub {
      font-size: 0.84rem;
      color: var(--sc-muted);
      margin-top: 2px;
    }

    .sc-header-pills {
      display: flex;
      align-items: center;
      flex-wrap: wrap;
      gap: 8px;
      margin-left: auto;
    }

    .sc-pill {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 5px 11px;
      border-radius: 999px;
      font-size: 0.78rem;
      font-weight: 600;
      border: 1px solid var(--sc-line);
      background: var(--sc-surface);
      color: var(--sc-muted);
    }

    .sc-pill-green {
      background: var(--sc-green-soft);
      color: var(--sc-green);
      border-color: var(--sc-green-border);
    }

    .sc-dot {
      width: 7px;
      height: 7px;
      border-radius: 999px;
      background: currentColor;
      display: inline-block;
    }

    .sc-cue-card {
      padding: 18px 22px;
      border-radius: 16px;
      border: 1px solid var(--sc-line);
      border-left: 4px solid var(--sc-blue);
      background: var(--sc-raised);
      box-shadow: var(--sc-card-shadow);
      margin-bottom: 14px;
    }

    .sc-cue-card.is-focus {
      padding: 22px 24px;
    }

    .sc-cue-card.sc-mode-ielts   { border-left-color: var(--sc-blue);  --sc-accent: var(--sc-blue); }
    .sc-cue-card.sc-mode-lpdp    { border-left-color: var(--sc-amber); --sc-accent: var(--sc-amber); }
    .sc-cue-card.sc-mode-job     { border-left-color: var(--sc-green); --sc-accent: var(--sc-green); }
    .sc-cue-card.sc-mode-default { border-left-color: var(--sc-plum);  --sc-accent: var(--sc-plum); }

    .sc-cue-meta {
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 8px;
      margin-bottom: 10px;
    }

    .sc-cue-badges {
      display: inline-flex;
      align-items: center;
      flex-wrap: wrap;
      gap: 6px;
    }

    .sc-mode-badge {
      display: inline-flex;
      align-items: center;
      padding: 3px 10px;
      border-radius: 10px;
      font-size: 0.76rem;
      font-weight: 700;
      border: 1px solid transparent;
    }

    .sc-mode-badge.sc-mode-ielts   { background: var(--sc-blue-soft);  color: var(--sc-blue-ink);  border-color: var(--sc-blue-border); }
    .sc-mode-badge.sc-mode-lpdp    { background: var(--sc-amber-soft); color: var(--sc-amber-ink); border-color: var(--sc-amber-border); }
    .sc-mode-badge.sc-mode-job     { background: var(--sc-green-soft); color: var(--sc-green-ink); border-color: var(--sc-green-border); }
    .sc-mode-badge.sc-mode-default { background: var(--sc-plum-soft);  color: var(--sc-plum-ink);  border-color: var(--sc-plum-border); }

    .sc-focus-chip {
      display: inline-flex;
      align-items: center;
      padding: 3px 9px;
      border-radius: 10px;
      font-size: 0.72rem;
      font-weight: 700;
      letter-spacing: 0.04em;
      background: var(--sc-surface);
      border: 1px solid var(--sc-line);
      color: var(--sc-blue);
    }

    .sc-custom-chip {
      display: inline-flex;
      align-items: center;
      padding: 3px 9px;
      border-radius: 10px;
      font-size: 0.72rem;
      font-weight: 700;
      letter-spacing: 0.04em;
      background: var(--sc-plum-soft);
      border: 1px solid var(--sc-plum-border);
      color: var(--sc-plum-ink);
    }

    .sc-guide-box {
      font-size: 0.88rem;
      line-height: 1.5;
      color: var(--sc-ink);
    }

    .sc-guide-desc {
      margin-bottom: 8px;
      color: var(--sc-ink);
    }

    .sc-guide-sub {
      font-size: 0.80rem;
      font-weight: 600;
      color: var(--sc-muted);
    }

    .sc-guide-note {
      font-size: 0.80rem;
      color: var(--sc-muted);
      line-height: 1.45;
    }

    .sc-quick-flow {
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 10px;
      margin-top: 12px;
      padding: 14px 16px;
      border-radius: 16px;
      border: 1px solid var(--sc-line);
      background: var(--sc-raised);
      box-shadow: var(--sc-card-shadow);
    }

    @media (max-width: 760px) {
      .sc-quick-flow { grid-template-columns: 1fr; }
    }

    .sc-qf-step {
      display: flex;
      align-items: flex-start;
      gap: 10px;
    }

    .sc-qf-num {
      width: 24px;
      height: 24px;
      border-radius: 999px;
      display: inline-flex;
      align-items: center;
      justify-content: center;
      font-size: 0.76rem;
      font-weight: 700;
      flex-shrink: 0;
      background: var(--sc-amber-soft);
      color: var(--sc-amber-ink);
      border: 1px solid var(--sc-amber-border);
      margin-top: 1px;
    }

    .sc-qf-title {
      font-size: 0.86rem;
      font-weight: 700;
      color: var(--sc-ink);
      margin-bottom: 2px;
    }

    .sc-qf-desc {
      font-size: 0.79rem;
      line-height: 1.42;
      color: var(--sc-muted);
    }

    .sc-cue-tag {
      font-size: 0.74rem;
      font-weight: 700;
      letter-spacing: 0.06em;
      color: var(--sc-muted);
      text-transform: uppercase;
    }

    .sc-cue-text {
      font-size: 1.2rem;
      font-weight: 600;
      line-height: 1.48;
      color: var(--sc-ink);
      overflow-wrap: break-word;
    }

    .sc-cue-card.is-focus .sc-cue-text {
      font-size: 1.3rem;
      line-height: 1.44;
    }

    .sc-cue-points {
      margin-top: 12px;
      padding: 12px 15px;
      border-radius: 12px;
      border: 1px solid var(--sc-line);
      background: var(--sc-surface);
    }

    .sc-cue-points-label {
      font-size: 0.72rem;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: var(--sc-muted);
      margin-bottom: 9px;
    }

    .sc-cue-list {
      list-style: none !important;
      margin: 0 !important;
      padding: 0 !important;
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 10px 18px;
    }

    @media (max-width: 720px) {
      .sc-cue-list { grid-template-columns: 1fr; }
    }

    .sc-cue-item {
      display: flex;
      align-items: flex-start;
      gap: 10px;
      margin: 0 !important;
      padding: 0 !important;
      font-size: 0.88rem;
      line-height: 1.5;
      color: var(--sc-ink);
    }

    .sc-cue-bullet {
      width: 7px;
      height: 7px;
      border-radius: 999px;
      background: var(--sc-accent, var(--sc-blue));
      flex-shrink: 0;
      margin-top: 0.48em;
    }

    .sc-cue-item-text {
      flex: 1;
      min-width: 0;
      overflow-wrap: break-word;
    }

    .sc-status-bar {
      padding: 12px 16px;
      border-radius: 14px;
      border: 1px solid var(--sc-line);
      background: var(--sc-raised);
      box-shadow: var(--sc-card-shadow);
      margin-bottom: 12px;
    }

    .sc-status-row {
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 10px;
    }

    .sc-status-left {
      display: flex;
      align-items: center;
      gap: 8px;
    }

    .sc-done-badge {
      display: inline-block;
      padding: 3px 10px;
      border-radius: 999px;
      font-size: 0.72rem;
      font-weight: 700;
      letter-spacing: 0.05em;
      background: var(--sc-green-soft);
      color: var(--sc-green);
    }

    .sc-timer-val {
      font-size: 1.05rem;
      font-weight: 700;
      color: var(--sc-ink);
    }

    .sc-timer-sub {
      color: var(--sc-muted);
    }

    .sc-status-meta {
      display: flex;
      gap: 14px;
      font-size: 0.85rem;
      color: var(--sc-muted);
    }

    .sc-status-meta strong {
      color: var(--sc-ink);
    }

    .sc-progress-track {
      margin-top: 10px;
      height: 6px;
      border-radius: 999px;
      background: var(--sc-canvas);
      overflow: hidden;
    }

    .sc-progress-fill {
      height: 100%;
      border-radius: 999px;
      background: var(--sc-green);
    }

    .sc-metric-card {
      padding: 16px 20px;
      border-radius: 16px;
      border: 1px solid var(--sc-line);
      background: var(--sc-raised);
      box-shadow: var(--sc-card-shadow);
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
      color: var(--sc-muted);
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
    }

    .sc-metric-unit {
      font-size: 0.44em;
      font-weight: 600;
      color: var(--sc-muted);
      margin-left: 6px;
    }

    .sc-sub {
      font-size: 0.83rem;
      color: var(--sc-muted);
      line-height: 1.45;
    }

    .sc-gauge-track {
      position: relative;
      height: 10px;
      border-radius: 999px;
      background: var(--sc-canvas);
      border: 1px solid var(--sc-line);
    }

    .sc-gauge-ideal {
      position: absolute;
      left: 60%;
      width: 15%;
      top: -1px;
      bottom: -1px;
      border-radius: 999px;
      background: var(--sc-green-soft);
      border: 1px solid var(--sc-green);
    }

    .sc-gauge-marker {
      position: absolute;
      top: 50%;
      width: 14px;
      height: 14px;
      border-radius: 999px;
      transform: translate(-50%, -50%);
      border: 2px solid var(--sc-raised);
    }

    .sc-gauge-ticks {
      display: flex;
      justify-content: space-between;
      font-size: 0.72rem;
      color: var(--sc-muted);
      margin-top: 6px;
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
      background: var(--sc-amber-soft);
      color: var(--sc-amber-ink);
    }

    .sc-focus-shield {
      padding: 20px 22px;
      border-radius: 16px;
      border: 1px dashed var(--sc-line);
      background: var(--sc-raised);
      margin-bottom: 12px;
      display: flex;
      flex-direction: column;
      gap: 8px;
    }

    .sc-focus-shield-head {
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 8px;
    }

    .sc-focus-shield-title {
      font-size: 1rem;
      font-weight: 700;
      color: var(--sc-ink);
    }

    .sc-focus-shield-sub {
      font-size: 0.88rem;
      line-height: 1.55;
      color: var(--sc-muted);
    }

    .sc-transcript-box {
      padding: 18px 20px;
      border-radius: 16px;
      border: 1px solid var(--sc-line);
      background: var(--sc-raised);
      box-shadow: var(--sc-card-shadow);
      color: var(--sc-ink);
      font-size: 1.02rem;
      line-height: 1.75;
      min-height: 110px;
    }

    .sc-transcript-box mark {
      background: var(--sc-amber-soft) !important;
      color: var(--sc-amber-ink) !important;
      border-bottom: 2px solid var(--sc-amber);
      padding: 1px 5px !important;
      border-radius: 4px !important;
      font-weight: 600;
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
      border: 1px solid var(--sc-line);
      border-left-width: 4px;
      background: var(--sc-raised);
      box-shadow: var(--sc-card-shadow);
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
      color: var(--sc-ink);
    }

    .sc-chart-card {
      padding: 16px 20px;
      border-radius: 16px;
      border: 1px solid var(--sc-line);
      background: var(--sc-raised);
      box-shadow: var(--sc-card-shadow);
      margin-bottom: 14px;
    }

    .sc-chart-head {
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 10px;
      margin-bottom: 10px;
    }

    .sc-chart-title {
      font-size: 0.96rem;
      font-weight: 700;
      color: var(--sc-ink);
    }

    .sc-chart-legend {
      display: flex;
      align-items: center;
      gap: 14px;
      font-size: 0.78rem;
      color: var(--sc-muted);
    }

    .sc-legend-item {
      display: inline-flex;
      align-items: center;
      gap: 6px;
    }

    .sc-legend-swatch {
      width: 10px;
      height: 10px;
      border-radius: 3px;
      display: inline-block;
    }

    .sc-inspector-meta {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin-bottom: 12px;
    }

    .sc-mini-stat {
      padding: 5px 10px;
      border-radius: 10px;
      border: 1px solid var(--sc-line);
      background: var(--sc-surface);
      font-size: 0.80rem;
      color: var(--sc-muted);
    }

    .sc-mini-stat strong {
      color: var(--sc-ink);
    }
    """
    return f"<style>{_compact_html(tokens)} {_compact_html(rules)}</style>"


# ---------------------------------------------------------------------------
# Session state & widget callbacks (safe before widget instantiation)
# ---------------------------------------------------------------------------

def _init_session_state(prompts_map: dict[str, list[str]]) -> None:
    defaults: dict = {
        "theme_mode": "light",
        "sessions": [],
        "last_audio_hash": None,
        "latest_session_id": None,
        "latest_summary": None,
        "latest_feedback": [],
        "latest_target_s": 120,
        "show_cue_points": True,
        "show_prep_timer": True,
        "focus_review_mode": False,
        "audio_source_mode": "Rekam Langsung",
        "review_revealed": True,
        "confirm_clear_all": False,
        "history_notice": "",
        "custom_prompt": "",
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val

    first_mode = next(iter(prompts_map))
    if "selected_mode" not in st.session_state or st.session_state["selected_mode"] not in prompts_map:
        st.session_state["selected_mode"] = first_mode

    mode_prompts = prompts_map.get(st.session_state["selected_mode"], [])
    if "selected_prompt" not in st.session_state or st.session_state["selected_prompt"] not in mode_prompts:
        st.session_state["selected_prompt"] = mode_prompts[0] if mode_prompts else ""


def _toggle_theme() -> None:
    st.session_state["theme_mode"] = "dark" if st.session_state.get("theme_mode", "light") == "light" else "light"


def _on_mode_change(prompts_map: dict[str, list[str]]) -> None:
    new_mode = st.session_state.get("selected_mode", "")
    items = prompts_map.get(new_mode, [])
    if st.session_state.get("selected_prompt") not in items:
        st.session_state["selected_prompt"] = items[0] if items else ""


def _on_shuffle_prompt(prompts_map: dict[str, list[str]]) -> None:
    mode = st.session_state.get("selected_mode", "")
    items = prompts_map.get(mode, [])
    current = st.session_state.get("selected_prompt", "")
    candidates = [p for p in items if p != current] or items
    if candidates:
        st.session_state["selected_prompt"] = random.choice(candidates)
        st.session_state["custom_prompt"] = ""


def _reveal_review() -> None:
    st.session_state["review_revealed"] = True


def _delete_single_session(session_id: str) -> None:
    sessions: list[dict] = st.session_state.get("sessions", [])
    remaining = [s for s in sessions if s.get("id") != session_id]
    if len(remaining) == len(sessions):
        return
    st.session_state["sessions"] = remaining
    if st.session_state.get("latest_session_id") == session_id:
        st.session_state["latest_session_id"] = None
        st.session_state["latest_summary"] = None
        st.session_state["latest_feedback"] = []
    st.session_state["confirm_clear_all"] = False
    st.session_state["history_notice"] = "1 sesi berhasil dihapus dari riwayat."


def _clear_all_sessions() -> None:
    st.session_state["sessions"] = []
    st.session_state["latest_session_id"] = None
    st.session_state["latest_summary"] = None
    st.session_state["latest_feedback"] = []
    st.session_state["confirm_clear_all"] = False
    st.session_state["history_notice"] = "Semua riwayat sesi berhasil dihapus."


# ---------------------------------------------------------------------------
# Main Streamlit UI
# ---------------------------------------------------------------------------

def main() -> None:
    st.set_page_config(
        page_title="English Speaking Coach",
        page_icon=str(ICON_PATH) if ICON_PATH.exists() else "🎙️",
        layout="wide",
    )

    prompts_map = load_prompts()
    _init_session_state(prompts_map)

    theme_mode = st.session_state.get("theme_mode", "light")
    st.markdown(build_theme_css(theme_mode), unsafe_allow_html=True)

    # Header with Light/Dark Mode toggle
    hdr_col, toggle_col = st.columns([10, 2], vertical_alignment="center")
    with hdr_col:
        st.markdown(render_header_html(), unsafe_allow_html=True)
    with toggle_col:
        toggle_label = "☀️ Light" if theme_mode == "dark" else "🌙 Dark"
        st.button(
            toggle_label,
            key="theme_toggle_btn",
            on_click=_toggle_theme,
            use_container_width=True,
            help="Ganti tema tampilan Light / Dark Mode",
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
            mode = st.selectbox(
                "Mode Latihan",
                modes,
                key="selected_mode",
                on_change=_on_mode_change,
                args=(prompts_map,),
            )

            mode_prompts = prompts_map.get(mode, [])
            has_custom_prompt = bool(st.session_state.get("custom_prompt", "").strip())
            selected_prompt = st.selectbox(
                "Pertanyaan Latihan (Prompt)",
                mode_prompts,
                key="selected_prompt",
                disabled=has_custom_prompt,
            )

            st.button(
                "Shuffle Prompt",
                on_click=_on_shuffle_prompt,
                args=(prompts_map,),
                use_container_width=True,
            )

            custom_prompt = st.text_area(
                "Custom Prompt (Opsional)",
                placeholder="Ketik pertanyaan kustom di sini...",
                height=80,
                key="custom_prompt",
            )
            is_custom_active = bool(custom_prompt.strip())
            if is_custom_active:
                st.caption("Custom Prompt aktif — preset & bullet points otomatis disembunyikan.")

            duration_labels = [lbl for lbl, _ in DURATION_OPTIONS]
            duration_label = st.selectbox("Durasi Target", duration_labels, index=2)
            target_s = dict(DURATION_OPTIONS)[duration_label]

            st.markdown("**Practice Options**")
            show_cue_points = st.checkbox(
                "Cue Card Bullet Points",
                key="show_cue_points",
                disabled=is_custom_active,
                help="Tampilkan 4 poin panduan bicara (IELTS / LPDP / STAR) untuk pertanyaan preset di Cue Card.",
            )
            show_prep_timer = st.checkbox(
                "Prep Timer (30s / 60s)",
                key="show_prep_timer",
                help="Hitung mundur persiapan ala IELTS Part 2 (100% di browser) sebelum mulai berbicara.",
            )
            focus_review_mode = st.checkbox(
                "Focus / Review Mode",
                key="focus_review_mode",
                help="Sembunyikan metrik, transkrip, & feedback setelah merekam hingga tombol Tampilkan Hasil diklik.",
            )

        active_prompt = custom_prompt.strip() if is_custom_active else selected_prompt
        cue_points = [] if is_custom_active else get_cue_points(mode, active_prompt)

        with col_stage:
            st.markdown(
                render_cue_card_html(
                    mode=mode,
                    prompt=active_prompt,
                    target_s=target_s,
                    cue_points=cue_points,
                    show_cue_points=show_cue_points,
                    focus_mode=focus_review_mode,
                    is_custom=is_custom_active,
                ),
                unsafe_allow_html=True,
            )

            if show_prep_timer:
                components.html(render_prep_timer_component_html(theme_mode), height=66, scrolling=False)

            rec_hdr_col, util_col1, util_col2 = st.columns([6, 3, 3], vertical_alignment="center")
            with rec_hdr_col:
                st.markdown("#### Rekam / Upload Jawaban")
            with util_col1:
                with st.popover("? Lexical Fillers"):
                    st.markdown(render_fillers_guide_html(), unsafe_allow_html=True)
            with util_col2:
                with st.popover("Ganti Mikrofon"):
                    st.markdown("**Cara mengganti input mikrofon di browser:**")
                    st.markdown(
                        "Karena versi web ini berjalan di cloud, `st.audio_input()` merekam lewat mikrofon aktif browser.\n\n"
                        "1. Klik ikon **pengaturan situs / gembok** di kiri address bar browser.\n"
                        "2. Di bagian **Microphone**, pilih mikrofon yang diinginkan (mis. Headset / Mic USB).\n"
                        "3. Muat ulang halaman (**F5**) lalu klik ikon mikrofon.\n\n"
                        "*Tips: Jika sedang tidak memakai mic eksternal, kamu juga bisa memilih tab **Upload Audio** di bawah.*"
                    )

            source_mode = st.radio(
                "Sumber Audio",
                options=["Rekam Langsung", "Upload Audio"],
                horizontal=True,
                label_visibility="collapsed",
                key="audio_source_mode",
            )

            audio_bytes: Optional[bytes] = None
            if source_mode == "Rekam Langsung":
                recorded_file = st.audio_input(
                    "Klik ikon mikrofon untuk mulai berbicara, lalu klik Stop untuk transkripsi & analisis otomatis."
                )
                if recorded_file is None:
                    st.session_state["last_audio_hash"] = None
                else:
                    audio_bytes = recorded_file.getvalue()
            else:
                uploaded_file = st.file_uploader(
                    "Unggah rekaman suara Bahasa Inggris (.wav, .mp3, .m4a, .ogg, .webm — maks. 15 MB)",
                    type=["wav", "mp3", "m4a", "ogg", "webm"],
                    key="uploaded_audio_file",
                )
                if uploaded_file is None:
                    st.session_state["last_audio_hash"] = None
                else:
                    raw_upload = uploaded_file.getvalue()
                    if len(raw_upload) > MAX_UPLOAD_BYTES:
                        st.warning(
                            "Ukuran file melebihi 15 MB. Kompres atau potong rekaman agar tetap aman dalam batas memori Cloud."
                        )
                    else:
                        st.audio(raw_upload)
                        audio_bytes = raw_upload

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
                            st.error(f"Gagal memproses audio: {exc}")
                        else:
                            session_id = uuid.uuid4().hex[:8]
                            st.session_state["last_audio_hash"] = audio_hash
                            st.session_state["latest_session_id"] = session_id
                            st.session_state["latest_summary"] = summary
                            st.session_state["latest_feedback"] = feedback_items
                            st.session_state["latest_target_s"] = target_s
                            st.session_state["review_revealed"] = not focus_review_mode
                            if summary.total_words > 0:
                                record = summary.to_dict()
                                record["id"] = session_id
                                st.session_state["sessions"].append(record)

            latest_summary: Optional[SessionSummary] = st.session_state.get("latest_summary")
            latest_feedback: list[dict] = st.session_state.get("latest_feedback", [])
            latest_target_s: int = st.session_state.get("latest_target_s", target_s)
            is_hidden_for_focus = bool(
                latest_summary is not None
                and focus_review_mode
                and not st.session_state.get("review_revealed", True)
            )

            if latest_summary is not None:
                if is_hidden_for_focus:
                    st.markdown(
                        render_focus_shield_html(latest_summary, latest_target_s),
                        unsafe_allow_html=True,
                    )
                    st.button(
                        "Tampilkan Hasil & Feedback",
                        type="primary",
                        on_click=_reveal_review,
                        use_container_width=True,
                    )
                else:
                    st.markdown(
                        render_metrics_hud_html(latest_summary, latest_target_s),
                        unsafe_allow_html=True,
                    )
            else:
                st.markdown(render_quick_flow_html(), unsafe_allow_html=True)

        # Progressive Disclosure: reveal Transcript & Feedback only once a session has been analyzed
        latest_summary = st.session_state.get("latest_summary")
        latest_feedback = st.session_state.get("latest_feedback", [])
        is_hidden_for_focus = bool(
            latest_summary is not None
            and focus_review_mode
            and not st.session_state.get("review_revealed", True)
        )

        if latest_summary is not None and not is_hidden_for_focus:
            st.divider()
            tr_hdr_col, tr_info_col = st.columns([9, 3], vertical_alignment="center")
            with tr_hdr_col:
                st.markdown("### Transcript *(lexical fillers di-highlight)*")
            with tr_info_col:
                with st.popover("? Lexical Fillers"):
                    st.markdown(render_fillers_guide_html(), unsafe_allow_html=True)

            if latest_summary.full_transcript.strip():
                highlighted_html = highlight_fillers_html(html.escape(latest_summary.full_transcript))
                st.markdown(f'<div class="sc-transcript-box">{highlighted_html}</div>', unsafe_allow_html=True)

                dl_col1, dl_col2, dl_col3, _ = st.columns([1.3, 1.3, 1.3, 5.1], vertical_alignment="center")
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
                with dl_col3:
                    with st.popover("Salin Teks"):
                        st.caption("Klik ikon copy di pojok kanan atas kotak teks:")
                        st.code(latest_summary.full_transcript, language=None, wrap_lines=True)
            else:
                st.markdown(
                    _compact_html(
                        '<div class="sc-transcript-box" style="color:var(--sc-muted);">'
                        "Tidak ada kata Bahasa Inggris yang terdeteksi pada rekaman ini. Pastikan suara cukup jelas lalu coba lagi."
                        "</div>"
                    ),
                    unsafe_allow_html=True,
                )

            st.markdown("### Post-Session Actionable Feedback")
            if latest_feedback:
                st.markdown(render_feedback_cards_html(latest_feedback), unsafe_allow_html=True)

    # ------------------------------------------------------------------
    # TAB 2: SESSION HISTORY
    # ------------------------------------------------------------------
    with tab_history:
        notice = st.session_state.pop("history_notice", "")
        if notice:
            st.success(notice)

        sessions: list[dict] = st.session_state.get("sessions", [])
        # Ensure every session record has a stable id for safe single deletion
        for s in sessions:
            if not s.get("id"):
                s["id"] = uuid.uuid4().hex[:8]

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

            st.markdown("#### Session Inspector & Management")
            session_ids = [s["id"] for s in recent]
            label_by_id = {
                s["id"]: f"#{len(recent) - i} · {s.get('timestamp', '-')} · {s.get('mode', '-')} ({s.get('wpm', 0)} WPM)"
                for i, s in enumerate(recent)
            }
            if st.session_state.get("history_selected_id") not in session_ids:
                st.session_state["history_selected_id"] = session_ids[0]

            sel_col, del_col = st.columns([9, 3], vertical_alignment="bottom")
            with sel_col:
                selected_id = st.selectbox(
                    "Pilih sesi untuk membaca ulang transkrip atau menghapus",
                    options=session_ids,
                    format_func=lambda sid: label_by_id.get(sid, sid),
                    key="history_selected_id",
                )
            with del_col:
                st.button(
                    "Hapus Sesi Ini",
                    key="delete_single_session_btn",
                    on_click=_delete_single_session,
                    args=(selected_id,),
                    use_container_width=True,
                )

            selected_session = next((s for s in recent if s["id"] == selected_id), recent[0])
            st.markdown(render_session_inspector_html(selected_session), unsafe_allow_html=True)

            st.divider()
            st.markdown("#### Hapus Semua Riwayat")
            confirm_col, clear_col = st.columns([8, 4], vertical_alignment="center")
            with confirm_col:
                confirm_clear = st.checkbox(
                    "Konfirmasi: saya yakin ingin menghapus seluruh riwayat sesi ini",
                    key="confirm_clear_all",
                )
            with clear_col:
                st.button(
                    "Clear All Sessions",
                    key="clear_all_sessions_btn",
                    type="primary",
                    disabled=not confirm_clear,
                    on_click=_clear_all_sessions,
                    use_container_width=True,
                )

            st.caption(
                "Riwayat sesi disimpan di memori browser (`st.session_state`) agar privasi setiap pengguna terjaga di Streamlit Community Cloud."
            )


if __name__ == "__main__":
    main()
