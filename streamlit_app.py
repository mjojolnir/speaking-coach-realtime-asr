"""Streamlit Community Cloud edition of Local Real-Time English Speaking Coach.

Uses st.audio_input() + faster-whisper (base.en, CPU int8) while preserving
the core fluency analysis (src/analyzer.py) and feedback engine (src/feedback.py).
"""

from __future__ import annotations

import base64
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
from faster_whisper.vad import VadOptions, get_speech_timestamps

from src.analyzer import LEXICAL_FILLERS, FluencyAnalyzer, SessionSummary, highlight_fillers_html
from src.events import PauseEvent, TranscriptEvent
from src.feedback import generate_feedback

SAMPLE_RATE = 16000
LONG_PAUSE_SECONDS = 1.5
MAX_UPLOAD_BYTES = 15 * 1024 * 1024  # 15 MB guard for 2.7 GB Cloud RAM limit
PROMPTS_PATH = Path("data/prompts.json")
CUE_POINTS_PATH = Path("data/cue_points.json")
APP_NAME = "Parla"
APP_SUBTITLE = "Your private studio for fluency."
ICON_PATH = Path("assets/icon.png")
LOGO_CANDIDATES: tuple[Path, ...] = (
    Path("assets/logo.webp"),
    Path("assets/logo.png"),
    Path("assets/logo.svg"),
)
DEMO_SAMPLES: dict[str, dict] = {
    "ielts": {
        "button_label": "📘 Demo IELTS (~32s)",
        "path": Path("assets/demo_ielts_sample.mp3"),
        "mode": "IELTS Speaking Part 2",
        "prompt": "Describe a challenging project you worked on and how you overcame obstacles.",
        "duration_label": "1 Menit (60s)",
        "caption": "📘 Demo IELTS aktif (~32 detik, ada 3 lexical fillers & 1 jeda panjang).",
        "help": "Coba contoh jawaban IELTS Part 2 (~32 detik) dengan 3 lexical fillers dan 1 jeda panjang.",
    },
    "lpdp": {
        "button_label": "🎓 Demo LPDP (~1m 26s)",
        "path": Path("assets/demo_lpdp_sample.mp3"),
        "mode": "LPDP Scholarship Interview",
        "prompt": "What specific problem in Indonesia do you want to solve after graduating?",
        "duration_label": "1,5 Menit (90s)",
        "caption": "🎓 Demo LPDP aktif (~1m 26s, ada 4 lexical fillers & 2 jeda panjang).",
        "help": "Coba contoh jawaban wawancara LPDP (~1m 26s) dengan 4 lexical fillers dan 2 jeda panjang.",
    },
}

DURATION_OPTIONS: list[tuple[str, int]] = [
    ("1 Menit (60s)", 60),
    ("1,5 Menit (90s)", 90),
    ("2 Menit (120s)", 120),
    ("3 Menit (180s)", 180),
]

DEFAULT_FALLBACK_CUES: list[str] = [
    "Point: state your main answer clearly",
    "Reason: explain why you hold this view",
    "Example: back it up with a real experience",
    "Point: wrap up with a concise takeaway",
]

PROMPT_SHORT_LABELS: dict[str, str] = {
    "Describe a challenging project you worked on and how you overcame obstacles.": "Challenging project & obstacles",
    "Describe a skill you learned recently that has been useful in your daily life.": "Useful new skill learned",
    "Describe a time when you had to make an important decision under pressure.": "Decision under pressure",
    "Describe a piece of technology you find very helpful for studying or working.": "Helpful study / work technology",
    "Describe a person who has inspired you to improve yourself.": "Person who inspired you",
    "Tell us about yourself and why you are applying for this scholarship.": "Self-intro & LPDP motivation",
    "What specific problem in Indonesia do you want to solve after graduating?": "Problem in Indonesia to solve",
    "Describe a leadership experience where you had to manage a conflict in your team.": "Leadership & team conflict",
    "Why did you choose your target university and program, and how does it align with your career plan?": "Target university & career plan",
    "Tell us about your biggest failure and what concrete lesson you took from it.": "Biggest failure & key lesson",
    "Walk me through your background and what makes you a strong fit for this role.": "Background & role fit",
    "Tell me about a time you disagreed with a teammate or manager. How did you handle it?": "Handling disagreement at work",
    "Describe a technical or analytical problem you solved from scratch.": "Technical problem from scratch",
    "How do you prioritize tasks when dealing with multiple tight deadlines?": "Prioritizing tight deadlines",
    "Where do you see yourself growing professionally in the next three years?": "3-year career growth plan",
}


def format_prompt_label(prompt: str, mode_prompts: list[str]) -> str:
    """Return a concise, scannable dropdown title so options never clip on narrow screens."""
    short = PROMPT_SHORT_LABELS.get(prompt, prompt)
    try:
        idx = mode_prompts.index(prompt) + 1
        return f"{idx}. {short}"
    except ValueError:
        return short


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


def detect_vad_long_pauses(
    audio: np.ndarray,
    sampling_rate: int = SAMPLE_RATE,
    min_pause_s: float = LONG_PAUSE_SECONDS,
) -> list[float]:
    """Measure true inter-speech silence gaps (>=1.5s) via Silero VAD timestamps."""
    if len(audio) == 0:
        return []
    try:
        speech_chunks = get_speech_timestamps(
            audio,
            vad_options=VadOptions(min_silence_duration_ms=400),
            sampling_rate=sampling_rate,
        )
    except Exception:
        return []

    pauses: list[float] = []
    for idx in range(1, len(speech_chunks)):
        gap_s = (speech_chunks[idx]["start"] - speech_chunks[idx - 1]["end"]) / float(sampling_rate)
        if gap_s >= min_pause_s:
            pauses.append(float(gap_s))
    return pauses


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

    vad_pauses = detect_vad_long_pauses(audio, sampling_rate=SAMPLE_RATE, min_pause_s=LONG_PAUSE_SECONDS)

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
    fallback_pauses: list[float] = []
    prev_end: Optional[float] = None
    for seg in segments:
        seg_text = seg.text.strip()
        if not seg_text:
            continue
        if prev_end is not None:
            gap_s = float(seg.start) - prev_end
            if gap_s >= LONG_PAUSE_SECONDS:
                fallback_pauses.append(gap_s)
        prev_end = float(seg.end)
        texts.append(seg_text)

    for gap_s in (vad_pauses if vad_pauses else fallback_pauses):
        analyzer.add_pause(PauseEvent(duration_s=gap_s, timestamp=now))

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
            f"# {APP_NAME}: Session Report",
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
            f"{APP_NAME.upper()} - SESSION REPORT",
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


@st.cache_data(show_spinner=False)
def _encode_logo_file(path_str: str, mtime_ns: int) -> str:
    """Encode logo bytes as a base64 data URI, keyed on file mtime so asset swaps refresh automatically."""
    _ = mtime_ns
    path = Path(path_str)
    mime_map = {
        ".png": "image/png",
        ".svg": "image/svg+xml",
        ".webp": "image/webp",
    }
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    mime = mime_map.get(path.suffix.lower(), "image/png")
    return f"data:{mime};base64,{encoded}"


def _load_brand_logo_uri() -> Optional[str]:
    """Auto-load custom logo from assets/logo.{webp,png,svg} if provided."""
    for candidate in LOGO_CANDIDATES:
        if candidate.exists():
            try:
                return _encode_logo_file(str(candidate), candidate.stat().st_mtime_ns)
            except OSError:
                continue
    return None


def _resolve_page_icon() -> str:
    for candidate in (*LOGO_CANDIDATES, ICON_PATH):
        if candidate.exists():
            return str(candidate)
    return "🎙️"


def render_header_html() -> str:
    logo_uri = _load_brand_logo_uri()
    if logo_uri:
        mark_html = (
            f'<div class="sc-brand-mark is-img">'
            f'<img src="{logo_uri}" alt="{html.escape(APP_NAME)} logo" class="sc-brand-logo-img" />'
            f"</div>"
        )
    else:
        # Minimal editorial cadence-wave emblem (auto-replaced when assets/logo.png is added)
        mark_html = """
        <div class="sc-brand-mark" aria-hidden="true">
          <svg width="22" height="22" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
            <rect x="3.5" y="9" width="3" height="6" rx="1.5" fill="currentColor" opacity="0.55"></rect>
            <rect x="8.5" y="4.5" width="3" height="15" rx="1.5" fill="currentColor"></rect>
            <rect x="13.5" y="7" width="3" height="10" rx="1.5" fill="currentColor" opacity="0.85"></rect>
            <rect x="18.5" y="10" width="2.5" height="4" rx="1.25" fill="currentColor" opacity="0.55"></rect>
          </svg>
        </div>
        """

    return _compact_html(
        f"""
        <div class="sc-header-brand-wrap">
          {mark_html}
          <div class="sc-brand-copy">
            <div class="sc-brand-title">{html.escape(APP_NAME)}</div>
            <div class="sc-brand-sub">{html.escape(APP_SUBTITLE)}</div>
          </div>
          <div class="sc-header-pills">
            <span class="sc-status-chip sc-mono" title="Target tempo bicara ideal 120-150 WPM">
              <span class="sc-dot"></span>
              <span>Local AI</span>
              <span class="sc-chip-sep">&middot;</span>
              <span>120-150 WPM</span>
            </span>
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
    style_key = "default" if is_custom else get_mode_style_key(mode)
    safe_mode = html.escape(mode or "Practice Mode")
    safe_prompt = html.escape(
        prompt.strip() if prompt and prompt.strip() else "Pilih pertanyaan latihan atau tulis Custom Prompt di panel kiri."
    )
    focus_cls = " is-focus" if focus_mode else ""
    focus_chip = '<span class="sc-focus-chip">EXAM FOCUS</span>' if focus_mode else ""
    primary_badge = (
        '<span class="sc-mode-badge sc-mode-default">Custom Prompt</span>'
        if is_custom
        else f'<span class="sc-mode-badge sc-mode-{style_key}">{safe_mode}</span>'
    )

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
              {primary_badge}
              {focus_chip}
            </div>
            <span class="sc-cue-tag sc-mono">TARGET &middot; {format_time(target_s)}</span>
          </div>
          <div class="sc-cue-text">{safe_prompt}</div>
          {points_html}
        </div>
        """
    )


def render_fillers_hover_term_html(label: str = "lexical fillers", align_right: bool = False) -> str:
    pills = "".join(
        f'<span class="sc-filler-tag sc-mono">{html.escape(word)}</span>'
        for word in LEXICAL_FILLERS
    )
    popup_cls = "sc-term-popup sc-term-popup-right" if align_right else "sc-term-popup"
    return _compact_html(
        f"""
        <span class="sc-term-tip" tabindex="0">
          <span class="sc-term-text">{html.escape(label)}</span><span class="sc-term-q" aria-hidden="true">?</span>
          <span class="{popup_cls}" role="tooltip">
            <span class="sc-term-title">Apa itu Lexical Fillers?</span>
            <span class="sc-term-body">Kata pengisi yang sering keceplosan saat berpikir dan bikin jawaban kurang tegas. 7 frasa yang otomatis ditandai:</span>
            <span class="sc-filler-pills">{pills}</span>
            <span class="sc-term-foot">Jeda suara seperti &ldquo;um&rdquo; atau &ldquo;uh&rdquo; dihitung lewat <strong>Long Pauses (&ge; 1,5s)</strong>.</span>
          </span>
        </span>
        """
    )


def render_transcript_heading_html() -> str:
    return _compact_html(
        f"""
        <div class="sc-tr-heading">
          <span class="sc-tr-title">Transcript</span>
          <span class="sc-tr-sub">({render_fillers_hover_term_html("lexical fillers")} di-highlight)</span>
        </div>
        """
    )


def render_mic_hint_line_html() -> str:
    return _compact_html(
        """
        <div class="sc-rec-hint-line">
          <span>Klik tombol merah untuk mulai bicara, lalu tekan Stop agar langsung dianalisis.</span>
          <span class="sc-term-tip" tabindex="0">
            <span class="sc-term-text">Salah mikrofon</span><span class="sc-term-q" aria-hidden="true">?</span>
            <span class="sc-term-popup sc-term-popup-right" role="tooltip">
              <span class="sc-term-title">Cara Ganti Mikrofon di Browser</span>
              <span class="sc-term-body">Parla memakai mikrofon default yang aktif di browser kamu:</span>
              <ol class="sc-mic-steps">
                <li>Klik ikon <strong>pengaturan situs / gembok</strong> di kiri address bar.</li>
                <li>Pada bagian <strong>Microphone</strong>, pilih perangkat yang mau dipakai (Headset / Mic USB).</li>
                <li>Refresh halaman (<strong>F5</strong>), lalu klik tombol mikrofon merah lagi.</li>
              </ol>
              <span class="sc-term-foot">Atau pilih tab <strong>Upload Audio</strong> kalau mau analisis rekaman dari HP.</span>
            </span>
          </span>
        </div>
        """
    )


def render_quick_flow_html() -> str:
    fillers_tip = render_fillers_hover_term_html("7 lexical fillers", align_right=True)
    return _compact_html(
        f"""
        <div class="sc-quick-flow">
          <div class="sc-qf-step">
            <span class="sc-qf-num sc-mono">1</span>
            <div>
              <div class="sc-qf-title">Baca Cue Card</div>
              <div class="sc-qf-desc">Pilih mode latihan, lalu pakai Prep Timer (30s / 60s) untuk menyusun poin jawaban.</div>
            </div>
          </div>
          <div class="sc-qf-step">
            <span class="sc-qf-num sc-mono">2</span>
            <div>
              <div class="sc-qf-title">Rekam atau Upload</div>
              <div class="sc-qf-desc">Rekam langsung dari browser atau upload file audio (.wav / .mp3 / .m4a).</div>
            </div>
          </div>
          <div class="sc-qf-step">
            <span class="sc-qf-num sc-mono">3</span>
            <div>
              <div class="sc-qf-title">Lihat Evaluasi</div>
              <div class="sc-qf-desc">Cek tempo bicara (120-150 WPM), highlight {fillers_tip}, jeda panjang, dan saran latihan.</div>
            </div>
          </div>
        </div>
        """
    )


def render_copy_button_component_html(text: str, theme_mode: str) -> str:
    """Minimalistic 1-click inline Copy pill (zero popover, zero server rerun)."""
    if theme_mode == "dark":
        bg, border, ink, hover_bg, hover_border, hover_ink, ok_bg, ok_ink, ok_border = (
            "#1e1813", "#3b2f25", "#b7a390",
            "#3a2a16", "#e0a85c", "#f0c98a",
            "rgba(124, 192, 141, 0.18)", "#9be0ac", "rgba(124, 192, 141, 0.34)",
        )
    else:
        bg, border, ink, hover_bg, hover_border, hover_ink, ok_bg, ok_ink, ok_border = (
            "#fbf7ed", "#ddd1be", "#6f5748",
            "#f4e1be", "#c6863a", "#6b4413",
            "rgba(63, 122, 79, 0.14)", "#245733", "rgba(63, 122, 79, 0.32)",
        )
    safe_json = json.dumps(text).replace("</", "<\\/")
    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    background: transparent;
    display: flex;
    justify-content: flex-end;
    align-items: center;
    height: 34px;
    overflow: hidden;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  }}
  button {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
    height: 32px;
    padding: 0 12px;
    border-radius: 999px;
    border: 1px solid {border};
    background: {bg};
    color: {ink};
    font-size: 12.5px;
    font-weight: 600;
    cursor: pointer;
    transition: all 0.15s ease;
    white-space: nowrap;
  }}
  button:hover {{
    background: {hover_bg};
    border-color: {hover_border};
    color: {hover_ink};
  }}
  button.copied {{
    background: {ok_bg};
    border-color: {ok_border};
    color: {ok_ink};
  }}
</style>
</head>
<body>
  <button type="button" id="copyBtn" title="Salin transkrip ke clipboard">
    <svg id="copyIcon" width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
      <rect x="9" y="9" width="13" height="13" rx="2" ry="2"></rect>
      <path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"></path>
    </svg>
    <span id="copyLabel">Salin</span>
  </button>
<script>
(() => {{
  const payload = {safe_json};
  const btn = document.getElementById("copyBtn");
  const label = document.getElementById("copyLabel");
  let resetId = null;

  function markCopied() {{
    btn.classList.add("copied");
    label.textContent = "Tersalin";
    if (resetId) clearTimeout(resetId);
    resetId = setTimeout(() => {{
      btn.classList.remove("copied");
      label.textContent = "Salin";
    }}, 1800);
  }}

  function fallbackCopy(str) {{
    const ta = document.createElement("textarea");
    ta.value = str;
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.focus();
    ta.select();
    try {{
      document.execCommand("copy");
      markCopied();
    }} catch (_) {{}}
    document.body.removeChild(ta);
  }}

  btn.addEventListener("click", () => {{
    if (navigator.clipboard && navigator.clipboard.writeText) {{
      navigator.clipboard.writeText(payload).then(markCopied).catch(() => fallbackCopy(payload));
    }} else {{
      fallbackCopy(payload);
    }}
  }});
}})();
</script>
</body>
</html>"""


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
  .left-main {{
    display: inline-flex;
    align-items: center;
    gap: 9px;
    flex-shrink: 0;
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
    min-width: 56px;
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
    padding: 5px 10px;
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
    transition: background 0.15s ease, border-color 0.15s ease, color 0.15s ease;
    white-space: nowrap;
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
    padding: 5px 14px;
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

  @media (max-width: 530px) {{
    .card {{
      flex-direction: column;
      align-items: stretch;
      gap: 9px;
      padding: 10px 12px 13px 12px;
    }}
    .left {{
      width: 100%;
      justify-content: space-between;
      gap: 8px;
    }}
    .time {{
      font-size: 18px;
      min-width: 52px;
    }}
    .status {{
      font-size: 11.5px;
      text-align: right;
    }}
    .controls {{
      width: 100%;
      justify-content: space-between;
      gap: 6px;
    }}
    button {{
      padding: 6px 10px;
      min-height: 32px;
      font-size: 12px;
    }}
    button.primary {{
      flex: 1;
      text-align: center;
      padding: 6px 12px;
    }}
  }}
</style>
</head>
<body>
  <div class="card" id="card">
    <div class="left">
      <div class="left-main">
        <span class="badge">Prep Timer</span>
        <span class="time" id="display">01:00</span>
      </div>
      <span class="status" id="status">Siap mulai</span>
    </div>
    <div class="controls">
      <button type="button" class="preset" data-sec="30">30s</button>
      <button type="button" class="preset active" data-sec="60">60s</button>
      <button type="button" class="primary" id="toggleBtn">Start</button>
      <button type="button" id="resetBtn">Reset</button>
      <button type="button" id="soundBtn" title="Alarm aktif (klik untuk matikan)" aria-label="Toggle prep timer alarm">🔔</button>
    </div>
    <div class="bar-track"><div class="bar-fill" id="bar"></div></div>
  </div>
<script>
(() => {{
  let totalSec = 60;
  let remaining = 60;
  let timerId = null;
  let muted = false;
  let audioCtx = null;

  const card = document.getElementById("card");
  const display = document.getElementById("display");
  const statusEl = document.getElementById("status");
  const toggleBtn = document.getElementById("toggleBtn");
  const resetBtn = document.getElementById("resetBtn");
  const soundBtn = document.getElementById("soundBtn");
  const bar = document.getElementById("bar");
  const presets = Array.from(document.querySelectorAll("button.preset"));

  function fmt(sec) {{
    const s = Math.max(0, sec);
    const m = String(Math.floor(s / 60)).padStart(2, "0");
    const r = String(s % 60).padStart(2, "0");
    return m + ":" + r;
  }}

  function unlockAudio() {{
    try {{
      const Ctx = window.AudioContext || window.webkitAudioContext;
      if (!Ctx) return null;
      if (!audioCtx) audioCtx = new Ctx();
      if (audioCtx.state === "suspended") {{
        audioCtx.resume().catch(() => {{}});
      }}
      return audioCtx;
    }} catch (_) {{
      return null;
    }}
  }}

  function playNotes(notes) {{
    if (muted) return;
    const ctx = unlockAudio();
    if (!ctx) return;
    const base = ctx.currentTime;
    notes.forEach(([freq, offset, dur, peak]) => {{
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = "triangle";
      osc.frequency.setValueAtTime(freq, base + offset);
      gain.gain.setValueAtTime(0.0001, base + offset);
      gain.gain.exponentialRampToValueAtTime(peak, base + offset + 0.02);
      gain.gain.exponentialRampToValueAtTime(0.0001, base + offset + dur);
      osc.connect(gain);
      gain.connect(ctx.destination);
      osc.start(base + offset);
      osc.stop(base + offset + dur + 0.03);
    }});
  }}

  function playWarningTick() {{
    playNotes([[587.33, 0.0, 0.22, 0.14]]);
  }}

  function playAlarmChime() {{
    playNotes([
      [523.25, 0.0, 0.30, 0.22],
      [659.25, 0.18, 0.32, 0.24],
      [783.99, 0.36, 0.45, 0.25],
    ]);
  }}

  function render() {{
    display.textContent = fmt(remaining);
    const pct = totalSec > 0 ? (remaining / totalSec) * 100 : 0;
    bar.style.width = pct.toFixed(1) + "%";
    soundBtn.textContent = muted ? "🔇" : "🔔";
    soundBtn.title = muted ? "Alarm nonaktif (klik untuk aktifkan & tes bunyi)" : "Alarm aktif (klik untuk matikan)";
    card.classList.remove("is-warn", "is-done");
    if (remaining <= 0) {{
      card.classList.add("is-done");
      statusEl.textContent = "Waktu habis! Mulai rekam";
      toggleBtn.textContent = "Start";
    }} else if (timerId && remaining <= 10) {{
      card.classList.add("is-warn");
      statusEl.textContent = "10d lagi, bersiap!";
      toggleBtn.textContent = "Pause";
    }} else if (timerId) {{
      statusEl.textContent = "Berjalan...";
      toggleBtn.textContent = "Pause";
    }} else {{
      statusEl.textContent = remaining < totalSec ? "Dijeda" : "Siap mulai";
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
    // Unlock Web Audio inside direct click gesture so completion alarm is never blocked
    unlockAudio();
    if (timerId) {{
      stopTimer();
      render();
      return;
    }}
    if (remaining <= 0) remaining = totalSec;
    timerId = setInterval(() => {{
      remaining = Math.max(0, remaining - 1);
      if (remaining === 10) {{
        playWarningTick();
      }}
      if (remaining <= 0) {{
        stopTimer();
        playAlarmChime();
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

  soundBtn.addEventListener("click", () => {{
    muted = !muted;
    if (!muted) {{
      unlockAudio();
      playNotes([[659.25, 0.0, 0.18, 0.14]]);
    }}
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
    duration_ratio = summary.elapsed_seconds / float(safe_target)

    if summary.total_words == 0:
        dur_badge_html = ""
        progress_color = "var(--sc-muted)"
    elif duration_ratio < 0.60:
        dur_badge_html = (
            '<span class="sc-chip" style="color:var(--sc-amber-ink); background:var(--sc-amber-soft);">'
            "Terlalu Singkat</span>"
        )
        progress_color = "var(--sc-amber)"
    elif duration_ratio <= 1.15:
        dur_badge_html = (
            '<span class="sc-chip" style="color:var(--sc-green); background:var(--sc-green-soft);">'
            "Durasi Pas</span>"
        )
        progress_color = "var(--sc-green)"
    else:
        dur_badge_html = (
            '<span class="sc-chip" style="color:var(--sc-amber-ink); background:var(--sc-amber-soft);">'
            "Melewati Target</span>"
        )
        progress_color = "var(--sc-amber)"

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
                {dur_badge_html}
              </div>
              <div class="sc-status-meta sc-mono">
                <span>Proses: <strong>{summary.avg_latency_ms:.0f} ms</strong></span>
                <span>Words: <strong>{summary.total_words}</strong></span>
              </div>
            </div>
            <div class="sc-progress-track">
              <div class="sc-progress-fill" style="width:{progress_pct:.1f}%; background:{progress_color};"></div>
            </div>
          </div>
          <div class="sc-metric-card">
            <div class="sc-metric-head">
              <span class="sc-metric-label">Speaking Pace</span>
              <span class="sc-chip" style="color:{wpm_color}; background:{wpm_bg};">{html.escape(summary.wpm_status)}</span>
            </div>
            <div class="sc-pace-row">
              <div class="sc-metric-val sc-mono" style="color:{wpm_color};">{summary.wpm:.1f}<span class="sc-metric-unit">WPM</span></div>
              <div class="sc-sub">Zona ideal IELTS &amp; interview: <strong style="color:var(--sc-green);">120-150 WPM</strong></div>
            </div>
            <div class="sc-gauge-track">
              <div class="sc-gauge-ideal"></div>
              {marker_html}
            </div>
            <div class="sc-gauge-ticks sc-mono">
              <span>0</span>
              <span>60</span>
              <span style="color:var(--sc-green); font-weight:700;">120-150 Ideal</span>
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
          <div class="sc-focus-shield-title">Sesi selesai dan sudah tersimpan</div>
          <div class="sc-focus-shield-sub">
            Skor WPM, lexical fillers, jeda panjang, dan transkrip disembunyikan dulu biar kamu tetap fokus latihan.
            Klik <strong>Tampilkan Hasil &amp; Feedback</strong> di bawah kalau sudah siap lihat evaluasinya.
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
                f'rx="3" fill="var(--sc-amber)" opacity="0.40"><title>{ts} | Fillers: {fv}</title></rect>'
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
              <div class="sc-sub">Arahkan kursor atau tap titik di grafik untuk lihat detail sesi</div>
            </div>
            <div class="sc-chart-legend">
              <span class="sc-legend-item"><span class="sc-legend-swatch" style="background:var(--sc-blue);"></span>WPM</span>
              <span class="sc-legend-item"><span class="sc-legend-swatch" style="background:var(--sc-green);"></span>Zona 120-150</span>
              <span class="sc-legend-item"><span class="sc-legend-swatch" style="background:var(--sc-amber);"></span>Fillers</span>
            </div>
          </div>
          <svg viewBox="0 0 {width} {height}" width="100%" style="display:block; max-height:190px; overflow:visible;" role="img" aria-label="WPM and Fillers trend chart">
            <rect x="{pad_l}" y="{ideal_top:.1f}" width="{plot_w}" height="{ideal_h:.1f}" fill="var(--sc-green-soft)" rx="4" />
            <text x="{width - pad_r - 4}" y="{ideal_top + 11:.1f}" text-anchor="end" font-size="9.5" font-weight="600" fill="var(--sc-green)">Ideal 120-150 WPM</text>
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
            <span class="sc-mini-stat">Proses: <strong>{float(session.get('avg_latency_ms', 0) or 0):.0f} ms</strong></span>
          </div>
          {filler_pills}
          <div class="sc-transcript-box">{sel_highlighted}</div>
        </div>
        """
    )


def render_history_table_html(recent: list[dict]) -> str:
    """Themed responsive HTML table for Session History (avoids Glide canvas Light/Dark mismatch)."""
    rows_html: list[str] = []
    for s in recent:
        mode_str = str(s.get("mode", "-"))
        style_key = get_mode_style_key(mode_str)
        ts = html.escape(str(s.get("timestamp", "-")))
        dur = f"{float(s.get('elapsed_seconds', 0) or 0):.1f}"
        wpm = f"{float(s.get('wpm', 0) or 0):.1f}"
        fillers = int(s.get("total_fillers", 0) or 0)
        pauses = int(s.get("pause_count", 0) or 0)
        lat = f"{float(s.get('avg_latency_ms', 0) or 0):.0f}"
        rows_html.append(
            f"<tr>"
            f'<td class="sc-mono">{ts}</td>'
            f'<td><span class="sc-mode-badge sc-mode-{style_key} sc-table-badge">{html.escape(mode_str)}</span></td>'
            f'<td class="sc-mono sc-num">{dur}</td>'
            f'<td class="sc-mono sc-num"><strong>{wpm}</strong></td>'
            f'<td class="sc-mono sc-num">{fillers}</td>'
            f'<td class="sc-mono sc-num">{pauses}</td>'
            f'<td class="sc-mono sc-num">{lat}</td>'
            f"</tr>"
        )
    return _compact_html(
        f"""
        <div class="sc-history-table-wrap">
          <table class="sc-history-table">
            <thead>
              <tr>
                <th>Timestamp</th>
                <th>Mode</th>
                <th class="sc-num">Durasi (s)</th>
                <th class="sc-num">WPM</th>
                <th class="sc-num">Fillers</th>
                <th class="sc-num">Long Pauses</th>
                <th class="sc-num">Proses (ms)</th>
              </tr>
            </thead>
            <tbody>{"".join(rows_html)}</tbody>
          </table>
        </div>
        """
    )


def _get_host_theme_type() -> Optional[str]:
    """Read Streamlit's underlying React theme ('light' or 'dark') when available (Streamlit >= 1.46)."""
    try:
        ctx = getattr(st, "context", None)
        theme = getattr(ctx, "theme", None)
        val = getattr(theme, "type", None)
        if val in ("light", "dark"):
            return str(val)
    except Exception:
        pass
    return None


# ---------------------------------------------------------------------------
# Theme CSS (ported from page/theme.py light & dark design tokens)
# ---------------------------------------------------------------------------

def build_theme_css(theme_mode: str, host_theme: Optional[str] = None) -> str:
    if theme_mode == "dark":
        tokens = """
        :root {
          color-scheme: dark;
          --background-color: #14100c;
          --secondary-background-color: #272019;
          --text-color: #f4eadb;
          --primary-color: #ff5c48;
          --st-background-color: #14100c;
          --st-secondary-background-color: #272019;
          --st-text-color: #f4eadb;
          --st-primary-color: #ff5c48;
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
          color-scheme: light;
          --background-color: #f6efe2;
          --secondary-background-color: #fffdf9;
          --text-color: #2e1b10;
          --primary-color: #d8291b;
          --st-background-color: #f6efe2;
          --st-secondary-background-color: #fffdf9;
          --st-text-color: #2e1b10;
          --st-primary-color: #d8291b;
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
      background: var(--sc-canvas) !important;
      backdrop-filter: blur(8px);
    }

    /* Keep Streamlit top-right toolbar icons (Share, Star, Edit, GitHub, Menu) high-contrast in BOTH Light & Dark */
    [data-testid="stHeader"] button,
    [data-testid="stHeader"] a,
    [data-testid="stHeader"] span,
    [data-testid="stToolbar"] button,
    [data-testid="stToolbar"] a,
    [data-testid="stToolbar"] span,
    [data-testid="stToolbarActions"] button,
    [data-testid="stToolbarActions"] a,
    [data-testid="stMainMenu"] button {
      color: var(--sc-ink) !important;
    }

    [data-testid="stHeader"] svg,
    [data-testid="stToolbar"] svg,
    [data-testid="stToolbarActions"] svg,
    [data-testid="stMainMenu"] svg {
      color: var(--sc-ink) !important;
      fill: currentColor !important;
      opacity: 0.78 !important;
    }

    [data-testid="stHeader"] button:hover svg,
    [data-testid="stHeader"] a:hover svg,
    [data-testid="stToolbar"] button:hover svg,
    [data-testid="stToolbar"] a:hover svg {
      opacity: 1 !important;
    }

    /* Theme all Streamlit alert banners (st.info, st.success, st.warning, st.error) so OS Dark Mode never creates dark-on-dark boxes */
    [data-testid="stAlert"],
    [data-testid="stAlertContainer"],
    [data-testid="stNotification"],
    div[role="alert"] {
      background-color: var(--sc-raised) !important;
      color: var(--sc-ink) !important;
      border: 1px solid var(--sc-line) !important;
      border-left: 4px solid var(--sc-blue) !important;
      border-radius: 14px !important;
      box-shadow: var(--sc-card-shadow) !important;
    }

    [data-testid="stAlert"]:has([data-testid="stAlertContentSuccess"]),
    [data-testid="stAlertContainer"]:has([data-testid="stAlertContentSuccess"]) {
      border-left-color: var(--sc-green) !important;
      background-color: var(--sc-green-soft) !important;
    }

    [data-testid="stAlert"]:has([data-testid="stAlertContentWarning"]),
    [data-testid="stAlertContainer"]:has([data-testid="stAlertContentWarning"]) {
      border-left-color: var(--sc-amber) !important;
      background-color: var(--sc-amber-soft) !important;
    }

    [data-testid="stAlert"]:has([data-testid="stAlertContentError"]),
    [data-testid="stAlertContainer"]:has([data-testid="stAlertContentError"]) {
      border-left-color: var(--sc-danger) !important;
      background-color: var(--sc-danger-soft) !important;
    }

    [data-testid="stAlert"] p,
    [data-testid="stAlert"] span,
    [data-testid="stAlert"] div,
    [data-testid="stAlert"] strong,
    [data-testid="stAlertContainer"] p,
    [data-testid="stAlertContainer"] span,
    [data-testid="stAlertContainer"] div,
    [data-testid="stAlertContainer"] strong,
    [data-testid="stNotification"] p,
    div[role="alert"] p,
    div[role="alert"] strong {
      color: var(--sc-ink) !important;
    }

    [data-testid="stAlert"] > div,
    [data-testid="stAlertContainer"] > div {
      background: transparent !important;
    }

    [data-testid="stSpinner"] p,
    [data-testid="stSpinner"] div {
      color: var(--sc-ink) !important;
    }

    hr {
      border-color: var(--sc-line) !important;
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

    /* Fix hover tooltip bubble contrast in both Light and Dark modes (Practice Options ? icons, etc.) */
    [data-testid="stTooltipContent"],
    [data-testid="stTooltipContent"] > div,
    div[data-baseweb="tooltip"],
    div[data-baseweb="tooltip"] > div {
      background-color: var(--sc-raised) !important;
      color: var(--sc-ink) !important;
      border-color: var(--sc-line) !important;
    }

    [data-testid="stTooltipContent"] {
      border: 1px solid var(--sc-line) !important;
      border-radius: 12px !important;
      box-shadow: 0 6px 20px rgba(0, 0, 0, 0.16) !important;
    }

    [data-testid="stTooltipContent"] p,
    [data-testid="stTooltipContent"] span,
    [data-testid="stTooltipContent"] div,
    div[data-baseweb="tooltip"] p,
    div[data-baseweb="tooltip"] span,
    div[data-baseweb="tooltip"] div {
      color: var(--sc-ink) !important;
    }

    .stCheckbox label:has(input:not(:checked)) > span:first-child,
    [data-testid="stCheckbox"] label:has(input:not(:checked)) > span:first-child,
    .stRadio label:has(input:not(:checked)) > div:first-child,
    [data-testid="stRadio"] label:has(input:not(:checked)) > div:first-child {
      background-color: var(--sc-raised) !important;
      border: 1.5px solid var(--sc-line) !important;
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

    /* Opacity-only fade hides Popper's 1-frame (0,0) measure without ever touching transform */
    @keyframes sc-dropdown-in {
      0% { opacity: 0; }
      22% { opacity: 0; }
      100% { opacity: 1; }
    }

    /* Override BOTH React Aria (Streamlit 1.65+) and BaseWeb Selectbox + Textarea inputs */
    .stSelectbox > div:last-child,
    .stSelectbox > div:last-child > div,
    .stSelectbox [role="combobox"],
    .stSelectbox [role="combobox"] > div,
    [data-testid="stSelectbox"] > div:last-child,
    [data-testid="stSelectbox"] > div:last-child > div,
    [data-testid="stSelectbox"] [role="combobox"],
    .stSelectbox div[data-baseweb="select"],
    .stSelectbox div[data-baseweb="select"] > div,
    div[data-baseweb="select"],
    div[data-baseweb="select"] > div {
      background-color: var(--sc-raised) !important;
      color: var(--sc-ink) !important;
      border-color: var(--sc-line) !important;
      border-radius: 12px !important;
    }

    .stSelectbox > div:last-child,
    [data-testid="stSelectbox"] > div:last-child {
      border: 1px solid var(--sc-line) !important;
      box-shadow: var(--sc-card-shadow) !important;
      transition: border-color 0.18s ease, box-shadow 0.18s ease, background-color 0.18s ease !important;
    }

    .stSelectbox > div:last-child:hover,
    [data-testid="stSelectbox"] > div:last-child:hover {
      border-color: var(--sc-amber) !important;
    }

    .stSelectbox > div:last-child:focus-within,
    [data-testid="stSelectbox"] > div:last-child:focus-within {
      border-color: var(--sc-brand-deep) !important;
      box-shadow: 0 0 0 2px var(--sc-brand-soft) !important;
    }

    .stSelectbox > div:last-child > div,
    .stSelectbox [role="combobox"],
    .stSelectbox button,
    .stSelectbox input,
    .stSelectbox span,
    [data-testid="stSelectbox"] button,
    [data-testid="stSelectbox"] input,
    [data-testid="stSelectbox"] span,
    div[data-baseweb="select"] span,
    div[data-baseweb="select"] div,
    div[data-baseweb="select"] input {
      color: var(--sc-ink) !important;
      -webkit-text-fill-color: var(--sc-ink) !important;
      background-color: transparent !important;
      border-color: transparent !important;
      box-shadow: none !important;
    }

    .stSelectbox svg,
    [data-testid="stSelectbox"] svg,
    div[data-baseweb="select"] svg {
      color: var(--sc-muted) !important;
      fill: var(--sc-muted) !important;
      transition: transform 0.22s cubic-bezier(0.16, 1, 0.3, 1), color 0.16s ease !important;
    }

    .stSelectbox [aria-expanded="true"] svg,
    [data-testid="stSelectbox"] [aria-expanded="true"] svg,
    .stSelectbox:has([aria-expanded="true"]) svg {
      transform: rotate(180deg) !important;
      color: var(--sc-ink) !important;
    }

    div[data-baseweb="textarea"],
    div[data-baseweb="base-input"],
    div[data-baseweb="input"],
    .stTextArea > div,
    .stTextArea [data-baseweb="textarea"],
    .stTextArea [data-baseweb="base-input"] {
      background-color: var(--sc-raised) !important;
      border-color: var(--sc-line) !important;
      border-radius: 12px !important;
      box-shadow: none !important;
    }

    .stTextArea textarea,
    .stTextInput input {
      background-color: var(--sc-raised) !important;
      color: var(--sc-ink) !important;
      caret-color: var(--sc-ink) !important;
      border: 1px solid var(--sc-line) !important;
      border-radius: 12px !important;
      transition: border-color 0.18s ease, box-shadow 0.18s ease !important;
    }

    .stTextArea textarea::placeholder,
    .stTextInput input::placeholder {
      color: var(--sc-muted) !important;
      opacity: 0.80 !important;
    }

    /* Clean themed st.expander for compact Session Setup options */
    [data-testid="stExpander"] {
      background-color: var(--sc-raised) !important;
      border: 1px solid var(--sc-line) !important;
      border-radius: 12px !important;
      box-shadow: var(--sc-card-shadow) !important;
      overflow: hidden !important;
    }

    [data-testid="stExpander"] details {
      border: none !important;
      background: transparent !important;
    }

    [data-testid="stExpander"] summary {
      background-color: var(--sc-raised) !important;
      color: var(--sc-ink) !important;
      padding: 10px 14px !important;
      font-weight: 600 !important;
      transition: background-color 0.16s ease !important;
    }

    [data-testid="stExpander"] summary:hover {
      background-color: var(--sc-surface) !important;
      color: var(--sc-ink) !important;
    }

    [data-testid="stExpander"] summary p,
    [data-testid="stExpander"] summary span {
      color: var(--sc-ink) !important;
      font-size: 0.88rem !important;
      font-weight: 600 !important;
    }

    [data-testid="stExpander"] summary svg {
      color: var(--sc-muted) !important;
      fill: var(--sc-muted) !important;
    }

    [data-testid="stExpanderDetails"] {
      background-color: var(--sc-raised) !important;
      border-top: 1px solid var(--sc-line) !important;
      padding: 12px 14px !important;
    }

    /* Clean single-border dropdown popups (opacity-only entrance never conflicts with Popper or virtual list height) */
    div[data-baseweb="popover"],
    [data-testid="stPopoverBody"] {
      background-color: var(--sc-raised) !important;
      color: var(--sc-ink) !important;
      border: 1px solid var(--sc-line) !important;
      border-radius: 14px !important;
      box-shadow: 0 10px 28px rgba(46, 27, 16, 0.14) !important;
      overflow: hidden !important;
      animation: sc-dropdown-in 0.16s ease-out !important;
    }

    div[data-baseweb="popover"] > div,
    [data-testid="stPopoverBody"] > div,
    [data-testid="stSelectboxVirtualDropdown"],
    [role="listbox"],
    [role="listbox"] > div,
    div[data-baseweb="popover"] ul,
    div[data-baseweb="menu"],
    ul[role="listbox"] {
      background-color: var(--sc-raised) !important;
      color: var(--sc-ink) !important;
      border: none !important;
      box-shadow: none !important;
      border-radius: 12px !important;
    }

    [role="option"],
    div[data-baseweb="menu"] li,
    ul[role="listbox"] li[role="option"] {
      background-color: transparent !important;
      color: var(--sc-ink) !important;
      border-radius: 8px !important;
      transition: background-color 0.15s ease, color 0.15s ease, padding-left 0.15s ease !important;
    }

    [role="option"]:hover,
    [role="option"][aria-selected="true"],
    [role="option"][data-focused="true"],
    div[data-baseweb="menu"] li:hover,
    ul[role="listbox"] li[role="option"]:hover,
    ul[role="listbox"] li[aria-selected="true"] {
      background-color: var(--sc-amber-soft) !important;
      color: var(--sc-amber-ink) !important;
    }

    /* Compact danger-hover icon button for single-session delete */
    .st-key-delete_session_wrap [data-testid="stPopover"] {
      display: flex !important;
      justify-content: flex-end !important;
    }

    .st-key-delete_session_wrap [data-testid="stPopover"] button {
      width: 40px !important;
      height: 40px !important;
      min-width: 40px !important;
      min-height: 40px !important;
      padding: 0 !important;
      border-radius: 12px !important;
      background-color: var(--sc-raised) !important;
      border: 1px solid var(--sc-line) !important;
      color: var(--sc-muted) !important;
      display: inline-flex !important;
      align-items: center !important;
      justify-content: center !important;
      transition: background-color 0.16s ease, border-color 0.16s ease, color 0.16s ease, transform 0.14s ease !important;
    }

    .st-key-delete_session_wrap [data-testid="stPopover"] button svg {
      display: none !important;
    }

    .st-key-delete_session_wrap [data-testid="stPopover"] button:hover {
      background-color: var(--sc-danger-soft) !important;
      border-color: var(--sc-danger) !important;
      color: var(--sc-danger) !important;
      transform: translateY(-1px) !important;
    }

    @media (prefers-reduced-motion: reduce) {
      div[data-baseweb="popover"],
      [data-testid="stPopoverBody"] {
        animation: none !important;
      }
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

    /* Compact circular icon-only Light/Dark toggle in header */
    .st-key-theme_toggle_btn {
      display: flex !important;
      justify-content: flex-end !important;
    }

    .st-key-theme_toggle_btn button {
      width: 42px !important;
      height: 42px !important;
      min-width: 42px !important;
      min-height: 42px !important;
      padding: 0 !important;
      border-radius: 999px !important;
      display: inline-flex !important;
      align-items: center !important;
      justify-content: center !important;
      font-size: 1.05rem !important;
      line-height: 1 !important;
    }

    /* Enlarged, high-contrast Microphone Record button & clean recorder bar */
    [data-testid="stAudioInput"],
    [data-testid="stAudioInput"] > div {
      overflow: visible !important;
    }

    [data-testid="stAudioInputWave"],
    [data-testid="stAudioInput"] > div:last-child {
      background-color: var(--sc-raised) !important;
      border: 1.5px solid var(--sc-line) !important;
      border-radius: 16px !important;
      min-height: 68px !important;
      padding: 8px 14px !important;
      box-shadow: var(--sc-card-shadow) !important;
      color: var(--sc-ink) !important;
      overflow: visible !important;
    }

    /* Exact match ONLY Record & Stop buttons so Download/Clear recording icons never turn into giant red circles */
    [data-testid="stAudioInput"] button[aria-label="Record"],
    [data-testid="stAudioInput"] button[title="Record"],
    [data-testid="stAudioInput"] button[aria-label="Start recording"],
    [data-testid="stAudioInput"] button[title="Start recording"] {
      min-width: 44px !important;
      min-height: 44px !important;
      width: 44px !important;
      height: 44px !important;
      border-radius: 999px !important;
      display: inline-flex !important;
      align-items: center !important;
      justify-content: center !important;
      background-color: var(--sc-brand) !important;
      border: 2px solid var(--sc-brand) !important;
      color: #ffffff !important;
      box-shadow: 0 3px 12px rgba(216, 41, 27, 0.30) !important;
      transition: transform 0.15s ease, box-shadow 0.15s ease, background-color 0.15s ease !important;
    }

    [data-testid="stAudioInput"] button[aria-label="Record"]:hover,
    [data-testid="stAudioInput"] button[title="Record"]:hover,
    [data-testid="stAudioInput"] button[aria-label="Start recording"]:hover,
    [data-testid="stAudioInput"] button[title="Start recording"]:hover {
      background-color: var(--sc-brand-deep) !important;
      border-color: var(--sc-brand-deep) !important;
      transform: scale(1.06) !important;
    }

    [data-testid="stAudioInput"] button[aria-label="Record"] svg,
    [data-testid="stAudioInput"] button[title="Record"] svg,
    [data-testid="stAudioInput"] button[aria-label="Start recording"] svg,
    [data-testid="stAudioInput"] button[title="Start recording"] svg {
      width: 22px !important;
      height: 22px !important;
      color: #ffffff !important;
      fill: #ffffff !important;
    }

    [data-testid="stAudioInput"] button[aria-label="Stop"],
    [data-testid="stAudioInput"] button[title="Stop"],
    [data-testid="stAudioInput"] button[aria-label="Stop recording"],
    [data-testid="stAudioInput"] button[title="Stop recording"] {
      min-width: 44px !important;
      min-height: 44px !important;
      width: 44px !important;
      height: 44px !important;
      border-radius: 999px !important;
      display: inline-flex !important;
      align-items: center !important;
      justify-content: center !important;
      background-color: var(--sc-brand-deep) !important;
      border: 2px solid var(--sc-brand-deep) !important;
      color: #ffffff !important;
    }

    [data-testid="stAudioInput"] button[aria-label="Stop"] svg,
    [data-testid="stAudioInput"] button[title="Stop"] svg,
    [data-testid="stAudioInput"] button[aria-label="Stop recording"] svg,
    [data-testid="stAudioInput"] button[title="Stop recording"] svg {
      width: 20px !important;
      height: 20px !important;
      color: #ffffff !important;
      fill: #ffffff !important;
    }

    /* Make Play / Pause & secondary audio controls clearly visible in Light Mode */
    [data-testid="stAudioInput"] button:not([aria-label="Record"]):not([title="Record"]):not([aria-label="Start recording"]):not([title="Start recording"]):not([aria-label="Stop"]):not([title="Stop"]):not([aria-label="Stop recording"]):not([title="Stop recording"]) {
      background-color: transparent !important;
      color: var(--sc-ink) !important;
    }

    [data-testid="stAudioInput"] button:not([aria-label="Record"]):not([title="Record"]):not([aria-label="Start recording"]):not([title="Start recording"]):not([aria-label="Stop"]):not([title="Stop"]):not([aria-label="Stop recording"]):not([title="Stop recording"]) svg {
      color: var(--sc-ink) !important;
      fill: var(--sc-ink) !important;
      stroke: var(--sc-ink) !important;
    }

    /* Keep top-right Download / Clear action toolbar compact, themed, and unclipped */
    [data-testid="stAudioInputActionButtons"] {
      background-color: var(--sc-surface) !important;
      border: 1px solid var(--sc-line) !important;
      border-radius: 10px !important;
      padding: 2px 4px !important;
      gap: 2px !important;
      top: -14px !important;
      right: 10px !important;
      z-index: 5 !important;
    }

    [data-testid="stAudioInputActionButtons"] button {
      width: 26px !important;
      height: 26px !important;
      min-width: 26px !important;
      min-height: 26px !important;
      padding: 0 !important;
      border-radius: 8px !important;
      background-color: transparent !important;
      border: none !important;
      box-shadow: none !important;
      color: var(--sc-muted) !important;
    }

    [data-testid="stAudioInputActionButtons"] button:hover {
      background-color: var(--sc-amber-soft) !important;
      color: var(--sc-amber-ink) !important;
    }

    [data-testid="stAudioInputActionButtons"] button svg {
      width: 15px !important;
      height: 15px !important;
      color: currentColor !important;
      fill: currentColor !important;
    }

    /* Fix stopwatch 00:00 dark box contrast in both Light and Dark modes */
    [data-testid="stAudioInputWaveformTimeCode"],
    [data-testid="stAudioInput"] [data-testid*="TimeCode"],
    [data-testid="stAudioInput"] time {
      background: transparent !important;
      background-color: transparent !important;
      color: var(--sc-ink) !important;
      font-weight: 700 !important;
    }

    [data-testid="stAudioInput"] span {
      color: var(--sc-ink) !important;
      font-weight: 600 !important;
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
      gap: 14px;
      padding: 4px 2px 10px 2px;
    }

    .sc-brand-mark {
      width: 44px;
      height: 44px;
      border-radius: 12px;
      display: flex;
      align-items: center;
      justify-content: center;
      background: linear-gradient(135deg, var(--sc-amber-soft), var(--sc-brand-soft));
      border: 1px solid var(--sc-line);
      color: var(--sc-ink);
      flex-shrink: 0;
      overflow: hidden;
    }

    .sc-brand-mark.is-img {
      background: #2e190e;
      border: 1px solid var(--sc-line);
      padding: 0;
      box-shadow: 0 2px 8px rgba(46, 27, 16, 0.14);
    }

    .sc-brand-logo-img {
      width: 100%;
      height: 100%;
      object-fit: cover;
      display: block;
      transform: scale(1.30);
    }

    .sc-brand-copy {
      display: flex;
      flex-direction: column;
      gap: 2px;
    }

    .sc-brand-title {
      font-size: 1.44rem;
      font-weight: 800;
      letter-spacing: -0.025em;
      color: var(--sc-ink);
      line-height: 1.12;
    }

    .sc-brand-sub {
      font-size: 0.85rem;
      color: var(--sc-muted);
      letter-spacing: 0.005em;
    }

    .sc-header-pills {
      display: flex;
      align-items: center;
      flex-wrap: wrap;
      gap: 8px;
      margin-left: auto;
    }

    .sc-status-chip {
      display: inline-flex;
      align-items: center;
      gap: 7px;
      padding: 5px 12px;
      border-radius: 999px;
      font-size: 0.77rem;
      font-weight: 600;
      border: 1px solid var(--sc-line);
      background: var(--sc-raised);
      color: var(--sc-muted);
    }

    .sc-status-chip .sc-dot {
      color: var(--sc-green);
    }

    .sc-chip-sep {
      opacity: 0.45;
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

    .sc-tr-heading {
      display: flex;
      align-items: baseline;
      flex-wrap: wrap;
      gap: 8px;
      margin: 4px 0 8px 0;
    }

    .sc-tr-title {
      font-size: 1.45rem;
      font-weight: 700;
      color: var(--sc-ink);
      letter-spacing: -0.015em;
    }

    .sc-tr-sub {
      font-size: 0.96rem;
      font-style: italic;
      color: var(--sc-muted);
    }

    .sc-term-tip {
      position: relative;
      display: inline-flex;
      align-items: center;
      gap: 4px;
      cursor: help;
      font-style: normal;
      font-weight: 600;
      color: var(--sc-amber-ink);
      border-bottom: 1.5px dotted var(--sc-amber);
      padding-bottom: 1px;
    }

    .sc-term-q {
      display: inline-flex;
      align-items: center;
      justify-content: center;
      width: 15px;
      height: 15px;
      border-radius: 999px;
      font-size: 10px;
      font-weight: 700;
      background: var(--sc-amber-soft);
      color: var(--sc-amber-ink);
      border: 1px solid var(--sc-amber-border);
      line-height: 1;
    }

    .sc-term-popup {
      position: absolute;
      left: 0;
      bottom: calc(100% + 10px);
      width: 320px;
      max-width: 82vw;
      padding: 13px 15px;
      border-radius: 14px;
      border: 1px solid var(--sc-line);
      background: var(--sc-raised);
      color: var(--sc-ink);
      box-shadow: 0 10px 28px rgba(0, 0, 0, 0.22);
      z-index: 9999;
      opacity: 0;
      visibility: hidden;
      pointer-events: none;
      transform: translateY(4px);
      transition: opacity 0.16s ease, transform 0.16s ease, visibility 0.16s ease;
      display: flex;
      flex-direction: column;
      gap: 7px;
      font-size: 0.82rem;
      font-weight: 400;
      line-height: 1.48;
      text-align: left;
    }

    .sc-term-popup-right {
      left: auto;
      right: 0;
    }

    .sc-term-tip:hover .sc-term-popup,
    .sc-term-tip:focus .sc-term-popup,
    .sc-term-tip:focus-within .sc-term-popup {
      opacity: 1;
      visibility: visible;
      transform: translateY(0);
      pointer-events: auto;
    }

    .sc-term-title {
      font-size: 0.86rem;
      font-weight: 700;
      color: var(--sc-ink);
    }

    .sc-term-body {
      color: var(--sc-ink);
    }

    .sc-term-foot {
      font-size: 0.77rem;
      color: var(--sc-muted);
    }

    .sc-rec-hint-line {
      display: flex;
      align-items: baseline;
      justify-content: space-between;
      flex-wrap: wrap;
      gap: 6px 12px;
      font-size: 0.86rem;
      color: var(--sc-muted);
      margin: 2px 0 8px 0;
    }

    .sc-mic-steps {
      margin: 2px 0 4px 16px;
      padding: 0;
      display: flex;
      flex-direction: column;
      gap: 4px;
      color: var(--sc-ink);
    }

    [data-testid="stMarkdownContainer"] {
      overflow: visible !important;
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
      margin-bottom: 16px;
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

    .sc-history-table-wrap {
      width: 100%;
      overflow-x: auto;
      border-radius: 14px;
      border: 1px solid var(--sc-line);
      background: var(--sc-raised);
      box-shadow: var(--sc-card-shadow);
      margin-bottom: 16px;
    }

    .sc-history-table {
      width: 100%;
      border-collapse: collapse;
      font-size: 0.85rem;
      color: var(--sc-ink);
    }

    .sc-history-table th {
      text-align: left;
      padding: 10px 12px;
      font-size: 0.74rem;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      color: var(--sc-muted);
      background: var(--sc-surface);
      border-bottom: 1px solid var(--sc-line);
      white-space: nowrap;
    }

    .sc-history-table td {
      padding: 9px 12px;
      border-bottom: 1px solid var(--sc-line);
      color: var(--sc-ink);
      white-space: nowrap;
    }

    .sc-history-table tbody tr:last-child td {
      border-bottom: none;
    }

    .sc-history-table tbody tr:hover td {
      background: var(--sc-surface);
    }

    .sc-history-table .sc-num {
      text-align: right;
    }

    .sc-table-badge {
      font-size: 0.72rem;
      padding: 2px 8px;
    }

    /* Responsive Prep Timer iframe height so 2-row compact layout never clips on tablet/mobile */
    @media (max-width: 860px) {
      .st-key-prep_timer_wrap iframe {
        height: 108px !important;
        min-height: 108px !important;
      }
    }

    /* Mobile layout polish (phones & narrow screens <= 640px) */
    @media (max-width: 640px) {
      .block-container {
        padding-top: 3.5rem !important;
        padding-left: 0.9rem !important;
        padding-right: 0.9rem !important;
        padding-bottom: 5.5rem !important;
      }

      /* Keep Parla brand + theme toggle side-by-side on a single neat top row */
      .st-key-app_header_row [data-testid="stHorizontalBlock"] {
        flex-direction: row !important;
        flex-wrap: nowrap !important;
        align-items: flex-start !important;
        gap: 10px !important;
      }

      .st-key-app_header_row [data-testid="stColumn"]:first-child {
        flex: 1 1 auto !important;
        width: auto !important;
        min-width: 0 !important;
      }

      .st-key-app_header_row [data-testid="stColumn"]:last-child {
        flex: 0 0 auto !important;
        width: auto !important;
        min-width: 40px !important;
        padding-top: 2px !important;
      }

      .sc-header-brand-wrap {
        gap: 8px 10px;
        padding: 2px 0 6px 0;
      }

      .sc-brand-mark {
        width: 38px;
        height: 38px;
        border-radius: 10px;
      }

      .sc-brand-title {
        font-size: 1.24rem;
      }

      .sc-brand-sub {
        font-size: 0.78rem;
        line-height: 1.3;
      }

      .sc-header-pills {
        width: 100%;
        margin-left: 0;
        margin-top: 2px;
      }

      .sc-status-chip {
        font-size: 0.72rem;
        padding: 3px 10px;
      }

      .st-key-theme_toggle_btn button {
        width: 38px !important;
        height: 38px !important;
        min-width: 38px !important;
        min-height: 38px !important;
        font-size: 0.96rem !important;
      }

      /* Keep compact button pairs & inspector bar side-by-side on mobile */
      .st-key-shuffle_btn_row [data-testid="stHorizontalBlock"],
      .st-key-demo_btn_row [data-testid="stHorizontalBlock"],
      .st-key-export_btn_row [data-testid="stHorizontalBlock"] {
        flex-direction: row !important;
        flex-wrap: nowrap !important;
        gap: 8px !important;
      }

      .st-key-shuffle_btn_row [data-testid="stColumn"],
      .st-key-demo_btn_row [data-testid="stColumn"] {
        flex: 1 1 0 !important;
        width: 50% !important;
        min-width: 0 !important;
      }

      .st-key-export_btn_row [data-testid="stColumn"]:nth-child(1),
      .st-key-export_btn_row [data-testid="stColumn"]:nth-child(2) {
        flex: 1 1 0 !important;
        width: 50% !important;
        min-width: 0 !important;
      }

      .st-key-export_btn_row [data-testid="stColumn"]:nth-child(3) {
        display: none !important;
      }

      .st-key-transcript_hdr_row [data-testid="stHorizontalBlock"],
      .st-key-inspector_bar_row [data-testid="stHorizontalBlock"] {
        flex-direction: row !important;
        flex-wrap: nowrap !important;
        align-items: flex-end !important;
        gap: 8px !important;
      }

      .st-key-transcript_hdr_row [data-testid="stColumn"]:first-child,
      .st-key-inspector_bar_row [data-testid="stColumn"]:first-child {
        flex: 1 1 auto !important;
        width: auto !important;
        min-width: 0 !important;
      }

      .st-key-transcript_hdr_row [data-testid="stColumn"]:last-child,
      .st-key-inspector_bar_row [data-testid="stColumn"]:last-child {
        flex: 0 0 auto !important;
        width: auto !important;
        min-width: 44px !important;
      }

      /* 2x2 KPI tiles grid in Session History on mobile */
      .st-key-history_kpi_row [data-testid="stHorizontalBlock"] {
        display: grid !important;
        grid-template-columns: repeat(2, minmax(0, 1fr)) !important;
        gap: 8px !important;
      }

      .st-key-history_kpi_row [data-testid="stColumn"] {
        width: 100% !important;
        min-width: 0 !important;
      }

      /* Keep hover/tap tooltips cleanly inside phone viewport */
      .sc-term-popup,
      .sc-term-popup-right {
        left: 0 !important;
        right: auto !important;
        width: min(290px, calc(100vw - 36px)) !important;
      }

      .sc-cue-card {
        padding: 15px 16px;
      }

      .sc-cue-text {
        font-size: 1.06rem;
        line-height: 1.45;
      }

      .sc-cue-card.is-focus .sc-cue-text {
        font-size: 1.14rem;
      }

      .sc-metric-card {
        padding: 14px 16px;
      }

      .sc-metric-val {
        font-size: 1.75rem;
      }

      .sc-status-bar {
        padding: 11px 13px;
      }

      .sc-transcript-box {
        padding: 14px 15px;
        font-size: 0.96rem;
      }

      .sc-tr-title {
        font-size: 1.25rem;
      }

      .sc-tr-sub {
        font-size: 0.85rem;
      }

      .sc-chart-card {
        padding: 13px 14px;
      }
    }
    """
    # Target ONLY the single WaveSurfer leaf host div (Shadow DOM host is :empty in light DOM,
    # or direct parent of <canvas>) so filter applies exactly once and never double-inverts
    # or touches Record/Play buttons or the 00:00 timecode.
    wave_target = (
        '[data-testid="stAudioInput"] > div:last-child '
        'div:empty:not([data-testid*="TimeCode"]):not([data-testid*="Action"]), '
        '[data-testid="stAudioInput"] > div:last-child div:has(> canvas)'
    )
    if theme_mode == "dark":
        if host_theme == "dark":
            wave_filter = "brightness(1.18) contrast(1.18)"
        else:
            # Host theme is light (#2e1b10 espresso bars on #272019 dark pill -> invert to crisp warm cream)
            wave_filter = "invert(1) hue-rotate(180deg) brightness(1.08) contrast(1.18)"
    else:
        # Light mode: darken pale/cream bars into crisp high-contrast warm charcoal on #fffdf9
        wave_filter = "brightness(0.55) contrast(1.32)"

    wave_css = f"""
    {wave_target} {{
      background: transparent !important;
      filter: {wave_filter} !important;
    }}
    """
    return f"<style>{_compact_html(tokens)} {_compact_html(rules)} {_compact_html(wave_css)}</style>"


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
        "selected_duration_label": DURATION_OPTIONS[2][0],
        "active_demo_key": None,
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


def _on_shuffle_all(prompts_map: dict[str, list[str]]) -> None:
    """Randomize both Practice Mode and Prompt across all curated pairs."""
    current_pair = (st.session_state.get("selected_mode", ""), st.session_state.get("selected_prompt", ""))
    all_pairs = [(m, p) for m, items in prompts_map.items() for p in items]
    if not all_pairs:
        return
    # Prefer picking a different mode when possible so the surprise feels genuinely cross-mode
    other_mode_pairs = [pair for pair in all_pairs if pair[0] != current_pair[0]]
    candidates = other_mode_pairs or [pair for pair in all_pairs if pair != current_pair] or all_pairs
    new_mode, new_prompt = random.choice(candidates)
    st.session_state["selected_mode"] = new_mode
    st.session_state["selected_prompt"] = new_prompt
    st.session_state["custom_prompt"] = ""


def _reveal_review() -> None:
    st.session_state["review_revealed"] = True


def _load_demo_sample(sample_key: str, prompts_map: dict[str, list[str]]) -> None:
    meta = DEMO_SAMPLES.get(sample_key)
    if not meta:
        return
    target_mode = meta["mode"]
    target_prompt = meta["prompt"]
    if target_mode in prompts_map:
        st.session_state["selected_mode"] = target_mode
        if target_prompt in prompts_map[target_mode]:
            st.session_state["selected_prompt"] = target_prompt
        elif prompts_map[target_mode]:
            st.session_state["selected_prompt"] = prompts_map[target_mode][0]
    st.session_state["custom_prompt"] = ""
    st.session_state["selected_duration_label"] = meta["duration_label"]
    st.session_state["audio_source_mode"] = "Upload Audio"
    st.session_state["active_demo_key"] = sample_key
    st.session_state["last_audio_hash"] = None


def _clear_demo_sample() -> None:
    st.session_state["active_demo_key"] = None
    st.session_state["last_audio_hash"] = None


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
        page_title=f"{APP_NAME} | {APP_SUBTITLE.rstrip('.')}",
        page_icon=_resolve_page_icon(),
        layout="wide",
    )

    prompts_map = load_prompts()
    _init_session_state(prompts_map)

    theme_mode = st.session_state.get("theme_mode", "light")
    host_theme = _get_host_theme_type()
    st.markdown(build_theme_css(theme_mode, host_theme=host_theme), unsafe_allow_html=True)

    # Header with compact icon-only Light/Dark Mode toggle
    with st.container(key="app_header_row"):
        hdr_col, toggle_col = st.columns([11.2, 0.8], vertical_alignment="center")
        with hdr_col:
            st.markdown(render_header_html(), unsafe_allow_html=True)
        with toggle_col:
            toggle_icon = "☀️" if theme_mode == "dark" else "🌙"
            toggle_help = "Ganti ke Light Mode" if theme_mode == "dark" else "Ganti ke Dark Mode"
            st.button(
                toggle_icon,
                key="theme_toggle_btn",
                on_click=_toggle_theme,
                help=toggle_help,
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
                format_func=lambda p: format_prompt_label(p, mode_prompts),
                key="selected_prompt",
                disabled=has_custom_prompt,
            )

            with st.container(key="shuffle_btn_row"):
                shuf_col1, shuf_col2 = st.columns(2, gap="small")
                with shuf_col1:
                    st.button(
                        "🔀 Shuffle Prompt",
                        on_click=_on_shuffle_prompt,
                        args=(prompts_map,),
                        use_container_width=True,
                        help="Acak pertanyaan di mode latihan saat ini",
                    )
                with shuf_col2:
                    st.button(
                        "🎲 Acak Semua",
                        on_click=_on_shuffle_all,
                        args=(prompts_map,),
                        use_container_width=True,
                        help="Acak mode latihan dan pertanyaan secara bebas",
                    )

            duration_labels = [lbl for lbl, _ in DURATION_OPTIONS]
            duration_label = st.selectbox("Durasi Target", duration_labels, key="selected_duration_label")
            target_s = dict(DURATION_OPTIONS)[duration_label]

            with st.expander(
                "Opsi Tambahan",
                expanded=has_custom_prompt,
            ):
                custom_prompt = st.text_area(
                    "Custom Prompt (Opsional)",
                    placeholder="Ketik pertanyaan kamu sendiri di sini...",
                    height=80,
                    key="custom_prompt",
                )
                is_custom_active = bool(custom_prompt.strip())
                if is_custom_active:
                    st.caption("Custom prompt aktif. Pilihan preset dan bullet points disembunyikan dulu.")

                st.markdown("**Practice Options**")
                show_cue_points = st.checkbox(
                    "Cue Card Bullet Points",
                    key="show_cue_points",
                    disabled=is_custom_active,
                    help="Tampilkan 4 poin panduan bicara (IELTS / LPDP / STAR) di Cue Card.",
                )
                show_prep_timer = st.checkbox(
                    "Prep Timer (30s / 60s)",
                    key="show_prep_timer",
                    help="Timer hitung mundur 30 atau 60 detik sebelum mulai bicara.",
                )
                focus_review_mode = st.checkbox(
                    "Focus / Review Mode",
                    key="focus_review_mode",
                    help="Sembunyikan skor dan transkrip dulu setelah rekam, lalu buka kalau sudah siap review.",
                )

        active_mode = "Custom Prompt" if is_custom_active else mode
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
                with st.container(key="prep_timer_wrap"):
                    components.html(render_prep_timer_component_html(theme_mode), height=66, scrolling=False)

            st.markdown("#### Rekam / Upload Jawaban")

            source_mode = st.radio(
                "Sumber Audio",
                options=["Rekam Langsung", "Upload Audio"],
                horizontal=True,
                label_visibility="collapsed",
                key="audio_source_mode",
            )

            audio_bytes: Optional[bytes] = None
            if source_mode == "Rekam Langsung":
                if st.session_state.get("active_demo_key"):
                    st.session_state["active_demo_key"] = None
                st.markdown(render_mic_hint_line_html(), unsafe_allow_html=True)
                recorded_file = st.audio_input(
                    "Rekam jawaban Bahasa Inggris",
                    label_visibility="collapsed",
                )
                if recorded_file is None:
                    st.session_state["last_audio_hash"] = None
                else:
                    audio_bytes = recorded_file.getvalue()
            else:
                uploaded_file = st.file_uploader(
                    "Upload rekaman Bahasa Inggris (.wav, .mp3, .m4a, .ogg, .webm, .flac, maks. 15 MB)",
                    type=["wav", "mp3", "m4a", "ogg", "webm", "flac"],
                    key="uploaded_audio_file",
                )

                # Always show both curated demo buttons (IELTS & LPDP) cleanly side-by-side
                available_demos = [
                    (k, meta) for k, meta in DEMO_SAMPLES.items() if meta["path"].exists()
                ]
                if available_demos:
                    st.caption("Mau coba dulu? Pakai rekaman demo ini:")
                    with st.container(key="demo_btn_row"):
                        demo_cols = st.columns(len(available_demos), gap="small")
                        for col, (sample_key, meta) in zip(demo_cols, available_demos):
                            with col:
                                is_active = st.session_state.get("active_demo_key") == sample_key and uploaded_file is None
                                st.button(
                                    meta["button_label"],
                                    key=f"demo_btn_{sample_key}",
                                    on_click=_load_demo_sample,
                                    args=(sample_key, prompts_map),
                                    type="primary" if is_active else "secondary",
                                    use_container_width=True,
                                    help=meta["help"],
                                )

                active_demo_key = st.session_state.get("active_demo_key")
                active_demo_meta = DEMO_SAMPLES.get(active_demo_key) if active_demo_key else None

                if uploaded_file is not None:
                    st.session_state["active_demo_key"] = None
                    raw_upload = uploaded_file.getvalue()
                    if len(raw_upload) > MAX_UPLOAD_BYTES:
                        st.warning(
                            "Ukuran file lebih dari 15 MB. Kompres atau potong dulu rekamannya supaya bisa diproses."
                        )
                    else:
                        st.audio(raw_upload)
                        audio_bytes = raw_upload
                elif active_demo_meta and active_demo_meta["path"].exists():
                    demo_bytes = active_demo_meta["path"].read_bytes()
                    demo_info_col, demo_close_col = st.columns([9, 3], vertical_alignment="center")
                    with demo_info_col:
                        st.caption(active_demo_meta["caption"])
                    with demo_close_col:
                        st.button("Tutup Sample", on_click=_clear_demo_sample, use_container_width=True)
                    st.audio(demo_bytes, format="audio/mpeg")
                    audio_bytes = demo_bytes
                else:
                    st.session_state["last_audio_hash"] = None

            if audio_bytes:
                audio_hash = hashlib.sha256(audio_bytes).hexdigest()
                if audio_hash != st.session_state["last_audio_hash"]:
                    prev_session = (
                        st.session_state["sessions"][-1]
                        if st.session_state["sessions"]
                        else None
                    )
                    with st.spinner("Sedang mentranskripsi dan menganalisis rekaman kamu..."):
                        try:
                            summary, feedback_items = analyze_recording(
                                audio_bytes=audio_bytes,
                                mode=active_mode,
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
            has_transcript_text = bool(latest_summary.full_transcript.strip())
            if has_transcript_text:
                with st.container(key="transcript_hdr_row"):
                    tr_hdr_col, tr_copy_col = st.columns([10.2, 1.8], vertical_alignment="center")
                    with tr_hdr_col:
                        st.markdown(render_transcript_heading_html(), unsafe_allow_html=True)
                    with tr_copy_col:
                        components.html(
                            render_copy_button_component_html(latest_summary.full_transcript, theme_mode),
                            height=36,
                            scrolling=False,
                        )
            else:
                st.markdown(render_transcript_heading_html(), unsafe_allow_html=True)

            if has_transcript_text:
                highlighted_html = highlight_fillers_html(html.escape(latest_summary.full_transcript))
                st.markdown(f'<div class="sc-transcript-box">{highlighted_html}</div>', unsafe_allow_html=True)

                with st.container(key="export_btn_row"):
                    dl_col1, dl_col2, _ = st.columns([1.8, 1.8, 6.4], vertical_alignment="center")
                    ts_slug = time.strftime("%Y%m%d_%H%M%S")
                    with dl_col1:
                        st.download_button(
                            "📝 Export .md",
                            data=build_export_text(latest_summary, latest_feedback, fmt="md"),
                            file_name=f"parla_session_{ts_slug}.md",
                            mime="text/markdown",
                            use_container_width=True,
                        )
                    with dl_col2:
                        st.download_button(
                            "📄 Export .txt",
                            data=build_export_text(latest_summary, latest_feedback, fmt="txt"),
                            file_name=f"parla_session_{ts_slug}.txt",
                            mime="text/plain",
                            use_container_width=True,
                        )
            else:
                st.markdown(
                    _compact_html(
                        '<div class="sc-transcript-box" style="color:var(--sc-muted);">'
                        "Belum ada kata Bahasa Inggris yang terdengar jelas di rekaman ini. Cek mikrofon lalu coba rekam lagi."
                        "</div>"
                    ),
                    unsafe_allow_html=True,
                )

            st.markdown("### Evaluasi & Saran Latihan")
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
                "Belum ada riwayat latihan di browser ini. Coba selesaikan satu rekaman di tab **Practice Studio** dulu untuk melihat grafik progres, daftar sesi, dan transkripnya."
            )
        else:
            total = len(sessions)
            wpms = [float(s.get("wpm", 0) or 0) for s in sessions]
            fillers = [int(s.get("total_fillers", 0) or 0) for s in sessions]
            avg_wpm = sum(wpms) / total
            avg_fillers = sum(fillers) / total
            ideal_pct = (sum(1 for w in wpms if 120 <= w <= 150) / total) * 100.0

            with st.container(key="history_kpi_row"):
                k1, k2, k3, k4 = st.columns(4)
                k1.metric("Total Sessions", total)
                k2.metric("Average Pace", f"{avg_wpm:.1f} WPM")
                k3.metric("Avg Fillers / Sesi", f"{avg_fillers:.1f}")
                k4.metric("Ideal Pace Rate", f"{ideal_pct:.0f}%")

            st.markdown(render_trend_svg(sessions), unsafe_allow_html=True)

            recent = list(reversed(sessions[-20:]))
            st.markdown(render_history_table_html(recent), unsafe_allow_html=True)

            st.markdown("#### Detail & Kelola Sesi")
            session_ids = [s["id"] for s in recent]
            label_by_id = {
                s["id"]: f"#{len(recent) - i} · {s.get('timestamp', '-')} · {s.get('mode', '-')} ({s.get('wpm', 0)} WPM)"
                for i, s in enumerate(recent)
            }
            if st.session_state.get("history_selected_id") not in session_ids:
                st.session_state["history_selected_id"] = session_ids[0]

            with st.container(key="inspector_bar_row"):
                sel_col, del_col = st.columns([11.1, 0.9], vertical_alignment="bottom")
                with sel_col:
                    selected_id = st.selectbox(
                        "Pilih sesi untuk baca ulang transkrip atau hapus",
                        options=session_ids,
                        format_func=lambda sid: label_by_id.get(sid, sid),
                        key="history_selected_id",
                    )
                with del_col:
                    with st.container(key="delete_session_wrap"):
                        with st.popover("🗑️", help="Hapus sesi ini"):
                            st.markdown("**Hapus sesi ini?**")
                            st.caption("Sesi yang sedang dipilih akan dihapus dari riwayat browser ini.")
                            st.button(
                                "Ya, Hapus Sesi",
                                key="delete_single_session_btn",
                                type="primary",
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
                    "Saya yakin mau hapus semua riwayat sesi di browser ini",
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
                "Riwayat sesi hanya tersimpan sementara di browser kamu dan tidak dikirim ke server luar, jadi privasi tetap aman."
            )


if __name__ == "__main__":
    main()
