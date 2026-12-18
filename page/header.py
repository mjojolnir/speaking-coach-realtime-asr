"""Top masthead section for Parla (Local Gradio PWA)."""

from __future__ import annotations

import base64
import html
from pathlib import Path

import gradio as gr

APP_NAME = "Parla"
APP_SUBTITLE = "Your private studio for fluency."
LOGO_CANDIDATES: tuple[Path, ...] = (
    Path("assets/logo.webp"),
    Path("assets/logo.png"),
    Path("assets/logo.svg"),
)


def _load_logo_data_uri() -> str | None:
    mime_map = {
        ".webp": "image/webp",
        ".png": "image/png",
        ".svg": "image/svg+xml",
    }
    for candidate in LOGO_CANDIDATES:
        if candidate.exists():
            try:
                encoded = base64.b64encode(candidate.read_bytes()).decode("ascii")
                mime = mime_map.get(candidate.suffix.lower(), "image/png")
                return f"data:{mime};base64,{encoded}"
            except OSError:
                continue
    return None


def render_header_html() -> str:
    logo_uri = _load_logo_data_uri()
    if logo_uri:
        mark_html = (
            '<div class="sc-brand-mark is-img">'
            f'<img src="{logo_uri}" alt="{html.escape(APP_NAME)} logo" class="sc-brand-logo-img" />'
            "</div>"
        )
    else:
        mark_html = """
        <div class="sc-brand-mark" aria-hidden="true">
          <svg width="20" height="20" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
            <rect x="3.5" y="9" width="3" height="6" rx="1.5" fill="currentColor" opacity="0.55"></rect>
            <rect x="8.5" y="4.5" width="3" height="15" rx="1.5" fill="currentColor"></rect>
            <rect x="13.5" y="7" width="3" height="10" rx="1.5" fill="currentColor" opacity="0.85"></rect>
            <rect x="18.5" y="10" width="2.5" height="4" rx="1.25" fill="currentColor" opacity="0.55"></rect>
          </svg>
        </div>
        """

    return f"""
    <div class="sc-header">
      <div class="sc-brand">
        {mark_html}
        <div>
          <div class="sc-brand-title">{html.escape(APP_NAME)}</div>
          <div class="sc-brand-sub">{html.escape(APP_SUBTITLE)}</div>
        </div>
      </div>
      <div class="sc-header-pills">
        <span class="sc-pill sc-pill-live"><span class="sc-dot"></span> 100% Offline ASR</span>
        <span class="sc-pill sc-mono">small.en &middot; 120-150 WPM</span>
        <button type="button" class="sc-theme-toggle" data-sc-theme-toggle aria-label="Toggle dark mode" aria-pressed="false" title="Switch light / dark theme">
          <svg class="sc-icon-moon" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
            <path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"></path>
          </svg>
          <svg class="sc-icon-sun" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
            <circle cx="12" cy="12" r="4"></circle>
            <line x1="12" y1="2" x2="12" y2="4"></line>
            <line x1="12" y1="20" x2="12" y2="22"></line>
            <line x1="4.93" y1="4.93" x2="6.34" y2="6.34"></line>
            <line x1="17.66" y1="17.66" x2="19.07" y2="19.07"></line>
            <line x1="2" y1="12" x2="4" y2="12"></line>
            <line x1="20" y1="12" x2="22" y2="12"></line>
            <line x1="4.93" y1="19.07" x2="6.34" y2="17.66"></line>
            <line x1="17.66" y1="6.34" x2="19.07" y2="4.93"></line>
          </svg>
          <span class="sc-theme-label">Dark</span>
        </button>
      </div>
    </div>
    """


def build_header_section() -> gr.HTML:
    return gr.HTML(value=render_header_html())
