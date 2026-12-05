"""Top masthead section."""

import gradio as gr


def render_header_html() -> str:
    return """
    <div class="sc-header">
      <div class="sc-brand">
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
          <div class="sc-brand-sub">IELTS Part 2, LPDP, &amp; English Job Interview Practice</div>
        </div>
      </div>
      <div class="sc-header-pills">
        <span class="sc-pill sc-pill-live"><span class="sc-dot"></span> 100% Offline ASR</span>
        <span class="sc-pill sc-mono">small.en &middot; 120–150 WPM</span>
      </div>
    </div>
    """


def build_header_section() -> gr.HTML:
    return gr.HTML(value=render_header_html())
