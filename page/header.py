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
