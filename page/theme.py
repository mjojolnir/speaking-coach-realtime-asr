"""Beans-inspired design tokens, Gradio theme, and layout CSS (light & dark)."""

import gradio as gr


def build_theme() -> gr.themes.Base:
    return gr.themes.Default(
        primary_hue=gr.themes.colors.red,
        secondary_hue=gr.themes.colors.stone,
        neutral_hue=gr.themes.colors.stone,
        spacing_size=gr.themes.sizes.spacing_md,
        radius_size=gr.themes.sizes.radius_md,
        text_size=gr.themes.sizes.text_md,
    ).set(
        body_background_fill="#f6efe2",
        body_background_fill_dark="#14100c",
        background_fill_primary="#fffdf9",
        background_fill_primary_dark="#272019",
        background_fill_secondary="#fbf7ed",
        background_fill_secondary_dark="#1e1813",
        block_background_fill="#fbf7ed",
        block_background_fill_dark="#1e1813",
        block_label_background_fill="#fffdf9",
        block_label_background_fill_dark="#272019",
        block_label_text_color="#6f5748",
        block_label_text_color_dark="#b7a390",
        block_title_text_color="#2e1b10",
        block_title_text_color_dark="#f4eadb",
        input_background_fill="#fffdf9",
        input_background_fill_dark="#272019",
        input_background_fill_focus="#fffdf9",
        input_background_fill_focus_dark="#272019",
        input_border_color="#ddd1be",
        input_border_color_dark="#3b2f25",
        input_border_color_focus="#a81e14",
        input_border_color_focus_dark="#ff8a79",
        input_placeholder_color="#8a7262",
        input_placeholder_color_dark="#8f7d6c",
        body_text_color="#2e1b10",
        body_text_color_dark="#f4eadb",
        body_text_color_subdued="#6f5748",
        body_text_color_subdued_dark="#b7a390",
        border_color_primary="#ddd1be",
        border_color_primary_dark="#3b2f25",
        color_accent="#d8291b",
        color_accent_soft="#f6d9d3",
        color_accent_soft_dark="#3a1b16",
        table_even_background_fill="#fffdf9",
        table_even_background_fill_dark="#272019",
        table_odd_background_fill="#fbf7ed",
        table_odd_background_fill_dark="#1e1813",
        table_border_color="#ddd1be",
        table_border_color_dark="#3b2f25",
        table_row_focus="#f4e1be",
        table_row_focus_dark="#3a2a16",
        button_primary_background_fill="#d8291b",
        button_primary_background_fill_hover="#a81e14",
        button_primary_background_fill_dark="#ff5c48",
        button_primary_background_fill_hover_dark="#ff8a79",
        button_primary_text_color="#ffffff",
        button_primary_text_color_dark="#1c1510",
        button_secondary_background_fill="#fffdf9",
        button_secondary_background_fill_hover="#f4e1be",
        button_secondary_background_fill_dark="#272019",
        button_secondary_background_fill_hover_dark="#332920",
        button_secondary_text_color="#2e1b10",
        button_secondary_text_color_dark="#f4eadb",
        button_secondary_border_color="#ddd1be",
        button_secondary_border_color_dark="#3b2f25",
        block_border_width="1px",
        block_shadow="none",
        input_shadow="none",
        panel_border_width="1px",
    )


CUSTOM_CSS = """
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
  --sc-blue: #2c6e8d;
  --sc-blue-soft: rgba(44, 110, 141, 0.14);
  --sc-blue-ink: #1b506a;
  --sc-blue-border: rgba(44, 110, 141, 0.30);
  --sc-green: #3f7a4f;
  --sc-green-soft: rgba(63, 122, 79, 0.14);
  --sc-green-ink: #245733;
  --sc-green-border: rgba(63, 122, 79, 0.32);
  --sc-amber-border: rgba(198, 134, 58, 0.38);
  --sc-plum: #72508a;
  --sc-plum-soft: rgba(114, 80, 138, 0.13);
  --sc-plum-ink: #533368;
  --sc-plum-border: rgba(114, 80, 138, 0.28);
  --sc-danger: #b3261e;
  --sc-danger-soft: rgba(179, 38, 30, 0.12);
  --sc-card-shadow: 0 1px 2px rgba(46, 27, 16, 0.05);
}

:root.dark, :root .dark {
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

body,
gradio-app,
.gradio-container {
  background: var(--sc-canvas) !important;
  color: var(--sc-ink) !important;
}

gradio-app {
  width: 100% !important;
}

.gradio-container {
  width: 100% !important;
  max-width: 1200px !important;
  margin: 0 auto !important;
  padding-top: 16px !important;
  padding-bottom: 32px !important;
  box-sizing: border-box !important;
}

.gradio-container > .main,
.gradio-container .app,
.gradio-container .app.fillable,
.gradio-container main.contain {
  width: 100% !important;
  max-width: 100% !important;
  box-sizing: border-box !important;
}

/* Lock Practice Studio 2-column geometry so prompt length never resizes the page */
.sc-studio-row {
  width: 100% !important;
  max-width: 100% !important;
  box-sizing: border-box !important;
}

.sc-setup-col,
.sc-monitor-col {
  min-width: 0 !important;
  box-sizing: border-box !important;
}

@media (min-width: 860px) {
  .sc-studio-row {
    flex-wrap: nowrap !important;
  }

  .sc-setup-col {
    flex: 0 0 360px !important;
    width: 360px !important;
    max-width: 360px !important;
  }

  .sc-monitor-col {
    flex: 1 1 0% !important;
    width: 0 !important;
    min-width: 0 !important;
    max-width: 100% !important;
  }
}

.sc-mono {
  font-family: var(--font-mono, ui-monospace, SFMono-Regular, Menlo, Consolas, monospace);
  font-variant-numeric: tabular-nums;
}

/* Fix Gradio Dropdown text colliding with chevron & clean up form controls */
.sc-panel .block {
  background: transparent !important;
  border: none !important;
  padding: 0 !important;
  box-shadow: none !important;
}

.sc-panel label > span,
.sc-clean-field label > span {
  font-size: 0.82rem !important;
  font-weight: 600 !important;
  color: var(--sc-ink) !important;
  margin-bottom: 6px !important;
  display: block;
}

.sc-panel .wrap,
.sc-panel textarea,
.sc-clean-field .wrap {
  background: var(--sc-raised) !important;
  border: 1px solid var(--sc-line) !important;
  border-radius: 12px !important;
  box-shadow: var(--sc-card-shadow) !important;
  width: 100% !important;
  max-width: 100% !important;
  min-width: 0 !important;
  box-sizing: border-box !important;
}

.sc-panel .wrap .secondary-wrap,
.sc-clean-field .wrap .secondary-wrap {
  min-width: 0 !important;
  max-width: 100% !important;
}

.sc-panel .wrap .secondary-wrap input,
.sc-clean-field .wrap .secondary-wrap input {
  padding-right: 36px !important;
  text-overflow: ellipsis !important;
  overflow: hidden !important;
  white-space: nowrap !important;
  min-width: 0 !important;
  width: 100% !important;
  color: var(--sc-ink) !important;
}

.sc-panel .wrap:focus-within,
.sc-panel textarea:focus,
.sc-clean-field .wrap:focus-within {
  border-color: var(--sc-brand-deep) !important;
  box-shadow: 0 0 0 2px var(--sc-brand-soft) !important;
}

.sc-panel ul.options,
.sc-clean-field ul.options {
  background: var(--sc-raised) !important;
  border: 1px solid var(--sc-line) !important;
  border-radius: 12px !important;
  color: var(--sc-ink) !important;
}

.sc-panel ul.options li:hover,
.sc-panel ul.options li.selected,
.sc-clean-field ul.options li:hover,
.sc-clean-field ul.options li.selected {
  background: var(--sc-amber-soft) !important;
  color: var(--sc-amber-ink) !important;
}

/* Clean secondary & stop buttons */
button.secondary {
  background: var(--sc-raised) !important;
  border: 1px solid var(--sc-line) !important;
  color: var(--sc-ink) !important;
  border-radius: 12px !important;
  box-shadow: var(--sc-card-shadow) !important;
  font-weight: 600 !important;
}

button.secondary:hover:not(:disabled) {
  background: var(--sc-amber-soft) !important;
  color: var(--sc-amber-ink) !important;
}

button.primary {
  border-radius: 12px !important;
  font-weight: 700 !important;
}

button.stop {
  border-radius: 12px !important;
  font-weight: 700 !important;
}

/* Header */
.sc-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  flex-wrap: wrap;
  gap: 12px;
  padding: 16px 20px;
  border-radius: 16px;
  border: 1px solid var(--sc-line);
  background: var(--sc-raised);
  box-shadow: var(--sc-card-shadow);
  margin-bottom: 4px;
}

.sc-brand {
  display: flex;
  align-items: center;
  gap: 14px;
}

.sc-brand-mark {
  width: 44px;
  height: 44px;
  border-radius: 12px;
  display: flex;
  align-items: center;
  justify-content: center;
  background: var(--sc-brand-soft);
  border: 1px solid var(--sc-line);
  color: var(--sc-brand-deep);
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

.sc-brand-title {
  font-size: 1.38rem;
  font-weight: 800;
  letter-spacing: -0.025em;
  color: var(--sc-ink);
  line-height: 1.15;
}

.sc-brand-sub {
  font-size: 0.85rem;
  color: var(--sc-muted);
  margin-top: 2px;
}

.sc-header-pills {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 8px;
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

.sc-pill-live {
  background: var(--sc-green-soft);
  color: var(--sc-green);
}

.sc-theme-toggle {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 5px 12px;
  border-radius: 999px;
  font-size: 0.78rem;
  font-weight: 600;
  border: 1px solid var(--sc-line);
  background: var(--sc-surface);
  color: var(--sc-ink);
  cursor: pointer;
  transition: background-color 0.18s ease, border-color 0.18s ease, color 0.18s ease;
}

.sc-theme-toggle:hover {
  background: var(--sc-amber-soft);
  color: var(--sc-amber-ink);
  border-color: var(--sc-amber);
}

.sc-theme-toggle .sc-icon-sun {
  display: none;
}

:root.dark .sc-theme-toggle .sc-icon-sun,
:root .dark .sc-theme-toggle .sc-icon-sun {
  display: inline-block;
}

:root.dark .sc-theme-toggle .sc-icon-moon,
:root .dark .sc-theme-toggle .sc-icon-moon {
  display: none;
}

.sc-dot {
  width: 7px;
  height: 7px;
  border-radius: 999px;
  background: currentColor;
  display: inline-block;
}

/* Panels & Section Titles */
.sc-panel {
  border: 1px solid var(--sc-line) !important;
  border-radius: 16px !important;
  background: var(--sc-surface) !important;
  box-shadow: var(--sc-card-shadow) !important;
  padding: 18px !important;
  gap: 12px !important;
}

.sc-section-title-row {
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  gap: 10px;
  margin-bottom: 8px;
}

.sc-section-title {
  font-size: 0.96rem;
  font-weight: 700;
  color: var(--sc-ink);
  letter-spacing: -0.01em;
}

.sc-section-hint {
  font-size: 0.81rem;
  color: var(--sc-muted);
}

/* Practice Options Inset inside Session Setup */
.sc-options-card {
  padding: 10px 12px !important;
  border-radius: 12px !important;
  border: 1px solid var(--sc-line) !important;
  background: var(--sc-raised) !important;
  gap: 6px !important;
}

.sc-options-title {
  font-size: 0.74rem;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  color: var(--sc-muted);
}

.sc-options-row {
  gap: 8px !important;
}

.sc-option-check label {
  display: flex !important;
  align-items: center !important;
  gap: 7px !important;
  cursor: pointer;
}

.sc-option-check label > span {
  margin-bottom: 0 !important;
  font-size: 0.82rem !important;
  font-weight: 600 !important;
  color: var(--sc-ink) !important;
}

.sc-option-check .info {
  font-size: 0.74rem !important;
  color: var(--sc-muted) !important;
  margin-top: 2px !important;
}

/* Active Prompt Cue Card */
.sc-cue-card {
  width: 100%;
  box-sizing: border-box;
  padding: 18px 22px;
  border-radius: 16px;
  border: 1px solid var(--sc-line);
  border-left: 4px solid var(--sc-blue);
  background: var(--sc-raised);
  box-shadow: var(--sc-card-shadow);
  transition: border-color 0.2s ease, box-shadow 0.2s ease, padding 0.2s ease;
}

.sc-cue-card.sc-mode-ielts {
  border-left-color: var(--sc-blue);
  --sc-cue-accent: var(--sc-blue);
}

.sc-cue-card.sc-mode-lpdp {
  border-left-color: var(--sc-amber);
  --sc-cue-accent: var(--sc-amber);
}

.sc-cue-card.sc-mode-job {
  border-left-color: var(--sc-green);
  --sc-cue-accent: var(--sc-green);
}

.sc-cue-card.sc-mode-default {
  border-left-color: var(--sc-plum);
  --sc-cue-accent: var(--sc-plum);
}

.sc-cue-card.is-recording {
  border-left-color: var(--sc-brand);
  box-shadow: 0 2px 12px rgba(216, 41, 27, 0.08);
}

.sc-cue-card.is-focus {
  padding: 22px 24px;
}

.sc-cue-card.is-time-warn {
  border-color: var(--sc-amber);
  border-left-color: var(--sc-amber);
  box-shadow: 0 0 0 2px var(--sc-amber-soft);
}

.sc-cue-card.is-time-done {
  border-color: var(--sc-danger);
  border-left-color: var(--sc-danger);
  box-shadow: 0 0 0 2px var(--sc-danger-soft);
}

.sc-cue-meta {
  display: flex;
  align-items: center;
  justify-content: space-between;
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
  font-size: 0.75rem;
  font-weight: 700;
  border: 1px solid transparent;
  background: var(--sc-amber-soft);
  color: var(--sc-amber-ink);
}

.sc-mode-badge.sc-mode-ielts {
  background: var(--sc-blue-soft);
  color: var(--sc-blue-ink);
  border-color: var(--sc-blue-border);
}

.sc-mode-badge.sc-mode-lpdp {
  background: var(--sc-amber-soft);
  color: var(--sc-amber-ink);
  border-color: var(--sc-amber-border);
}

.sc-mode-badge.sc-mode-job {
  background: var(--sc-green-soft);
  color: var(--sc-green-ink);
  border-color: var(--sc-green-border);
}

.sc-mode-badge.sc-mode-default {
  background: var(--sc-plum-soft);
  color: var(--sc-plum-ink);
  border-color: var(--sc-plum-border);
}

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

.sc-cue-tag {
  font-size: 0.74rem;
  font-weight: 700;
  color: var(--sc-muted);
  text-transform: uppercase;
  letter-spacing: 0.06em;
  padding: 3px 9px;
  border-radius: 999px;
}

.sc-cue-tag-live {
  color: var(--sc-brand-deep);
  background: var(--sc-brand-soft);
}

.sc-cue-tag-warn {
  color: var(--sc-amber-ink);
  background: var(--sc-amber-soft);
}

.sc-cue-tag-done {
  color: var(--sc-danger);
  background: var(--sc-danger-soft);
}

.sc-cue-text {
  font-size: 1.16rem;
  font-weight: 600;
  line-height: 1.48;
  color: var(--sc-ink);
  letter-spacing: -0.015em;
  overflow-wrap: break-word;
  word-break: break-word;
  transition: font-size 0.2s ease;
}

.sc-cue-card.is-recording .sc-cue-text {
  font-size: 1.28rem;
  line-height: 1.44;
}

.sc-cue-card.is-focus .sc-cue-text {
  font-size: 1.34rem;
  line-height: 1.42;
}

.sc-cue-points {
  margin-top: 12px;
  padding: 10px 13px;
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
  margin-bottom: 7px;
}

.sc-cue-points-list {
  list-style: none;
  margin: 0;
  padding: 0;
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 6px 14px;
}

@media (max-width: 680px) {
  .sc-cue-points-list {
    grid-template-columns: 1fr;
  }
}

.sc-cue-point-item {
  position: relative;
  padding-left: 14px;
  font-size: 0.85rem;
  line-height: 1.42;
  color: var(--sc-ink);
  overflow-wrap: break-word;
}

.sc-cue-point-item::before {
  content: "";
  position: absolute;
  left: 0;
  top: 0.52em;
  width: 6px;
  height: 6px;
  border-radius: 999px;
  background: var(--sc-cue-accent, var(--sc-blue));
}

/* Status & Duration Progress */
.sc-status-shell {
  padding: 12px 16px;
  border-radius: 14px;
  border: 1px solid var(--sc-line);
  background: var(--sc-raised);
  box-shadow: var(--sc-card-shadow);
  margin-bottom: 12px;
  transition: border-color 0.2s ease, box-shadow 0.2s ease;
}

.sc-status-shell.is-time-warn {
  border-color: var(--sc-amber);
  box-shadow: 0 0 0 2px var(--sc-amber-soft);
}

.sc-status-shell.is-time-done {
  border-color: var(--sc-danger);
  box-shadow: 0 0 0 2px var(--sc-danger-soft);
}

/* Live Mic-Level Meter */
.sc-mic-meter {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 3px 9px;
  border-radius: 999px;
  border: 1px solid var(--sc-line);
  background: var(--sc-surface);
  font-size: 0.72rem;
  font-weight: 600;
  color: var(--sc-muted);
}

.sc-mic-meter.is-active {
  background: var(--sc-green-soft);
  border-color: var(--sc-green);
  color: var(--sc-green);
}

.sc-mic-meter.is-clip {
  background: var(--sc-amber-soft);
  border-color: var(--sc-amber);
  color: var(--sc-amber-ink);
}

.sc-mic-bars {
  display: inline-flex;
  align-items: flex-end;
  gap: 2px;
  height: 12px;
}

.sc-mic-bar {
  width: 3px;
  border-radius: 2px;
  background: var(--sc-line);
  transition: background-color 0.14s ease, opacity 0.14s ease;
}

.sc-mic-meter.is-quiet .sc-mic-bar.is-on {
  background: var(--sc-muted);
}

.sc-mic-meter.is-active .sc-mic-bar.is-on {
  background: var(--sc-green);
}

.sc-mic-meter.is-clip .sc-mic-bar.is-on {
  background: var(--sc-amber);
}

.sc-mic-label {
  line-height: 1;
}

.sc-status-top {
  display: flex;
  justify-content: space-between;
  align-items: center;
  flex-wrap: wrap;
  gap: 10px;
}

.sc-status-left {
  display: flex;
  align-items: center;
  gap: 12px;
  flex-wrap: wrap;
}

.sc-rec-badge {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  padding: 4px 10px;
  border-radius: 999px;
  font-size: 0.75rem;
  font-weight: 700;
  letter-spacing: 0.05em;
}

.sc-rec-badge.live {
  background: var(--sc-brand-soft);
  color: var(--sc-brand-deep);
  border: 1px solid var(--sc-brand);
}

.sc-rec-badge.idle {
  background: var(--sc-surface);
  color: var(--sc-muted);
  border: 1px solid var(--sc-line);
}

.sc-pulse-dot {
  width: 8px;
  height: 8px;
  border-radius: 999px;
  background: var(--sc-brand);
  animation: sc-pulse 1.3s ease-in-out infinite;
}

@keyframes sc-pulse {
  0%, 100% { opacity: 1; transform: scale(1); }
  50% { opacity: 0.35; transform: scale(0.82); }
}

.sc-timer-readout {
  font-size: 1.04rem;
  font-weight: 700;
  color: var(--sc-ink);
  transition: color 0.2s ease;
}

.sc-timer-readout.is-warn {
  color: var(--sc-amber-ink);
}

.sc-timer-readout.is-done {
  color: var(--sc-danger);
}

.sc-timer-target {
  color: var(--sc-muted);
  font-weight: 400;
}

.sc-target-alert {
  font-size: 0.78rem;
  font-weight: 700;
  color: var(--sc-amber-ink);
  background: var(--sc-amber-soft);
  padding: 3px 10px;
  border-radius: 999px;
}

.sc-target-alert.is-done {
  color: var(--sc-danger);
  background: var(--sc-danger-soft);
}

.sc-focus-pill {
  font-size: 0.75rem;
  font-weight: 700;
  color: var(--sc-blue);
  background: var(--sc-surface);
  border: 1px solid var(--sc-line);
  padding: 3px 10px;
  border-radius: 999px;
}

.sc-focus-shield {
  padding: 26px 22px;
  border-radius: 16px;
  border: 1px dashed var(--sc-line);
  background: var(--sc-raised);
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.sc-focus-shield-title {
  font-size: 1.0rem;
  font-weight: 700;
  color: var(--sc-ink);
}

.sc-focus-shield-sub {
  font-size: 0.88rem;
  line-height: 1.55;
  color: var(--sc-muted);
}

.sc-transcript-box.is-focus-box {
  border-style: dashed;
  background: var(--sc-surface);
}

.sc-status-right {
  display: flex;
  align-items: center;
  gap: 14px;
  font-size: 0.84rem;
  color: var(--sc-muted);
}

.sc-status-right strong {
  color: var(--sc-ink);
  font-weight: 700;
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
  transition: width 0.3s ease, background-color 0.25s ease;
}

/* Metrics HUD: 1 Full-Width Pace Card + 2 Split Cards */
.sc-metrics-stack {
  display: flex;
  flex-direction: column;
  gap: 12px;
}

.sc-metrics-pair {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 12px;
}

@media (max-width: 640px) {
  .sc-metrics-pair {
    grid-template-columns: 1fr;
  }
}

.sc-metric-card {
  padding: 16px 20px;
  border-radius: 16px;
  border: 1px solid var(--sc-line);
  background: var(--sc-raised);
  box-shadow: var(--sc-card-shadow);
  display: flex;
  flex-direction: column;
  justify-content: space-between;
  gap: 10px;
}

.sc-metric-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
}

.sc-metric-label {
  font-size: 0.78rem;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: var(--sc-muted);
}

.sc-metric-chip {
  font-size: 0.74rem;
  font-weight: 700;
  padding: 3px 10px;
  border-radius: 10px;
}

.sc-pace-row {
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 12px;
}

.sc-metric-value {
  font-size: 2.15rem;
  font-weight: 700;
  line-height: 1.08;
  letter-spacing: -0.03em;
}

.sc-metric-unit {
  font-size: 0.42em;
  font-weight: 600;
  color: var(--sc-muted);
  margin-left: 2px;
}

.sc-metric-sub {
  font-size: 0.82rem;
  color: var(--sc-muted);
  line-height: 1.4;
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
  transition: left 0.3s ease, background-color 0.25s ease;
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
}

.sc-filler-tag {
  font-size: 0.76rem;
  font-weight: 600;
  padding: 3px 8px;
  border-radius: 8px;
  background: var(--sc-amber-soft);
  color: var(--sc-amber-ink);
}

/* Transcript */
.sc-transcript-box {
  min-height: 170px;
  max-height: 300px;
  overflow-y: auto;
  padding: 18px 20px;
  border-radius: 16px;
  border: 1px solid var(--sc-line);
  background: var(--sc-raised);
  box-shadow: var(--sc-card-shadow);
  color: var(--sc-ink);
  font-size: 1.02rem;
  line-height: 1.75;
}

.sc-transcript-box mark {
  background: var(--sc-amber-soft) !important;
  color: var(--sc-amber-ink) !important;
  border-bottom: 2px solid var(--sc-amber);
  padding: 1px 5px !important;
  border-radius: 4px !important;
  font-weight: 600;
}

.sc-empty-state {
  display: flex;
  flex-direction: column;
  justify-content: center;
  gap: 6px;
  min-height: 120px;
  color: var(--sc-muted);
  font-size: 0.92rem;
  line-height: 1.55;
}

.sc-empty-title {
  font-weight: 600;
  color: var(--sc-ink);
  font-size: 0.96rem;
}

/* Feedback Cards */
.sc-feedback-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 12px;
}

@media (max-width: 760px) {
  .sc-feedback-grid {
    grid-template-columns: 1fr;
  }
}

.sc-fb-card {
  padding: 16px 18px;
  border-radius: 16px;
  border: 1px solid var(--sc-line);
  border-left-width: 4px;
  background: var(--sc-raised);
  box-shadow: var(--sc-card-shadow);
}

.sc-fb-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  margin-bottom: 6px;
}

.sc-fb-cat {
  font-size: 0.88rem;
  font-weight: 700;
  display: inline-flex;
  align-items: center;
  gap: 6px;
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

/* History Tab */
.sc-history-empty {
  padding: 28px 24px;
  border-radius: 16px;
  border: 1px solid var(--sc-line);
  background: var(--sc-raised);
  box-shadow: var(--sc-card-shadow);
  display: flex;
  flex-direction: column;
  gap: 6px;
}

.sc-history-kpis {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 12px;
  margin-bottom: 12px;
}

@media (max-width: 820px) {
  .sc-history-kpis {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
}

.sc-kpi-tile {
  padding: 15px 16px;
  border-radius: 16px;
  border: 1px solid var(--sc-line);
  background: var(--sc-raised);
  box-shadow: var(--sc-card-shadow);
}

.sc-kpi-label {
  font-size: 0.74rem;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  color: var(--sc-muted);
}

.sc-kpi-val {
  font-size: 1.65rem;
  font-weight: 700;
  color: var(--sc-ink);
  margin-top: 4px;
  line-height: 1.15;
}

.sc-kpi-note {
  font-size: 0.77rem;
  color: var(--sc-muted);
  margin-top: 4px;
}

.sc-chart-card,
.sc-inspector-card {
  padding: 18px 20px;
  border-radius: 16px;
  border: 1px solid var(--sc-line);
  background: var(--sc-raised);
  box-shadow: var(--sc-card-shadow);
}

.sc-chart-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  flex-wrap: wrap;
  gap: 10px;
  margin-bottom: 10px;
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
  margin: 10px 0 12px 0;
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

/* Fix Dataframe header wrapping & light/dark surface */
.sc-table-wrap {
  border: 1px solid var(--sc-line) !important;
  border-radius: 16px !important;
  overflow: hidden !important;
  background: var(--sc-raised) !important;
  box-shadow: var(--sc-card-shadow) !important;
}

.sc-table-wrap table th,
.sc-table-wrap table td {
  white-space: nowrap !important;
  font-variant-numeric: tabular-nums;
}

.sc-table-wrap table th {
  font-size: 0.78rem !important;
  font-weight: 700 !important;
  color: var(--sc-muted) !important;
  background: var(--sc-surface) !important;
}

.sc-copy-status {
  font-size: 0.82rem;
  color: var(--sc-green);
  min-height: 20px;
  display: flex;
  align-items: center;
}

.tabs > .tab-nav {
  border-bottom: 1px solid var(--sc-line) !important;
  gap: 6px !important;
  margin-bottom: 14px !important;
}

.tabs > .tab-nav > button {
  font-weight: 600 !important;
  padding: 9px 16px !important;
  border-radius: 12px 12px 0 0 !important;
  color: var(--sc-muted) !important;
}

.tabs > .tab-nav > button.selected {
  color: var(--sc-ink) !important;
  border-color: var(--sc-brand) !important;
}

.sc-compact-btn {
  min-width: 0 !important;
}

:focus-visible {
  outline: 2px solid var(--sc-brand-deep) !important;
  outline-offset: 2px !important;
}

@media (prefers-reduced-motion: reduce) {
  .sc-pulse-dot,
  .sc-progress-fill,
  .sc-gauge-marker,
  .sc-cue-card {
    animation: none !important;
    transition: none !important;
  }
}
"""
