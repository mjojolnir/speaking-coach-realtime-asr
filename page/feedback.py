"""Post-Session Actionable Feedback section."""

from __future__ import annotations

import html
from dataclasses import dataclass

import gradio as gr

_LEVEL_STYLE = {
    "good": ("var(--sc-green)", "var(--sc-green-soft)", "Ideal"),
    "warning": ("var(--sc-amber-ink)", "var(--sc-amber-soft)", "Perhatian"),
    "alert": ("var(--sc-danger)", "var(--sc-danger-soft)", "Fokus Perbaikan"),
}


def render_feedback_html(feedback_items: list[dict]) -> str:
    if not feedback_items:
        return (
            '<div style="color:var(--sc-muted); padding:16px 18px; border-radius:16px; '
            'border:1px dashed var(--sc-line); background:var(--sc-raised); '
            'font-size:0.90rem; line-height:1.55;">'
            'Selesaikan sesi bicara lalu klik <strong style="color:var(--sc-ink);">Stop &amp; Review</strong> '
            'untuk melihat diagnosis dan saran perbaikan.'
            '</div>'
        )

    cards = []
    for item in feedback_items:
        level = item.get("level", "warning")
        accent, badge_bg, badge_label = _LEVEL_STYLE.get(level, ("var(--sc-muted)", "var(--sc-surface)", "Info"))
        cards.append(
            f"""
            <div class="sc-fb-card" style="border-left-color:{accent};">
              <div class="sc-fb-head">
                <span class="sc-fb-cat" style="color:{accent};">{html.escape(item.get('category', 'Feedback'))}</span>
                <span class="sc-fb-badge" style="color:{accent}; background:{badge_bg};">{badge_label}</span>
              </div>
              <div class="sc-fb-msg">{html.escape(item.get('message', ''))}</div>
            </div>
            """
        )
    return f'<div class="sc-feedback-grid">{"".join(cards)}</div>'


@dataclass
class FeedbackSection:
    feedback_html: gr.HTML


def build_feedback_section() -> FeedbackSection:
    gr.HTML(
        '<div class="sc-section-title-row" style="margin-top:8px;">'
        '<span class="sc-section-title">Post-Session Actionable Feedback</span>'
        '<span class="sc-section-hint">Diagnosis otomatis berbasis threshold</span>'
        '</div>'
    )
    return FeedbackSection(feedback_html=gr.HTML(value=render_feedback_html([])))
