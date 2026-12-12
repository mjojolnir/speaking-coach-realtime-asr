"""Session History & Progress Inspector section (100% offline)."""

from __future__ import annotations

import html
from dataclasses import dataclass
from typing import Optional

import gradio as gr

from page.monitor import format_time, get_mode_badge_class
from src.analyzer import highlight_fillers_html

HISTORY_HEADERS = [
    "Timestamp",
    "Mode",
    "Durasi (s)",
    "WPM",
    "Fillers",
    "Pauses",
    "Latency (ms)",
]


def get_recent_sessions(sessions: list[dict], limit: int = 20) -> list[dict]:
    return list(reversed(sessions[-limit:])) if sessions else []


def get_history_rows(sessions: list[dict], limit: int = 20) -> list[list]:
    return [
        [
            s.get("timestamp", "-"),
            s.get("mode", "-"),
            s.get("elapsed_seconds", 0),
            s.get("wpm", 0),
            s.get("total_fillers", 0),
            s.get("pause_count", 0),
            s.get("avg_latency_ms", 0),
        ]
        for s in get_recent_sessions(sessions, limit=limit)
    ]


def _render_trend_svg(sessions: list[dict], max_points: int = 12) -> str:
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
                f'stroke="var(--sc-line)" stroke-dasharray="3 4" stroke-width="1" />'
                f'<text x="{pad_l - 8}" y="{gy + 3.5:.1f}" text-anchor="end" font-size="10" '
                f'fill="var(--sc-muted)" class="sc-mono">{tick}</text>'
            )

    bar_w = min(22.0, max(8.0, (plot_w / max(n, 2)) * 0.34))
    bars, nodes, x_labels = [], [], []
    for idx, (x, wv, fv, s) in enumerate(zip(xs, wpm_vals, filler_vals, recent)):
        ts = html.escape(str(s.get("timestamp", "")))
        if fv > 0:
            bh = (fv / max_fillers) * (plot_h * 0.40)
            bars.append(
                f'<rect x="{x - bar_w / 2:.1f}" y="{pad_t + plot_h - bh:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" '
                f'rx="3" fill="var(--sc-amber)" opacity="0.38"><title>{ts} — Fillers: {fv}</title></rect>'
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

    return f"""
    <svg viewBox="0 0 {width} {height}" width="100%" style="display:block; max-height:190px; overflow:visible;" role="img" aria-label="WPM and Fillers trend chart">
      <rect x="{pad_l}" y="{ideal_top:.1f}" width="{plot_w}" height="{ideal_h:.1f}" fill="var(--sc-green-soft)" rx="4" />
      <text x="{width - pad_r - 4}" y="{ideal_top + 11:.1f}" text-anchor="end" font-size="9.5" font-weight="600" fill="var(--sc-green)">Ideal 120–150 WPM</text>
      {"".join(grid)}
      {"".join(bars)}
      {polyline}
      {"".join(nodes)}
      {"".join(x_labels)}
    </svg>
    """


def render_history_overview_html(sessions: list[dict]) -> str:
    total = len(sessions)
    if total == 0:
        return ""

    wpms = [float(s.get("wpm", 0) or 0) for s in sessions]
    fillers = [int(s.get("total_fillers", 0) or 0) for s in sessions]
    avg_wpm = sum(wpms) / total
    avg_fillers = sum(fillers) / total
    ideal_pct = (sum(1 for w in wpms if 120 <= w <= 150) / total) * 100.0
    wpm_note = "Masuk zona ideal" if 120 <= avg_wpm <= 150 else "Target ideal 120–150 WPM"

    return f"""
    <div>
      <div class="sc-history-kpis">
        <div class="sc-kpi-tile">
          <div class="sc-kpi-label">Total Sessions</div>
          <div class="sc-kpi-val sc-mono">{total}</div>
          <div class="sc-kpi-note">Tersimpan lokal</div>
        </div>
        <div class="sc-kpi-tile">
          <div class="sc-kpi-label">Average Pace</div>
          <div class="sc-kpi-val sc-mono">{avg_wpm:.1f} <span style="font-size:0.46em; color:var(--sc-muted);">WPM</span></div>
          <div class="sc-kpi-note">{wpm_note}</div>
        </div>
        <div class="sc-kpi-tile">
          <div class="sc-kpi-label">Avg Fillers / Sesi</div>
          <div class="sc-kpi-val sc-mono">{avg_fillers:.1f}</div>
          <div class="sc-kpi-note">7 lexical fillers</div>
        </div>
        <div class="sc-kpi-tile">
          <div class="sc-kpi-label">Ideal Pace Rate</div>
          <div class="sc-kpi-val sc-mono">{ideal_pct:.0f}%</div>
          <div class="sc-kpi-note">Sesi 120–150 WPM</div>
        </div>
      </div>

      <div class="sc-chart-card">
        <div class="sc-chart-header">
          <div>
            <div class="sc-section-title">Progress Trend (12 Sesi Terakhir)</div>
            <div class="sc-section-hint">Arahkan kursor ke titik/batang untuk detail sesi</div>
          </div>
          <div class="sc-chart-legend">
            <span class="sc-legend-item"><span class="sc-legend-swatch" style="background:var(--sc-blue);"></span>WPM</span>
            <span class="sc-legend-item"><span class="sc-legend-swatch" style="background:var(--sc-green);"></span>Zona 120–150</span>
            <span class="sc-legend-item"><span class="sc-legend-swatch" style="background:var(--sc-amber);"></span>Fillers</span>
          </div>
        </div>
        {_render_trend_svg(sessions)}
      </div>
    </div>
    """


def render_session_inspector_html(session: Optional[dict]) -> str:
    if not session:
        return (
            '<div class="sc-inspector-card" style="color:var(--sc-muted); font-size:0.90rem;">'
            'Klik salah satu baris di tabel untuk membaca ulang prompt dan transkrip.'
            '</div>'
        )

    filler_counts = session.get("filler_counts") or {}
    filler_pills = (
        '<div class="sc-filler-pills" style="margin-bottom:12px;">'
        + "".join(
            f'<span class="sc-filler-tag sc-mono">{html.escape(str(k))} &times;{int(v)}</span>'
            for k, v in sorted(filler_counts.items(), key=lambda x: x[1], reverse=True)
        )
        + "</div>"
        if filler_counts
        else ""
    )

    transcript = str(session.get("full_transcript", "") or "")
    highlighted = (
        highlight_fillers_html(html.escape(transcript))
        if transcript.strip()
        else '<span style="color:var(--sc-muted);">Transkrip kosong.</span>'
    )

    mode_text = str(session.get("mode", "Practice"))
    mode_cls = get_mode_badge_class(mode_text)

    return f"""
    <div class="sc-inspector-card">
      <div class="sc-cue-meta">
        <span class="sc-mode-badge {mode_cls}">{html.escape(mode_text)}</span>
        <span class="sc-cue-tag sc-mono">{html.escape(str(session.get('timestamp', '-')))}</span>
      </div>
      <div class="sc-cue-text" style="font-size:1.0rem; margin-bottom:4px;">{html.escape(str(session.get('prompt', '-') or '-'))}</div>

      <div class="sc-inspector-meta sc-mono">
        <span class="sc-mini-stat">Durasi: <strong>{format_time(float(session.get('elapsed_seconds', 0) or 0))}</strong></span>
        <span class="sc-mini-stat">Pace: <strong>{float(session.get('wpm', 0) or 0):.1f} WPM ({html.escape(str(session.get('wpm_status', '-')))})</strong></span>
        <span class="sc-mini-stat">Words: <strong>{int(session.get('total_words', 0) or 0)}</strong></span>
        <span class="sc-mini-stat">Fillers: <strong>{int(session.get('total_fillers', 0) or 0)}</strong></span>
        <span class="sc-mini-stat">Long Pauses: <strong>{int(session.get('pause_count', 0) or 0)}</strong></span>
        <span class="sc-mini-stat">Latency: <strong>{float(session.get('avg_latency_ms', 0) or 0):.0f} ms</strong></span>
      </div>

      {filler_pills}

      <div class="sc-transcript-box" style="min-height:110px; max-height:240px;">{highlighted}</div>
    </div>
    """


@dataclass
class HistorySection:
    empty_state_group: gr.Column
    content_group: gr.Column
    overview_html: gr.HTML
    history_df: gr.Dataframe
    refresh_history_btn: gr.Button
    inspector_html: gr.HTML


def build_history_section(initial_sessions: list[dict]) -> HistorySection:
    has_sessions = bool(initial_sessions)
    recent = get_recent_sessions(initial_sessions)

    with gr.Column(visible=not has_sessions) as empty_state_group:
        gr.HTML(
            '<div class="sc-history-empty">'
            '<div class="sc-section-title" style="font-size:1.05rem;">Belum ada riwayat latihan</div>'
            '<div style="color:var(--sc-muted); font-size:0.92rem; line-height:1.55;">'
            'Selesaikan satu sesi di tab <strong>Practice Studio</strong> lalu klik <strong>Stop &amp; Review</strong>. '
            'Grafik tren WPM, daftar sesi, dan transkrip lengkap akan muncul di sini.'
            '</div>'
            '</div>'
        )

    with gr.Column(visible=has_sessions) as content_group:
        overview_html = gr.HTML(value=render_history_overview_html(initial_sessions))

        with gr.Row(equal_height=False):
            with gr.Column(scale=7):
                gr.HTML(
                    '<div class="sc-section-title-row" style="margin-top:8px;">'
                    '<span class="sc-section-title">Riwayat Sesi Lokal (20 Terakhir)</span>'
                    '<span class="sc-section-hint">Klik baris untuk inspeksi transkrip</span>'
                    '</div>'
                )
                history_df = gr.Dataframe(
                    headers=HISTORY_HEADERS,
                    value=get_history_rows(initial_sessions),
                    interactive=False,
                    show_row_numbers=False,
                    wrap=False,
                    elem_classes=["sc-table-wrap"],
                )

            with gr.Column(scale=5):
                with gr.Row():
                    gr.HTML(
                        '<div class="sc-section-title-row" style="margin-top:8px;">'
                        '<span class="sc-section-title">Session Inspector</span>'
                        '</div>'
                    )
                    refresh_history_btn = gr.Button(
                        "Refresh",
                        variant="secondary",
                        size="sm",
                        scale=0,
                        elem_classes=["sc-compact-btn"],
                    )
                inspector_html = gr.HTML(value=render_session_inspector_html(recent[0] if recent else None))

    return HistorySection(
        empty_state_group=empty_state_group,
        content_group=content_group,
        overview_html=overview_html,
        history_df=history_df,
        refresh_history_btn=refresh_history_btn,
        inspector_html=inspector_html,
    )
