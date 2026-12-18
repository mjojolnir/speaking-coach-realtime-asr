"""Top-level Gradio page assembler wiring all sections under page/."""

from __future__ import annotations

from typing import Optional

import gradio as gr

from page.controller import CoachController
from page.feedback import build_feedback_section
from page.header import build_header_section
from page.history import build_history_section
from page.monitor import build_monitor_section, build_transcript_section, render_prompt_card_html
from page.setup import (
    build_setup_section,
    get_cue_points,
    get_mic_choices,
    load_prompts,
    pick_random_prompt,
    resolve_active_prompt,
)
from page.theme import CUSTOM_CSS, build_theme


def build_app(controller: Optional[CoachController] = None) -> gr.Blocks:
    prompts_map = load_prompts()
    initial_mode = next(iter(prompts_map))
    initial_prompts = prompts_map[initial_mode]
    initial_prompt = initial_prompts[0] if initial_prompts else ""

    ctrl = controller if controller is not None else CoachController()
    initial_sessions = ctrl.load_all_sessions()

    with gr.Blocks(title="Parla | Your private studio for fluency") as demo:
        build_header_section()

        with gr.Tabs():
            with gr.Tab("Practice Studio"):
                with gr.Row(equal_height=False, elem_classes=["sc-studio-row"]):
                    with gr.Column(scale=4, min_width=320, elem_classes=["sc-setup-col"]):
                        setup = build_setup_section(prompts_map, initial_mode, initial_prompts)
                    with gr.Column(scale=8, min_width=460, elem_classes=["sc-monitor-col"]):
                        monitor = build_monitor_section(
                            initial_mode=initial_mode,
                            initial_prompt=initial_prompt,
                            initial_summary=ctrl.analyzer.get_summary(),
                            initial_cue_points=get_cue_points(initial_mode, initial_prompt),
                        )
                transcript = build_transcript_section()
                feedback = build_feedback_section()

            with gr.Tab("Session History"):
                history = build_history_section(initial_sessions)

        timer = gr.Timer(value=0.5, active=False)

        def on_mode_change(selected_mode: str, custom_prompt: str, show_cue_points: bool):
            items = prompts_map.get(selected_mode, [])
            first = items[0] if items else ""
            active = resolve_active_prompt(first, custom_prompt)
            return (
                gr.update(choices=items, value=first),
                render_prompt_card_html(
                    selected_mode,
                    active,
                    ctrl.is_recording,
                    cue_points=get_cue_points(selected_mode, active),
                    show_cue_points=bool(show_cue_points),
                ),
            )

        def on_prompt_preview(selected_mode: str, selected_prompt: str, custom_prompt: str, show_cue_points: bool):
            active = resolve_active_prompt(selected_prompt, custom_prompt)
            return render_prompt_card_html(
                selected_mode,
                active,
                ctrl.is_recording,
                cue_points=get_cue_points(selected_mode, active),
                show_cue_points=bool(show_cue_points),
            )

        def on_shuffle_prompt(selected_mode: str, current_prompt: str, show_cue_points: bool):
            new_prompt = pick_random_prompt(prompts_map, selected_mode, current_prompt)
            return (
                gr.update(value=new_prompt),
                "",
                render_prompt_card_html(
                    selected_mode,
                    new_prompt,
                    ctrl.is_recording,
                    cue_points=get_cue_points(selected_mode, new_prompt),
                    show_cue_points=bool(show_cue_points),
                ),
            )

        def on_refresh_mics(current_mic: int):
            choices = get_mic_choices()
            keep = current_mic if current_mic in {v for _, v in choices} else -1
            return gr.update(choices=choices, value=keep)

        def on_history_row_select(evt: gr.SelectData):
            row_idx = evt.index[0] if isinstance(evt.index, (list, tuple)) else int(evt.index)
            return ctrl.inspect_session(row_idx)

        setup.mode_dd.change(
            on_mode_change,
            [setup.mode_dd, setup.custom_prompt_tb, setup.show_cue_points_cb],
            [setup.prompt_dd, monitor.prompt_card_html],
        )
        setup.prompt_dd.change(
            on_prompt_preview,
            [setup.mode_dd, setup.prompt_dd, setup.custom_prompt_tb, setup.show_cue_points_cb],
            [monitor.prompt_card_html],
        )
        setup.custom_prompt_tb.input(
            on_prompt_preview,
            [setup.mode_dd, setup.prompt_dd, setup.custom_prompt_tb, setup.show_cue_points_cb],
            [monitor.prompt_card_html],
        )
        setup.shuffle_btn.click(
            on_shuffle_prompt,
            [setup.mode_dd, setup.prompt_dd, setup.show_cue_points_cb],
            [setup.prompt_dd, setup.custom_prompt_tb, monitor.prompt_card_html],
        )
        setup.refresh_mic_btn.click(on_refresh_mics, [setup.mic_dd], [setup.mic_dd])

        setup.start_btn.click(
            ctrl.start,
            [
                setup.mode_dd,
                setup.prompt_dd,
                setup.custom_prompt_tb,
                setup.duration_dd,
                setup.mic_dd,
                setup.focus_mode_cb,
                setup.auto_stop_cb,
                setup.timer_chime_cb,
                setup.show_cue_points_cb,
            ],
            [
                monitor.metrics_html,
                transcript.transcript_html,
                feedback.feedback_html,
                monitor.prompt_card_html,
                transcript.raw_transcript_tb,
                transcript.copy_status_html,
                transcript.copy_btn,
                transcript.export_md_btn,
                transcript.export_txt_btn,
                timer,
                setup.start_btn,
                setup.stop_btn,
            ],
        )

        stop_and_poll_outputs = [
            monitor.metrics_html,
            transcript.transcript_html,
            feedback.feedback_html,
            history.history_df,
            monitor.prompt_card_html,
            transcript.raw_transcript_tb,
            transcript.copy_btn,
            transcript.export_md_btn,
            transcript.export_txt_btn,
            history.empty_state_group,
            history.content_group,
            history.overview_html,
            history.inspector_html,
            timer,
            setup.start_btn,
            setup.stop_btn,
        ]
        timer.tick(ctrl.poll, outputs=stop_and_poll_outputs)
        setup.stop_btn.click(ctrl.stop, outputs=stop_and_poll_outputs)

        option_inputs = [
            setup.focus_mode_cb,
            setup.auto_stop_cb,
            setup.timer_chime_cb,
            setup.show_cue_points_cb,
            setup.mode_dd,
            setup.prompt_dd,
            setup.custom_prompt_tb,
        ]
        option_outputs = [monitor.metrics_html, transcript.transcript_html, monitor.prompt_card_html]
        setup.show_cue_points_cb.change(ctrl.update_options, option_inputs, option_outputs)
        setup.focus_mode_cb.change(ctrl.update_options, option_inputs, option_outputs)
        setup.auto_stop_cb.change(ctrl.update_options, option_inputs, option_outputs)
        setup.timer_chime_cb.change(ctrl.update_options, option_inputs, option_outputs)

        transcript.copy_btn.click(
            fn=None,
            inputs=[transcript.raw_transcript_tb],
            outputs=[transcript.copy_status_html],
            js="""(text) => {
              if (!text || !text.trim()) {
                return '<div class="sc-copy-status" style="color:var(--sc-muted);">Belum ada transkrip untuk disalin.</div>';
              }
              if (navigator.clipboard && navigator.clipboard.writeText) {
                navigator.clipboard.writeText(text).catch(() => {});
              }
              return '<div class="sc-copy-status">Transkrip berhasil disalin ke clipboard.</div>';
            }""",
        )

        history.history_df.select(on_history_row_select, outputs=[history.inspector_html])
        history.refresh_history_btn.click(
            ctrl.refresh_history,
            outputs=[
                history.empty_state_group,
                history.content_group,
                history.overview_html,
                history.history_df,
                history.inspector_html,
            ],
        )

    return demo


__all__ = ["CUSTOM_CSS", "CoachController", "build_app", "build_theme"]
