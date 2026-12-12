"""Left-column Session Setup & Controls section."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

import gradio as gr

from src.asr_engine import list_input_devices

PROMPTS_PATH = Path("data/prompts.json")

DURATION_CHOICES: list[tuple[str, int]] = [
    ("1 Menit (60s)", 60),
    ("1,5 Menit (90s)", 90),
    ("2 Menit (120s)", 120),
    ("3 Menit (180s)", 180),
]


def load_prompts(path: Path = PROMPTS_PATH) -> dict[str, list[str]]:
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
            if isinstance(data, dict) and data:
                return data
    return {"General Practice": ["Tell me about yourself and your goals."]}


def get_mic_choices() -> list[tuple[str, int]]:
    choices: list[tuple[str, int]] = [("Default System Microphone", -1)]
    try:
        for dev in list_input_devices():
            choices.append((f"[{dev['id']}] {dev['name']}", dev["id"]))
    except Exception:
        # Keep default fallback usable in headless or no-audio environments
        pass
    return choices


def pick_random_prompt(prompts_map: dict[str, list[str]], mode: str, current_prompt: str = "") -> str:
    items = prompts_map.get(mode, [])
    if len(items) <= 1:
        return items[0] if items else current_prompt
    return random.choice([p for p in items if p != current_prompt] or items)


def resolve_active_prompt(selected_prompt: str, custom_prompt: str) -> str:
    return custom_prompt.strip() if custom_prompt and custom_prompt.strip() else (selected_prompt or "").strip()


@dataclass
class SetupSection:
    mode_dd: gr.Dropdown
    prompt_dd: gr.Dropdown
    shuffle_btn: gr.Button
    custom_prompt_tb: gr.Textbox
    duration_dd: gr.Dropdown
    mic_dd: gr.Dropdown
    refresh_mic_btn: gr.Button
    focus_mode_cb: gr.Checkbox
    auto_stop_cb: gr.Checkbox
    timer_chime_cb: gr.Checkbox
    start_btn: gr.Button
    stop_btn: gr.Button


def build_setup_section(
    prompts_map: dict[str, list[str]],
    initial_mode: str,
    initial_prompts: list[str],
) -> SetupSection:
    with gr.Column(elem_classes=["sc-panel"]):
        gr.HTML('<div class="sc-section-title" style="margin-bottom:2px;">Session Setup</div>')

        mode_dd = gr.Dropdown(
            choices=list(prompts_map.keys()),
            value=initial_mode,
            label="Mode Latihan",
            container=False,
        )
        prompt_dd = gr.Dropdown(
            choices=initial_prompts,
            value=initial_prompts[0] if initial_prompts else "",
            label="Pertanyaan Latihan (Prompt)",
            container=False,
        )
        custom_prompt_tb = gr.Textbox(
            label="Custom Prompt (Opsional)",
            placeholder="Ketik pertanyaan kustom di sini...",
            lines=2,
            container=False,
        )
        duration_dd = gr.Dropdown(
            choices=DURATION_CHOICES,
            value=120,
            label="Durasi Target",
            container=False,
        )
        mic_dd = gr.Dropdown(
            choices=get_mic_choices(),
            value=-1,
            label="Input Mikrofon",
            container=False,
        )

        with gr.Row():
            shuffle_btn = gr.Button("Shuffle Prompt", variant="secondary", size="sm", elem_classes=["sc-compact-btn"])
            refresh_mic_btn = gr.Button("Refresh Mic", variant="secondary", size="sm", elem_classes=["sc-compact-btn"])

        with gr.Column(elem_classes=["sc-options-card"]):
            gr.HTML('<div class="sc-options-title">Practice Options</div>')
            focus_mode_cb = gr.Checkbox(
                label="Focus / Exam Mode",
                value=False,
                info="Sembunyikan metrik & transkrip saat merekam",
                container=False,
                elem_classes=["sc-option-check"],
            )
            auto_stop_cb = gr.Checkbox(
                label="Auto-stop",
                value=False,
                info="Otomatis berhenti & tampilkan feedback saat durasi target habis",
                container=False,
                elem_classes=["sc-option-check"],
            )
            timer_chime_cb = gr.Checkbox(
                label="Timer Chime (Nada Pengingat)",
                value=True,
                info="Bunyi nada lembut saat sisa 15 detik & saat waktu habis",
                container=False,
                elem_classes=["sc-option-check"],
            )

        with gr.Row():
            start_btn = gr.Button("Start Practice", variant="primary", size="lg")
            stop_btn = gr.Button("Stop & Review", variant="stop", size="lg", interactive=False)

    return SetupSection(
        mode_dd=mode_dd,
        prompt_dd=prompt_dd,
        shuffle_btn=shuffle_btn,
        custom_prompt_tb=custom_prompt_tb,
        duration_dd=duration_dd,
        mic_dd=mic_dd,
        refresh_mic_btn=refresh_mic_btn,
        focus_mode_cb=focus_mode_cb,
        auto_stop_cb=auto_stop_cb,
        timer_chime_cb=timer_chime_cb,
        start_btn=start_btn,
        stop_btn=stop_btn,
    )
