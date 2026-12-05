"""EXP-01 Voice Sample Recorder Helper (16 kHz Mono 16-bit PCM WAV).

Usage:
    python experiments/record_samples.py --sample all
    python experiments/record_samples.py --sample baseline --device 0
"""

from __future__ import annotations

import argparse
import json
import queue
import sys
import wave
from pathlib import Path

import numpy as np
import sounddevice as sd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.asr_engine import SAMPLE_RATE, list_input_devices

SCRIPTS_PATH = ROOT / "experiments" / "scripts.json"
SAMPLES_DIR = ROOT / "experiments" / "samples"


def load_scripts(path: Path = SCRIPTS_PATH) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def record_one_wav(
    out_path: Path,
    label: str,
    instructions: str,
    reference_text: str,
    device: int | None = None,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    audio_q: queue.Queue[np.ndarray] = queue.Queue()

    def callback(indata, frames, time_info, status):
        if status:
            print(f"[Audio Status] {status}", file=sys.stderr)
        audio_q.put(indata.copy())

    print("\n" + "=" * 72)
    print(f"SAMPLE: {label}")
    print(f"GUIDE : {instructions}")
    print("-" * 72)
    print(f"READ THIS ALOUD:\n\n{reference_text}\n")
    print("=" * 72)
    input("Press ENTER when ready to start recording...")

    chunks: list[np.ndarray] = []
    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32",
        device=device,
        callback=callback,
    ):
        print("🔴 Recording... Press ENTER to stop.")
        input()
        while not audio_q.empty():
            chunks.append(audio_q.get_nowait())

    if not chunks:
        print(f"[WARN] No audio captured for {out_path.name}.")
        return

    audio_f32 = np.concatenate(chunks, axis=0).flatten()
    duration_s = len(audio_f32) / SAMPLE_RATE
    rms = float(np.sqrt(np.mean(audio_f32**2)))
    peak = float(np.max(np.abs(audio_f32)))

    pcm16 = np.clip(audio_f32, -1.0, 1.0)
    pcm16 = (pcm16 * 32767.0).astype(np.int16)

    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm16.tobytes())

    print(
        f"✅ Saved {out_path} | duration={duration_s:.1f}s | "
        f"avg_rms={rms:.4f} (engine threshold=0.012) | peak={peak:.3f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Record 16 kHz mono .wav files for EXP-01.")
    parser.add_argument(
        "--sample",
        default="all",
        choices=["baseline", "fast", "noisy", "all"],
        help="Which sample script to record",
    )
    parser.add_argument("--device", type=int, default=None, help="Optional input device ID")
    parser.add_argument("--list-devices", action="store_true", help="List available microphones and exit")
    args = parser.parse_args()

    if args.list_devices:
        for dev in list_input_devices():
            print(f"[{dev['id']}] {dev['name']}")
        return

    scripts = load_scripts()
    targets = ["baseline", "fast", "noisy"] if args.sample == "all" else [args.sample]
    for name in targets:
        meta = scripts[name]
        record_one_wav(
            out_path=SAMPLES_DIR / f"{name}.wav",
            label=meta["label"],
            instructions=meta["instructions"],
            reference_text=meta["reference_text"],
            device=args.device,
        )


if __name__ == "__main__":
    main()
