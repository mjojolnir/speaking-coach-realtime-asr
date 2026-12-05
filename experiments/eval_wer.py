"""EXP-01 Offline WER, CER, Latency & Filler Evaluation Script.

Compares base.en vs small.en across Hard-Cut (2.0s PoC) vs Pause-Aware (MVP)
chunking strategies on static .wav test files (baseline, fast, noisy).

Usage:
    python experiments/eval_wer.py
    python experiments/eval_wer.py --self-test
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
import wave
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path

import jiwer
import numpy as np
import torch  # Wajib sebelum faster_whisper agar DLL CUDA terbaca di Windows
from faster_whisper import WhisperModel

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analyzer import detect_fillers
from src.asr_engine import BLOCK_SIZE, SAMPLE_RATE, RealtimeASREngine

SCRIPTS_PATH = ROOT / "experiments" / "scripts.json"
SAMPLES_DIR = ROOT / "experiments" / "samples"
RESULTS_JSON = ROOT / "experiments" / "results_summary.json"
RESULTS_MD = ROOT / "experiments" / "results_table.md"

NORM_TRANSFORM = jiwer.wer_standardize


@dataclass
class EvalResult:
    sample: str
    model_size: str
    strategy: str
    audio_duration_s: float
    chunk_count: int
    avg_latency_ms: float
    max_latency_ms: float
    rtf: float
    raw_wer: float
    norm_wer: float
    cer: float
    ref_fillers: dict[str, int]
    hyp_fillers: dict[str, int]
    hypothesis_text: str


def load_wav_float32(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        framerate = wf.getframerate()
        raw = wf.readframes(wf.getnframes())

    if sampwidth == 2:
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 4:
        data = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes in {path}")

    if channels > 1:
        data = data.reshape(-1, channels).mean(axis=1)

    if framerate != SAMPLE_RATE:
        ratio = SAMPLE_RATE / float(framerate)
        new_len = int(round(len(data) * ratio))
        old_idx = np.linspace(0, len(data) - 1, num=len(data))
        new_idx = np.linspace(0, len(data) - 1, num=new_len)
        data = np.interp(new_idx, old_idx, data).astype(np.float32)

    return data.astype(np.float32)


def transcribe_array(model: WhisperModel, audio: np.ndarray, min_silence_ms: int) -> tuple[str, float]:
    t0 = time.perf_counter()
    segments, _ = model.transcribe(
        audio,
        language="en",
        beam_size=1,
        vad_filter=True,
        vad_parameters=dict(min_silence_duration_ms=min_silence_ms),
        condition_on_previous_text=False,
    )
    text = " ".join(seg.text.strip() for seg in segments).strip()
    latency_ms = (time.perf_counter() - t0) * 1000.0
    return text, latency_ms


def run_hard_cut(model: WhisperModel, audio: np.ndarray, chunk_s: float = 2.0) -> tuple[str, list[float]]:
    step = int(SAMPLE_RATE * chunk_s)
    texts: list[str] = []
    latencies: list[float] = []
    for start in range(0, len(audio), step):
        chunk = audio[start : start + step]
        if len(chunk) < int(SAMPLE_RATE * 0.25):
            continue
        text, lat_ms = transcribe_array(model, chunk, min_silence_ms=500)
        latencies.append(lat_ms)
        if text:
            texts.append(text)
    return " ".join(texts).strip(), latencies


def run_pause_aware(
    model: WhisperModel,
    audio: np.ndarray,
    rms_threshold: float = 0.012,
    silence_trigger_blocks: int = 6,
    max_chunk_blocks: int = 60,
    pre_roll_blocks: int = 3,
) -> tuple[str, list[float]]:
    dedup_helper = object.__new__(RealtimeASREngine)
    dedup_helper._last_words = []

    pre_roll: deque[np.ndarray] = deque(maxlen=pre_roll_blocks)
    speech_buffer: list[np.ndarray] = []
    in_speech = False
    silence_blocks = 0
    texts: list[str] = []
    latencies: list[float] = []

    def flush_buffer(blocks: list[np.ndarray]) -> None:
        if not blocks:
            return
        chunk = np.concatenate(blocks).astype(np.float32)
        if len(chunk) / SAMPLE_RATE < 0.25:
            return
        text, lat_ms = transcribe_array(model, chunk, min_silence_ms=400)
        latencies.append(lat_ms)
        cleaned = dedup_helper._deduplicate_overlap(text)
        if cleaned:
            texts.append(cleaned)

    for start in range(0, len(audio), BLOCK_SIZE):
        block = audio[start : start + BLOCK_SIZE]
        if len(block) == 0:
            continue
        rms = float(np.sqrt(np.mean(block**2)))
        if rms >= rms_threshold:
            if not in_speech:
                speech_buffer.extend(pre_roll)
                in_speech = True
            speech_buffer.append(block)
            silence_blocks = 0
            if len(speech_buffer) >= max_chunk_blocks:
                flush_buffer(speech_buffer)
                speech_buffer = speech_buffer[-pre_roll_blocks:]
        else:
            pre_roll.append(block)
            if in_speech:
                speech_buffer.append(block)
                silence_blocks += 1
                if silence_blocks >= silence_trigger_blocks:
                    flush_buffer(speech_buffer)
                    speech_buffer = []
                    in_speech = False
                    silence_blocks = 0

    if speech_buffer:
        flush_buffer(speech_buffer)

    return " ".join(texts).strip(), latencies


def compute_metrics(
    sample_name: str,
    model_size: str,
    strategy: str,
    reference: str,
    hypothesis: str,
    audio_duration_s: float,
    latencies: list[float],
) -> EvalResult:
    hyp_safe = hypothesis if hypothesis.strip() else ""
    raw_wer = float(jiwer.wer(reference, hyp_safe))
    norm_wer = float(
        jiwer.wer(
            reference,
            hyp_safe,
            reference_transform=NORM_TRANSFORM,
            hypothesis_transform=NORM_TRANSFORM,
        )
    )
    cer = float(jiwer.cer(reference, hyp_safe))
    total_infer_s = sum(latencies) / 1000.0
    avg_lat = (sum(latencies) / len(latencies)) if latencies else 0.0
    max_lat = max(latencies) if latencies else 0.0
    rtf = (total_infer_s / audio_duration_s) if audio_duration_s > 0 else 0.0

    return EvalResult(
        sample=sample_name,
        model_size=model_size,
        strategy=strategy,
        audio_duration_s=round(audio_duration_s, 2),
        chunk_count=len(latencies),
        avg_latency_ms=round(avg_lat, 1),
        max_latency_ms=round(max_lat, 1),
        rtf=round(rtf, 3),
        raw_wer=round(raw_wer * 100.0, 2),
        norm_wer=round(norm_wer * 100.0, 2),
        cer=round(cer * 100.0, 2),
        ref_fillers=detect_fillers(reference),
        hyp_fillers=detect_fillers(hyp_safe),
        hypothesis_text=hyp_safe,
    )


def format_markdown_table(results: list[EvalResult]) -> str:
    lines = [
        "# EXP-01 Offline WER & Latency Benchmark Results",
        "",
        "| Sample | Model | Strategy | Duration (s) | Chunks | Avg Lat (ms) | Max Lat (ms) | RTF | Raw WER (%) | Norm WER (%) | CER (%) |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        lines.append(
            f"| {r.sample} | `{r.model_size}` | {r.strategy} | {r.audio_duration_s:.1f} | "
            f"{r.chunk_count} | {r.avg_latency_ms:.1f} | {r.max_latency_ms:.1f} | {r.rtf:.3f} | "
            f"{r.raw_wer:.2f}% | {r.norm_wer:.2f}% | {r.cer:.2f}% |"
        )
    lines.append("")
    return "\n".join(lines)


def run_self_test() -> None:
    print("Running EXP-01 pipeline self-test (synthetic temp WAV + small.en)...")
    with tempfile.TemporaryDirectory() as tmpdir:
        wav_path = Path(tmpdir) / "selftest.wav"
        t = np.linspace(0, 2.5, int(SAMPLE_RATE * 2.5), endpoint=False, dtype=np.float32)
        pcm16 = (0.03 * np.sin(2 * np.pi * 220 * t) * 32767.0).astype(np.int16)
        with wave.open(str(wav_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(SAMPLE_RATE)
            wf.writeframes(pcm16.tobytes())

        audio = load_wav_float32(wav_path)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        compute_type = "float16" if device == "cuda" else "int8"
        model = WhisperModel("small.en", device=device, compute_type=compute_type)
        hyp_hc, lat_hc = run_hard_cut(model, audio)
        hyp_pa, lat_pa = run_pause_aware(model, audio)
        res = [
            compute_metrics("selftest", "small.en", "hard_cut_2s", "hello world", hyp_hc, 2.5, lat_hc),
            compute_metrics("selftest", "small.en", "pause_aware", "hello world", hyp_pa, 2.5, lat_pa),
        ]
        table = format_markdown_table(res)
        assert "pause_aware" in table and "hard_cut_2s" in table
        del model
        if device == "cuda":
            torch.cuda.empty_cache()
    print("[PASS] EXP-01 self-test completed cleanly.")


def main() -> None:
    parser = argparse.ArgumentParser(description="EXP-01 Offline WER & Latency Evaluator")
    parser.add_argument("--samples-dir", type=Path, default=SAMPLES_DIR)
    parser.add_argument("--scripts-path", type=Path, default=SCRIPTS_PATH)
    parser.add_argument("--models", nargs="+", default=["base.en", "small.en"])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--compute-type", default="float16" if torch.cuda.is_available() else "int8")
    parser.add_argument("--self-test", action="store_true", help="Verify pipeline on a temporary WAV and exit")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    with open(args.scripts_path, "r", encoding="utf-8") as f:
        scripts = json.load(f)

    available_samples: list[tuple[str, Path, str]] = []
    for name, meta in scripts.items():
        wav_path = args.samples_dir / f"{name}.wav"
        if wav_path.exists():
            available_samples.append((name, wav_path, meta["reference_text"]))
        else:
            print(f"[SKIP] Missing {wav_path} (record via: python experiments/record_samples.py --sample {name})")

    if not available_samples:
        print("\nNo .wav files found. Record the 3 test files first:")
        print("  python experiments/record_samples.py --sample all")
        sys.exit(1)

    results: list[EvalResult] = []
    for model_size in args.models:
        print(f"\n[EXP-01] Loading '{model_size}' on {args.device} ({args.compute_type})...")
        model = WhisperModel(model_size, device=args.device, compute_type=args.compute_type)
        for sample_name, wav_path, reference in available_samples:
            audio = load_wav_float32(wav_path)
            duration_s = len(audio) / SAMPLE_RATE

            hyp_hc, lat_hc = run_hard_cut(model, audio)
            results.append(
                compute_metrics(sample_name, model_size, "hard_cut_2s", reference, hyp_hc, duration_s, lat_hc)
            )

            hyp_pa, lat_pa = run_pause_aware(model, audio)
            results.append(
                compute_metrics(sample_name, model_size, "pause_aware", reference, hyp_pa, duration_s, lat_pa)
            )
        del model
        if args.device == "cuda":
            torch.cuda.empty_cache()

    md_table = format_markdown_table(results)
    print("\n" + md_table)

    RESULTS_JSON.write_text(json.dumps([asdict(r) for r in results], indent=2), encoding="utf-8")
    RESULTS_MD.write_text(md_table, encoding="utf-8")
    print(f"Saved results to {RESULTS_JSON} and {RESULTS_MD}.")


if __name__ == "__main__":
    main()
