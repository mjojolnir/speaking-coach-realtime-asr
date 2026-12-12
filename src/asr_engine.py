# To Run: python -m src.asr_engine

import os
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import queue
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
import sounddevice as sd
import torch  # Wajib sebelum faster_whisper agar DLL CUDA terbaca di Windows
from faster_whisper import WhisperModel


SAMPLE_RATE = 16000
BLOCK_DURATION = 0.1  # 100 ms per blok audio
BLOCK_SIZE = int(SAMPLE_RATE * BLOCK_DURATION)


@dataclass
class TranscriptEvent:
    text: str
    latency_ms: float
    audio_duration_s: float
    timestamp: float


@dataclass
class PauseEvent:
    duration_s: float
    timestamp: float


def list_input_devices() -> list[dict]:
    """Mengembalikan daftar mikrofon yang tersedia (untuk Mic Selector di UI)."""
    devices = []
    for idx, dev in enumerate(sd.query_devices()):
        if dev["max_input_channels"] > 0:
            devices.append({"id": idx, "name": dev["name"]})
    return devices


class RealtimeASREngine:
    def __init__(
        self,
        model_size: str = "small.en",
        device: str = "cuda",
        compute_type: str = "float16",
        rms_threshold: float = 0.012,
        silence_trigger_s: float = 0.6,
        long_pause_s: float = 1.5,
        max_chunk_s: float = 6.0,
        pre_roll_s: float = 0.3,
    ):
        self.model_size = model_size
        self.rms_threshold = rms_threshold
        self.silence_trigger_blocks = int(silence_trigger_s / BLOCK_DURATION)
        self.long_pause_s = long_pause_s
        self.max_chunk_blocks = int(max_chunk_s / BLOCK_DURATION)
        self.pre_roll_blocks = int(pre_roll_s / BLOCK_DURATION)

        print(f"[ASR] Loading faster-whisper '{model_size}' on {device} ({compute_type})...")
        t0 = time.perf_counter()
        self.model = WhisperModel(model_size, device=device, compute_type=compute_type)
        print(f"[ASR] Model ready in {time.perf_counter() - t0:.2f}s.")

        self._audio_queue: queue.Queue[np.ndarray] = queue.Queue()
        self._stop_event = threading.Event()
        self._stream: Optional[sd.InputStream] = None
        self._worker_thread: Optional[threading.Thread] = None
        self._last_words: list[str] = []
        self._latest_rms: float = 0.0

    @property
    def current_rms(self) -> float:
        """Read-only latest audio block RMS energy for live mic-level display."""
        return self._latest_rms

    def get_current_rms(self) -> float:
        """Return the latest audio block RMS energy (read-only)."""
        return self._latest_rms

    def _audio_callback(self, indata, frames, time_info, status):
        if status:
            print(f"[Audio Status] {status}", file=sys.stderr)
        self._audio_queue.put(indata[:, 0].copy())

    def _deduplicate_overlap(self, text: str) -> str:
        words = text.split()
        if not words or not self._last_words:
            self._last_words = words[-3:]
            return text

        max_k = min(3, len(self._last_words), len(words))
        overlap = 0
        for k in range(max_k, 0, -1):
            prev_tail = [w.lower().strip(".,!?") for w in self._last_words[-k:]]
            curr_head = [w.lower().strip(".,!?") for w in words[:k]]
            if prev_tail == curr_head:
                overlap = k
                break

        cleaned = " ".join(words[overlap:]).strip()
        if cleaned:
            self._last_words = cleaned.split()[-3:]
        return cleaned

    def _transcribe_chunk(
        self,
        audio_blocks: list[np.ndarray],
        on_transcript: Callable[[TranscriptEvent], None],
    ):
        audio = np.concatenate(audio_blocks).astype(np.float32)
        duration_s = len(audio) / SAMPLE_RATE
        if duration_s < 0.25:
            return

        t0 = time.perf_counter()
        segments, _ = self.model.transcribe(
            audio,
            language="en",
            beam_size=1,
            vad_filter=True,
            vad_parameters=dict(min_silence_duration_ms=400),
            condition_on_previous_text=False,
        )
        text = " ".join(seg.text.strip() for seg in segments).strip()
        latency_ms = (time.perf_counter() - t0) * 1000

        text = self._deduplicate_overlap(text)
        if text:
            on_transcript(
                TranscriptEvent(
                    text=text,
                    latency_ms=latency_ms,
                    audio_duration_s=duration_s,
                    timestamp=time.time(),
                )
            )

    def _process_loop(
        self,
        on_transcript: Callable[[TranscriptEvent], None],
        on_pause: Optional[Callable[[PauseEvent], None]] = None,
    ):
        pre_roll = deque(maxlen=self.pre_roll_blocks)
        speech_buffer: list[np.ndarray] = []
        in_speech = False
        has_started_speaking = False
        silence_blocks = 0
        pause_start_time: Optional[float] = None

        while not self._stop_event.is_set():
            try:
                block = self._audio_queue.get(timeout=0.2)
            except queue.Empty:
                continue

            rms = float(np.sqrt(np.mean(block ** 2)))
            self._latest_rms = rms
            is_voiced = rms >= self.rms_threshold

            if is_voiced:
                # Jika sebelumnya sedang hening panjang, catat durasi pause
                if pause_start_time is not None:
                    pause_dur = time.time() - pause_start_time
                    if pause_dur >= self.long_pause_s and on_pause:
                        on_pause(PauseEvent(duration_s=pause_dur, timestamp=time.time()))
                    pause_start_time = None

                if not in_speech:
                    speech_buffer.extend(pre_roll)
                    in_speech = True
                    has_started_speaking = True

                speech_buffer.append(block)
                silence_blocks = 0

                # Paksa flush jika user bicara terus tanpa jeda melewati batas max_chunk_s
                if len(speech_buffer) >= self.max_chunk_blocks:
                    self._transcribe_chunk(speech_buffer, on_transcript)
                    # Simpan 0,3 dtk terakhir sebagai overlap kecil agar konteks tidak putus
                    speech_buffer = speech_buffer[-self.pre_roll_blocks :]
            else:
                pre_roll.append(block)

                if in_speech:
                    speech_buffer.append(block)
                    silence_blocks += 1

                    if silence_blocks >= self.silence_trigger_blocks:
                        self._transcribe_chunk(speech_buffer, on_transcript)
                        speech_buffer = []
                        in_speech = False
                        silence_blocks = 0
                        pause_start_time = time.time()
                elif has_started_speaking and pause_start_time is None:
                    pause_start_time = time.time()

        # Flush sisa suara saat user klik Stop
        if speech_buffer:
            self._transcribe_chunk(speech_buffer, on_transcript)

    def start(
        self,
        on_transcript: Callable[[TranscriptEvent], None],
        on_pause: Optional[Callable[[PauseEvent], None]] = None,
        input_device: Optional[int] = None,
    ):
        self._stop_event.clear()
        self._last_words = []
        self._latest_rms = 0.0
        while not self._audio_queue.empty():
            self._audio_queue.get_nowait()

        self._stream = sd.InputStream(
            samplerate=SAMPLE_RATE,
            blocksize=BLOCK_SIZE,
            channels=1,
            dtype="float32",
            device=input_device,
            callback=self._audio_callback,
        )
        self._stream.start()
        self._worker_thread = threading.Thread(
            target=self._process_loop,
            args=(on_transcript, on_pause),
            daemon=True,
        )
        self._worker_thread.start()

    def stop(self):
        self._stop_event.set()
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None
        if self._worker_thread is not None:
            self._worker_thread.join(timeout=3.0)
            self._worker_thread = None
        self._latest_rms = 0.0


if __name__ == "__main__":
    engine = RealtimeASREngine(model_size="small.en")

    def handle_transcript(ev: TranscriptEvent):
        print(f"[{ev.latency_ms:5.0f} ms | {ev.audio_duration_s:4.1f}s] {ev.text}")

    def handle_pause(ev: PauseEvent):
        print(f"   ⏸️  [LONG PAUSE] {ev.duration_s:.2f}s")

    print("\n🎙️  Mulai bicara dalam Bahasa Inggris (tekan Ctrl+C untuk berhenti)...\n")
    engine.start(on_transcript=handle_transcript, on_pause=handle_pause)
    try:
        while True:
            time.sleep(0.2)
    except KeyboardInterrupt:
        print("\nStopping...")
        engine.stop()
        print("Stopped cleanly.")