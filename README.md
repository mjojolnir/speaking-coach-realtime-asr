# Local Real-Time English Speaking Coach (`speaking-coach-realtime-asr`)

100% offline, real-time English fluency coach powered by `faster-whisper` (`small.en` on CUDA `float16`), pause-aware RMS/VAD chunking, and a local Gradio dashboard—built for **IELTS Speaking Part 2**, **LPDP Scholarship Interviews**, and **English Job Interviews** with **zero cloud APIs**.

## Key Features
- **100% Offline Real-Time ASR (`src/asr_engine.py`)**: 16 kHz mono capture (`sounddevice`), `0.3s` pre-roll buffer, `0.6s` silence trigger, `6.0s` max chunk cap, and `_deduplicate_overlap()` to prevent clipped words or duplicated boundary phrases.
- **Objective Fluency Metrics (`src/analyzer.py`)**:
  - **Speaking Pace (WPM)** with a 3-second initial floor and `120–150 WPM` ideal target band.
  - **7 High-Precision Lexical Fillers** (`actually`, `basically`, `literally`, `you know`, `i mean`, `sort of`, `kind of`) highlighted live in the transcript.
  - **Hesitation Counter**: VAD long-pause detection ($\ge 1.5\text{s}$).
- **Rule-Based Diagnostic Feedback & Local History (`src/feedback.py`)**: Threshold-based actionable cards + session-over-session progress comparison saved locally to `data/sessions.json` (gitignored).
- **Curated Practice Modes (`data/prompts.json`)**: 15 prompts across 3 modes + custom prompt input + microphone selector.

## Repository Structure

| Path | Purpose |
|---|---|
| `app.py` | Local Gradio dashboard (`http://127.0.0.1:7860`) & `CoachController` |
| `src/asr_engine.py` | `RealtimeASREngine`, pause-aware chunking, overlap dedup, mic enumerator |
| `src/analyzer.py` | `FluencyAnalyzer`, `SessionSummary`, `LEXICAL_FILLERS`, HTML highlighter |
| `src/feedback.py` | Rule-based feedback generator & `data/sessions.json` persistence |
| `data/prompts.json` | 15 practice prompts (5 IELTS, 5 LPDP, 5 Job Interview) |
| `poc/stream.py` | Archived Phase 1 PoC (hard-cut `2.0s` streaming baseline) |
| `experiments/` | `qa_stress_test.py` (`QA-01`), `record_samples.py`, `eval_wer.py`, `scripts.json` (`EXP-01`) |
| `docs/` | `handover_agent_context.md`, `handover.html`, `user_testing_protocol.md`, `technical_report_draft.md`, `slide_deck_outline.md`, `ai_usage_log.md` |

## Setup & How to Run

### Linux / macOS
```bash
# Ensure PortAudio is installed (Ubuntu/Debian)
# sudo apt install -y libportaudio2
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

### Windows (Git Bash)
```bash
python -m venv .venv
source .venv/Scripts/activate
pip install -r requirements.txt
python app.py
```

Open `http://127.0.0.1:7860` in your browser. Optional standalone ASR terminal test:
```bash
python -m src.asr_engine
```

## QA & Offline Benchmarking (`QA-01` & `EXP-01`)

```bash
# Run QA-01 unit checks, 3-session stress simulation & CUDA smoke test
python experiments/qa_stress_test.py

# Record 3 static .wav test files (baseline, fast, noisy) for EXP-01
python experiments/record_samples.py --sample all

# Run offline WER, CER & latency comparison (base.en vs small.en, hard-cut vs pause-aware)
python experiments/eval_wer.py
```

## Documentation
- Context & Guardrails: [docs/handover_agent_context.md](docs/handover_agent_context.md)
- Interactive Project Guide (ID × EN): [docs/handover.html](docs/handover.html)
- User Testing Protocol (`UX-01`): [docs/user_testing_protocol.md](docs/user_testing_protocol.md)
- Technical Report Draft (`DOC-01`): [docs/technical_report_draft.md](docs/technical_report_draft.md)
