# HANDOVER.md — context for AI agents & teammates

Read this fully before changing anything. It orients teammates and AI coding agents (Claude Code, Cursor, Kiro CLI, Copilot, Antigravity) on the architecture, current progress, and sprint guardrails. If you change a convention or milestone, update this file in the same commit.

> Using an AI coding agent? Point it to `@docs/handover_agent_context.md` at the start of every coding session.  
> Working on **Phase 3–4 Report, Pitch Deck, WER/UX analysis, or AI Usage Log** (Abe, Steven, Matthew)? Upload **`docs/TEAM_AI_CONTEXT.md`** to your AI as the Single Source of Truth.

## 1. What this is (one paragraph)

**Parla: Local Real-Time English Speaking Coach** (`speaking-coach-realtime-asr`, tagline: *"Your private studio for fluency."*) is a 100% offline, real-time speech fluency practice tool built for the Speech Recognition final project (**COMP6822001**). Targeted at students and fresh graduates preparing for **IELTS Speaking Part 2**, **LPDP Scholarship Interviews**, and **English Job Interviews**, its **primary academic deliverable** runs locally via Gradio PWA (`app.py` + `page/*`) using `faster-whisper` (`small.en` on CUDA `float16`) with pause-aware RMS/VAD chunking and **zero cloud APIs**. To enable frictionless preview and **remote usability testing (`UX-03`)** on participants' own laptops without local GPU setup, the repo also maintains **Parla Web Edition** (`streamlit_app.py` on branch `deploy-streamlit`, live at `https://speaking-coach-asr.streamlit.app/`) running `faster-whisper` (`base.en`, CPU `int8`, batch *record-then-review*) while sharing the exact same `src/analyzer.py` and `src/feedback.py` core.

## 2. Current state (as of Dec 16, 2026)

- 🟢 **Primary Deliverable — Local Real-Time Gradio PWA (`testing` `0fa7299`, compatible on `deploy-streamlit`):**
  - `src/events.py` — Cloud-safe `TranscriptEvent` and `PauseEvent` dataclasses decoupled from `sounddevice`/`torch`.
  - `src/asr_engine.py` — Pause-aware RMS/VAD chunking (`16 kHz`, `100 ms` blocks, `rms_threshold=0.012`, `0.3s` pre-roll, `0.6s` silence flush, `6.0s` max cap), overlap word deduplication (`_deduplicate_overlap()`), long-pause detector ($\ge 1.5\text{s}$), mic enumerator (`list_input_devices()`), and read-only `current_rms` / `get_current_rms()` getters. Verified at `~146–470 ms` live chunk latency on RTX 3050.
  - `src/analyzer.py` — Real-time WPM calculator (3-second initial floor, ideal `120–150 WPM`), 7 exact-word lexical filler detector + HTML highlighter, pause counter, and `SessionSummary`.
  - `src/feedback.py` — Deterministic rule-based diagnostic feedback (Pacing, Lexical Fillers, Pause & Hesitation, Progress vs. previous session) + local `data/sessions.json` logger.
  - `app.py` & `page/*` — Modular Gradio PWA (`http://127.0.0.1:7860`, auto-fallback `7860–7869`) with warm-paper Light & warm-espresso Dark toggle, live mic-level meter, Focus/Exam Mode, Auto-stop, Web Audio API Timer Chime (`15s` warning + completion), Cue Card with `data/cue_points.json` bullets & distinct mode pill colors (IELTS blue, LPDP amber, Job Interview green), Refresh Mic, `.md`/`.txt` export, and 20-session History + 12-session SVG trend chart. *(Note: header text in `page/header.py` still says "English Speaking Coach"; official branding is now **Parla**.)*
- 🟢 **Online Preview & Remote Testing — Parla Web Edition (`deploy-streamlit` `8c58363`):**
  - `streamlit_app.py`, `.streamlit/config.toml`, `packages.txt` (`ffmpeg`), `requirements.txt` (`streamlit>=1.40.0`, `faster-whisper`, `numpy`).
  - Live at **`https://speaking-coach-asr.streamlit.app/`** within Streamlit Community Cloud's **2.7 GB RAM** limit (`base.en`, CPU `int8`, `@st.cache_resource`, `gc.collect()`).
  - Rebranded as **Parla** (*"Your private studio for fluency."*) with custom logo/favicon `assets/logo.webp`.
  - Supports browser recording (`st.audio_input()`), audio upload (`.wav/.mp3/.m4a/.ogg/.webm/.flac`, `15 MB` cap), 2 built-in offline demo MP3s (`assets/demo_ielts_sample.mp3` `~32.4s` & `assets/demo_lpdp_sample.mp3` `~86.3s`), Silero VAD long-pause detection (`get_speech_timestamps`), client-side `30s/60s` Prep Timer with alarm chime, cross-mode `Acak Semua`, Focus/Review Mode, Duration Check badge, inline hover tooltips, and session management (single delete + 2-step Clear All).
- 🟢 **QA & Evaluation Pipelines Prepared:**
  - `QA-01` — `experiments/qa_stress_test.py` **5/5 PASS** (analyzer unit checks, feedback/persistence, overlap dedup, 3x controller stress & deadlock check, live CUDA `small.en` smoke test with explicit `vad_filter=False` CUDA check + Linux `libcublas.so.12` fix). Remaining: manual 2–3 min live mic QA & `v1.0-mvp` git tag.
  - `EXP-01` — `experiments/eval_wer.py` (`jiwer`, `base.en` vs `small.en` × `hard_cut_2s` vs `pause_aware`), `experiments/scripts.json`, & `experiments/record_samples.py` ready (`--self-test` PASS).
  - `DOCS` — `docs/TEAM_AI_CONTEXT.md` (team AI single source of truth), `docs/technical_report_draft.md` (Ch. 1–3 draft), `docs/slide_deck_outline.md`, `docs/user_testing_protocol.md`, `docs/ai_usage_log.md`, `docs/branding_logo_brief.md`, `docs/handover.html`, `README.md`.
- ⏳ **Pending (Phase 3 & Phase 4 — Do NOT Fabricate Numbers):**
  - `EXP-02` — Record 3 real human `.wav` files (`baseline.wav`, `fast.wav`, `noisy.wav`) in `experiments/samples/` and run `python experiments/eval_wer.py` to generate `results_summary.json` & `results_table.md`. Also attach verified RTX 4050 CUDA vs CPU `int8` benchmark & Silero VAD skip-time logs if citing them in Ch. 5.
  - `UX-03` — Run **Remote Usability Testing** via **`https://speaking-coach-asr.streamlit.app/`** (update Q3 to post-Stop processing speed; phased target: **minimum $N=5$** for initial submission, expanding to **$N=10$** in revision) + companion local Gradio CUDA real-time streaming validation.
  - `DOC-FINAL` — Finalize Technical Report Ch. 1–8, update Pitch Deck (Slide 1–12) to Parla branding, record 1–2 min local backup demo video, and backfill `docs/ai_usage_log.md` (`COMP6822001` Sec. 21.2 & 21.8).
- ⚪ **Out of Scope (do NOT build):**
  - External cloud speech/LLM APIs (OpenAI, Deepgram, etc.) or LLM grammar correction.
  - Acoustic filled-pause detection ("um", "uh") — Whisper normalizes these out; hesitation is intentionally measured via VAD long pauses ($\ge 1.5\text{s}$).

## 3. Where things live

| Path | Purpose | Status |
|------|---------|--------|
| `app.py` | Local Gradio PWA entry point (`127.0.0.1:7860`) & `CoachController` | 🟢 Working |
| `page/` | Modular Gradio UI (`__init__`, `controller`, `setup`, `monitor`, `feedback`, `header`, `history`, `theme`) | 🟢 Working |
| `streamlit_app.py` | **Parla Web Edition** for Streamlit Community Cloud (`base.en` CPU `int8`, batch) | 🟢 Live (`deploy-streamlit`) |
| `.streamlit/config.toml` | Native Light & Dark warm editorial palette for Streamlit Cloud | 🟢 Live |
| `packages.txt` | System package (`ffmpeg`) for Streamlit Community Cloud | 🟢 Live |
| `src/__init__.py` | Empty package marker (required for `src.*` imports) | 🟢 Working |
| `src/events.py` | Cloud-safe `TranscriptEvent` & `PauseEvent` dataclasses | 🟢 Working |
| `src/asr_engine.py` | `RealtimeASREngine`, pause-aware chunking, overlap dedup, read-only RMS getter | 🟢 Working |
| `src/analyzer.py` | `FluencyAnalyzer`, `SessionSummary`, `LEXICAL_FILLERS`, HTML highlighter | 🟢 Working |
| `src/feedback.py` | Deterministic rule-based feedback generator & `data/sessions.json` persistence | 🟢 Working |
| `data/prompts.json` | 15 practice prompts (5 IELTS, 5 LPDP, 5 Job Interview) | 🟢 Working |
| `data/cue_points.json` | Prompt-specific talking points (4 bullets × 15) + mode defaults (IELTS/LPDP/STAR/PREP) | 🟢 Working |
| `data/sessions.json` | Local Gradio session history log (**gitignored**, auto-generated at runtime) | 🟢 Local only |
| `assets/` | `logo.webp` (Parla official logo), `icon.png`, `demo_ielts_sample.mp3`, `demo_lpdp_sample.mp3` | 🟢 Working |
| `poc/stream.py` | Phase 1 PoC (hard-cut `2.0s` streaming; kept for baseline comparison) | 🟢 Archived |
| `experiments/qa_stress_test.py` | Automated `QA-01` unit, 3-session stress, & CUDA smoke test (`5/5 PASS`) | 🟢 Working |
| `experiments/scripts.json` | 3 reference scripts (*Baseline*, *Fast*, *Noisy*) for `EXP-01`/`EXP-02` | 🟢 Working |
| `experiments/record_samples.py` | 16 kHz mono `.wav` voice recorder helper (`experiments/samples/`) | 🟢 Working |
| `experiments/eval_wer.py` | Offline WER/CER & latency evaluator (`jiwer`, `base.en` vs `small.en`) | 🟢 Ready (`--self-test` PASS) |
| `docs/TEAM_AI_CONTEXT.md` | Single Source of Truth for teammates (Abe, Steven, Matthew) & their AIs | 🟢 Updated (Dec 16) |
| `docs/` | `handover_agent_context.md`, `handover.html`, `user_testing_protocol.md`, `technical_report_draft.md`, `slide_deck_outline.md`, `ai_usage_log.md`, `branding_logo_brief.md` | 🔄 Report/Deck/Log finalizing |

## 4. Glossary (use these exact terms in code, UI, report, & deck)

- **Parla** — Official brand name. Academic title: **Parla: Local Real-Time English Speaking Coach**. Tagline: *"Your private studio for fluency."*
- **WPM (Words Per Minute)** — Speaking pace metric with 3-second initial floor. Target ideal zone: **120–150 WPM** (`Too Slow` `< 120`, `Ideal` `120–150`, `Too Fast` `> 150`).
- **Lexical Fillers** — 7 verbal crutches tracked via exact word-boundary regex: `actually`, `basically`, `literally`, `you know`, `i mean`, `sort of`, `kind of`.
- **Long Pause** — Continuous silence $\ge 1.5\text{s}$ detected after speech starts; used as the hesitation counter.
- **Pre-Roll Buffer** — Rolling `0.3s` audio buffer (`3` blocks) prepended when speech begins so the first syllable is not clipped.
- **Overlap Deduplication** — `_deduplicate_overlap()` in `src/asr_engine.py` that strips up to 3 repeated words when a continuous utterance hits the `6.0s` `max_chunk_s` flush.
- **Real-Time Streaming vs. Record-then-Review** — Local Gradio Edition streams live `100 ms` blocks on CUDA `float16` (`small.en`); Streamlit Cloud Web Edition processes full recordings post-Stop on CPU `int8` (`base.en`).
- **WER / Normalized WER / CER / RTF** — Offline transcription evaluation metrics in `experiments/eval_wer.py` using `jiwer`.

## 5. Hard guardrails (do NOT cross)

1. **Zero External APIs / Zero LLM.** Local Edition must stay 100% offline; Web Edition uses local CPU `faster-whisper` on the Streamlit container without external paid APIs.
2. **Always `import torch` before `faster_whisper`** on Windows (`src/asr_engine.py`, `experiments/eval_wer.py`). Removing or reordering this breaks CUDA DLL resolution (`cublas64_12.dll`). Keep `nvidia-cublas-cu12; sys_platform == "linux"` for local Linux CUDA.
3. **Keep `src/events.py` cloud-safe.** Do NOT import `sounddevice` or `torch` inside `src/events.py`, `src/analyzer.py`, or `src/feedback.py`, and keep `requirements.txt` on `deploy-streamlit` free of local OS/GPU packages (`<= 2.7 GB` Cloud RAM limit).
4. **Do NOT add ambiguous words to `LEXICAL_FILLERS`** (`like`, `so`, `well`, `right`). They cause high false positives.
5. **Keep `data/sessions.json` in `.gitignore`.** Personal practice logs must never be committed.
6. **Never fabricate benchmark or UX numbers.** Any missing `EXP-02` or `UX-03` figures must stay explicitly marked `[Pending]`.

## 6. Conventions

- **Python 3.x** inside `.venv` (never install packages globally).
- Naming: `snake_case` for functions/variables, `PascalCase` for classes/dataclasses, `UPPER_SNAKE_CASE` for constants.
- **Units:** Latency in `ms` (`latency_ms`), durations in seconds (`elapsed_seconds`, `duration_s`), WER/CER in `%`, RTF to 3 decimals.
- **Branches:**
  - `deploy-streamlit` — Cloud `requirements.txt` (`streamlit>=1.40.0`, `faster-whisper`, `numpy`) + `packages.txt` (`ffmpeg`) + `streamlit_app.py`.
  - `testing` — Full local CUDA `requirements.txt` (`torch`, `sounddevice`, `gradio`, `jiwer`, `nvidia-cublas-cu12`).
- Log every AI-assisted coding, analysis, or writing session in `docs/ai_usage_log.md` with concrete human verification (`COMP6822001` Sec. 21.2 & 21.8).

## 7. How to run

```bash
# --- A. Local Real-Time Gradio PWA (Primary Deliverable — CUDA) ---
# Switch to testing (or install local CUDA deps from git show testing:requirements.txt)
git checkout testing
source .venv/bin/activate          # Linux / macOS
# .venv\Scripts\Activate.ps1       # Windows PowerShell
pip install -r requirements.txt
python app.py                      # Opens http://127.0.0.1:7860

# Run QA-01 stress test & EXP-02 benchmark
python experiments/qa_stress_test.py
python experiments/record_samples.py --sample all
python experiments/eval_wer.py

# --- B. Parla Web Edition (Streamlit Cloud Preview / Remote Testing) ---
# Live URL: https://speaking-coach-asr.streamlit.app/
git checkout deploy-streamlit
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## 8. Sprint & Final Delivery Order

- **Fase 1 (Done):** Repo setup, PoC hard-cut `2.0s` streaming (`poc/stream.py`), initial environment validation.
- **Fase 2 (Done):** Core ASR (`src/asr_engine.py`), Analyzer (`src/analyzer.py`), Feedback (`src/feedback.py`), modular Gradio PWA (`app.py` + `page/*`), `QA-01` (`5/5 PASS`), `EXP-01` scripts (`--self-test` PASS), plus **Parla Web Edition** (`streamlit_app.py` on `deploy-streamlit`, live at `https://speaking-coach-asr.streamlit.app/`).
- **Fase 3 (Active — Finish Data Collection):** Record 3 human `.wav` files & run `experiments/eval_wer.py` (`EXP-02`) + run Remote Usability Testing via Parla Web Edition (`UX-03`, adjusted Q3 post-Stop, minimal **$N=5$** initial → **$N=10$** revision) + local Gradio CUDA real-time validation.
- **Fase 4 (Dec 16–17):** Finalize Technical Report (Ch. 1–8), update Pitch Deck (Slide 1–12) to **Parla** branding, complete `docs/ai_usage_log.md` (`COMP6822001` Sec. 21.2 & 21.8), and record 1–2 min local backup demo video.
- **Deadlines:** **Dec 18** (Project D-Day Submission) · **Dec 19** (Presentation & Live Local Demo).
