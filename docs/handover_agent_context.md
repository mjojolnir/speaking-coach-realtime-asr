# HANDOVER.md — context for AI agents & teammates

Read this fully before changing anything. It orients teammates and AI coding agents (Claude Code, Cursor, Kiro CLI, Copilot) on the architecture, current progress, and sprint guardrails. If you change a convention or milestone, update this file in the same commit.

> Using an AI coding agent? Point it to `@HANDOVER.md` at the start of every session.

## 1. What this is (one paragraph)

**Local Real-Time English Speaking Coach** (`speaking-coach-realtime-asr`) is a 100% offline, real-time speech fluency practice tool built for the Speech Recognition final project. Targeted at students and fresh graduates preparing for **IELTS Speaking Part 2**, **LPDP Scholarship Interviews**, and **English Job Interviews**, it captures live microphone audio locally using `faster-whisper` (`small.en` on CUDA `float16`) with pause-aware chunking. It outputs live transcripts with highlighted lexical fillers, tracks objective fluency metrics (WPM, lexical fillers, long pauses $\ge 1.5\text{s}$, latency), and generates actionable rule-based feedback after each session—with **zero cloud APIs**.

## 2. Current state (as of Dec 4, 2026)

- 🟢 **Working (MVP Core Complete):**
  - `src/asr_engine.py` — Pause-aware RMS/VAD chunking, 0.3s pre-roll buffer, 6.0s max chunk cap, overlap word deduplication, long-pause detector ($\ge 1.5\text{s}$), and microphone selector (`list_input_devices`). Verified at ~146–470 ms latency on RTX 3050.
  - `src/analyzer.py` — Real-time WPM calculator, 7 high-precision lexical filler detector + HTML highlighter, pause counter, and session summary dataclass.
  - `src/feedback.py` — Threshold-based diagnostic feedback generator (pacing, fillers, hesitation, and progress diff vs. previous session) + local JSON session logger.
  - `app.py` & `data/prompts.json` — Local Gradio dashboard (`http://127.0.0.1:7860`) with dark-mode-compatible metric/feedback cards, 15 prompts across 3 modes, custom prompt input, and 5-session history table (`CoachController.start()` deadlock fix applied Dec 4).
- 🟢 **Prepared & Verified (Ready for User Run / Review before Dec 8 Code Freeze):**
  - `QA-01` — Automated unit, 3-session stress simulation, & CUDA smoke test (`experiments/qa_stress_test.py`) passing. Remaining: user live mic stress test & tagging `v1.0-mvp`.
  - `EXP-01` — Offline evaluation pipeline (`experiments/eval_wer.py` using `jiwer`), reference scripts (`experiments/scripts.json`), & recorder helper (`experiments/record_samples.py`) ready. Remaining: record 3 static `.wav` files (*Baseline*, *Fast*, *Noisy*) with real voice.
  - `UX-01` & `DOC-01` — Protocol & Google Form template (`docs/user_testing_protocol.md`), Technical Report Ch. 1–3 (`docs/technical_report_draft.md`), Slide Deck outline (`docs/slide_deck_outline.md`), AI Usage Log (`docs/ai_usage_log.md`), `README.md`, & interactive guide (`docs/handover.html`) complete. Remaining: lock 5–6 testers for Dec 10–12.
- ⚪ **Out of Scope (do NOT build now):**
  - Cloud APIs (OpenAI, Deepgram, etc.) or local LLM grammar correction.
  - Acoustic filled-pause detection ("um", "uh") — Whisper normalizes these out; hesitation is intentionally measured via VAD long pauses.
  - Any new UI/app features after the **Dec 8 Code Freeze**.

## 3. Where things live

| Path | Purpose | Status |
|------|---------|--------|
| `app.py` | Main Gradio local UI dashboard & `CoachController` | 🟢 Working |
| `src/__init__.py` | Empty package marker (keep empty; required for `src.*` imports) | 🟢 Working |
| `src/asr_engine.py` | `RealtimeASREngine`, audio stream, pause-aware chunking, overlap dedup | 🟢 Working |
| `src/analyzer.py` | `FluencyAnalyzer`, `SessionSummary`, `LEXICAL_FILLERS`, HTML highlight | 🟢 Working |
| `src/feedback.py` | Rule-based feedback generator & `data/sessions.json` read/write | 🟢 Working |
| `data/prompts.json` | 15 practice prompts (5 IELTS, 5 LPDP, 5 Job Interview) | 🟢 Working |
| `data/sessions.json` | Local session history log (**gitignored**, auto-generated at runtime) | 🟢 Local only |
| `poc/stream.py` | Phase 1 PoC (hard-cut 2s streaming; kept for baseline comparison) | 🟢 Archived |
| `experiments/qa_stress_test.py` | Automated QA-01 unit, 3-session stress, & CUDA smoke test | 🟢 Working |
| `experiments/scripts.json` | 3 reference scripts (*Baseline*, *Fast*, *Noisy*) for EXP-01 | 🟢 Working |
| `experiments/record_samples.py` | 16 kHz mono `.wav` voice recorder helper (`experiments/samples/`) | 🟢 Working |
| `experiments/eval_wer.py` | Offline WER/CER & latency evaluator (`jiwer`, `base.en` vs `small.en`) | 🟢 Working |
| `docs/` | Handover docs, `handover.html`, `user_testing_protocol.md`, `technical_report_draft.md`, `slide_deck_outline.md`, `ai_usage_log.md` | 🟢 Drafted |

## 4. Glossary (use these exact terms in code, UI, & report)

- **WPM (Words Per Minute)** — Speaking pace metric. Target ideal zone: **120–150 WPM** (`Too Slow` < 120, `Ideal` 120–150, `Too Fast` > 150).
- **Lexical Fillers** — Verbal crutches tracked via exact word-boundary regex: `actually`, `basically`, `literally`, `you know`, `i mean`, `sort of`, `kind of`.
- **Long Pause** — Continuous silence $\ge 1.5\text{s}$ detected after speech starts; used as the hesitation counter.
- **Pre-roll Buffer** — Rolling 0.3s audio buffer prepended when speech begins so the first syllable is not clipped.
- **Overlap Deduplication** — `_deduplicate_overlap()` in `src/asr_engine.py` that strips repeated words when a continuous utterance hits the 6.0s `max_chunk_s` flush.
- **WER (Word Error Rate)** — Offline transcription accuracy metric to be measured in Phase 3 using `jiwer`.

## 5. Hard guardrails (do NOT cross)

1. **100% Offline / Zero External APIs.** All ASR, analysis, and feedback must run locally.
2. **Always `import torch` before `faster_whisper`** on Windows (`src/asr_engine.py`). Removing or reordering this breaks CUDA DLL resolution (`cublas64_12.dll`).
3. **Do NOT add ambiguous words to `LEXICAL_FILLERS`** (e.g., `like`, `so`, `well`, `right`). They cause high false positives in normal English sentences and hurt accuracy.
4. **Never hardcode light backgrounds in Gradio HTML.** Use Gradio CSS variables (`var(--background-fill-secondary)`, `var(--body-text-color)`, `var(--border-color-primary)`) so text remains readable in both Dark Mode and Light Mode.
5. **Keep `data/sessions.json` in `.gitignore`.** Personal practice logs must not be committed to the shared repo.
6. **Protect the Dec 8 Code Freeze.** Do not refactor working core modules unless fixing a critical bug found during `QA-01` or user testing.

## 6. Conventions

- **Python 3.x** inside `.venv` (never install packages globally).
- Naming: `snake_case` for functions/variables, `PascalCase` for classes/dataclasses, `UPPER_SNAKE_CASE` for constants.
- **Units:** Latency in `ms` (`latency_ms`), durations in seconds (`elapsed_seconds`, `duration_s`).
- Always update `requirements.txt` if a new package is added (e.g., `gradio`, `jiwer`).
- Log any AI-assisted coding/writing sessions in the team's **AI Usage Log** sheet.

## 7. How to run

```bash
# 1. Pull latest changes & activate virtual environment
git pull origin main
source .venv/bin/activate          # Linux / macOS
# source .venv/Scripts/activate    # Git Bash on Windows

# 2. Install dependencies (first time or after requirements.txt changes)
pip install -r requirements.txt

# 3. Run the full local Gradio app (auto-opens http://127.0.0.1:7860)
python app.py

# 4. Run QA-01 stress test & EXP-01 recorder/evaluator
python experiments/qa_stress_test.py
python experiments/record_samples.py --sample all
python experiments/eval_wer.py

# Optional: test ASR engine standalone in terminal
python -m src.asr_engine
```

## 8. Sprint & build order (protect the deadlines)

- **Fase 1 (Done):** Repo setup, CUDA benchmark, PoC streaming, 1-Pager overview.
- **Fase 2 (Dec 3–8 — Active):** Core ASR ✅ → Fluency Analyzer & Feedback ✅ → Gradio UI ✅ → **`QA-01` Stress Test + `EXP-01` WER Script + `DOC-01` Ch. 1–3 Draft → Code Freeze `v1.0-mvp` (Dec 8)**.
- **Fase 3 (Dec 9–13):** Run reproducible WER/latency experiments (`base.en` vs `small.en`, hard-cut vs pause-aware) + User Testing with 5–6 testers (Dec 10–12).
- **Fase 4 (Dec 14–17):** Finalize Technical Report (Ch. 1–8), AI Usage Log, Slide Deck, and 1–2 min local backup demo video.
- **Deadlines:** **Dec 18** (Project D-Day Submission) · **Dec 19** (Presentation & Live Local Demo).