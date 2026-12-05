# AI Usage Log

Log penggunaan AI coding/writing assistant selama pengembangan proyek **Local Real-Time English Speaking Coach** (sesuai Convention #5 di `docs/handover_agent_context.md`).

| Tanggal | Tool / Agent | Tahap / Tugas | Output & File Terdampak | Verifikasi Manusia |
|---|---|---|---|---|
| 2026-12-03 | Team / AI Coding Agent | Phase 1–2 Core ASR, Analyzer, Feedback, Gradio UI, & Handover Context | `src/asr_engine.py`, `src/analyzer.py`, `src/feedback.py`, `app.py`, `data/prompts.json`, `poc/stream.py`, `docs/handover_agent_context.md` | Verified CUDA latency (~146–470 ms on RTX 3050) & UI dark/light mode |
| 2026-12-04 | Antigravity (T3 Code) | Interactive Handover HTML (ID × EN) + Obsidian Vault Sync | `docs/handover.html`, Obsidian `01-projects/speech-recog-finpro.md`, `Main Terminal/Vault Index.md` | Reviewed file structure & launched `app.py` on Ubuntu Linux (`http://127.0.0.1:7860`) |
| 2026-12-04 | Antigravity (T3 Code) | Fase 2 Completion (`QA-01`, `EXP-01`, `UX-01`, `DOC-01`) + Deadlock Fix | `app.py`, `requirements.txt`, `experiments/qa_stress_test.py`, `experiments/scripts.json`, `experiments/record_samples.py`, `experiments/eval_wer.py`, `docs/user_testing_protocol.md`, `docs/technical_report_draft.md`, `docs/slide_deck_outline.md`, `README.md` | Automated `qa_stress_test.py` + `eval_wer.py --self-test` passed; pending user live recording & review before `v1.0-mvp` tag |
