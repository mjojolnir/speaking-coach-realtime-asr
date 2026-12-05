# Slide Deck Outline (`DOC-01` — Canva Skeleton for Dec 19 Presentation)

**Target Durasi Presentasi:** ±7–10 menit (termasuk 1–2 menit Live Local Demo)

---

### Slide 1 — Title Slide
- **Judul:** Local Real-Time English Speaking Coach
- **Subjudul:** 100% Offline ASR Fluency Practice (`faster-whisper` + Pause-Aware Chunking + Rule-Based Diagnostics)
- **Info Tim & Mata Kuliah:** Speech Recognition Final Project · Dec 19, 2026

### Slide 2 — Problem Statement
- Persiapan **IELTS Speaking Part 2**, **LPDP Interview**, dan **Job Interview** butuh latihan mandiri yang terukur.
- Masalah latihan sendiri: tidak sadar *pacing* (terlalu cepat/lambat), *lexical fillers* (`actually`, `basically`, `you know`), dan jeda ragu (*long pauses*).
- Aplikasi coach umum bergantung pada **Cloud API** (biaya, butuh internet stabil, isu privasi audio).

### Slide 3 — Solution & Value Proposition
- **100% Offline & Zero Cloud APIs:** Seluruh ASR, analisis, dan feedback berjalan lokal di GPU laptop.
- **3 Objective Fluency Metrics:** WPM (ideal 120–150), 7 High-Precision Lexical Fillers, Long Pauses ($\ge 1.5\text{s}$).
- **15 Curated Prompts** lintas 3 mode + Custom Prompt + Local Session History.

### Slide 4 — System Architecture (End-to-End Diagram)
- Visual 5-tahap: `Mic (16 kHz, 100ms)` → `RMS/VAD Pause-Aware Chunker` → `faster-whisper small.en (CUDA float16)` → `FluencyAnalyzer` → `Gradio UI + Rule-Based Feedback & sessions.json`.

### Slide 5 — Core Engineering: PoC Hard-Cut vs Pause-Aware Chunking
- **Masalah PoC (`poc/stream.py`):** Hard-cut tiap `2.0s` berisiko memotong suku kata dan merusak konteks.
- **Solusi MVP (`src/asr_engine.py`):**
  - `0.3s` **Pre-Roll Buffer** (anti potong suku kata awal).
  - `0.6s` **Silence Trigger** (transkrip per frasa alami).
  - `6.0s` **Max Chunk Cap** + **`_deduplicate_overlap()`** (cegah kata dobel saat bicara non-stop).

### Slide 6 — Fluency Metrics & Deterministic Feedback Engine
- Bagaimana `FluencyAnalyzer` menghitung WPM (dengan *3s initial floor* agar tidak loncat di detik awal).
- Kenapa memilih 7 *exact-word regex fillers* (hindari false positive `"like"`, `"so"`, `"well"`, `"right"`) dan pakai VAD long pauses ($\ge 1.5\text{s}$) untuk *hesitation*.
- Contoh 4 kartu feedback + *Progress vs Sesi Sebelumnya*.

### Slide 7 — Experimental Evaluation (`EXP-01` — Placeholder Hasil Fase 3)
- Setup: `base.en` vs `small.en` × `hard_cut_2s` vs `pause_aware` pada 3 audio (*Baseline*, *Fast*, *Noisy*).
- Tabel & grafik perbandingan **WER (%)**, **Avg Latency (ms)**, dan **RTF**.
- *(Tempel output dari `experiments/results_table.md` setelah rekam 3 `.wav` di Fase 3).*

### Slide 8 — User Testing Insights (`UX-01` — Placeholder Hasil Dec 10–12)
- Rata-rata skor Likert (5–6 tester) untuk Akurasi, Latency, Kegunaan Metrik, Feedback, dan UI.
- 2–3 kutipan feedback tester & perbaikan/temuan kunci.

### Slide 9 — Live Local Demo (1–2 Menit)
- **Script Demo:**
  1. Pilih mode `LPDP Scholarship Interview` + durasi `1 Menit (60s)`.
  2. Klik **Start Practice** → bicara ~25–30 detik (sengaja selipkan 1–2 filler seperti *"actually"*, *"you know"* + 1 jeda $\ge 1.5\text{s}$).
  3. Tunjukkan transkrip live dengan highlight kuning & WPM real-time.
  4. Klik **Stop & Review** → tunjukkan kartu diagnosis & update tabel 5 sesi terakhir.
- **Backup Plan:** Video rekaman lokal 1–2 menit (disiapkan di Fase 4, Dec 14–17) jika mic ruang presentasi bermasalah.

### Slide 10 — Limitations & Future Work
- Static `rms_threshold=0.012` sensitif terhadap background noise konstan → Future Work: auto noise-floor calibration 2 detik.
- Acoustic filled-pause (*"um"*, *"uh"*) dinormalisasi Whisper → Future Work: classifier akustik ringan terpisah.
- Export laporan sesi ke PDF/Markdown & tombol refresh mic.

### Slide 11 — Conclusion & Q&A
- Ringkasan kontribusi: Coach speaking real-time offline, latensi rendah (~146–470 ms di RTX 3050), modular, siap pakai langsung di laptop lokal.
