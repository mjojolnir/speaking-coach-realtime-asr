# TEAM_AI_CONTEXT.md — Single Source of Truth untuk AI Anggota Tim (Fase 3 & Fase 4)

> **Tanggal Sinkronisasi Repo:** 16 Desember 2026  
> **Repositori:** `speaking-coach-realtime-asr`  
> **Branch Referensi:** `deploy-streamlit` (`8c58363`), `testing` (`0fa7299`), `main` (`77302cc`)  
> **Target Pengguna Dokumen:** Anggota tim (**Abe, Steven, Matthew**) beserta AI assistant masing-masing saat mengerjakan **Fase 3 & Fase 4** (analisis eksperimen WER/CER, analisis User Testing UX-03, finalisasi Technical Report Bab 1–8, pembaruan Pitch Deck Slide 1–12, dan pelengkapan AI Usage Log).

---

## 0. ATURAN KERAS UNTUK AI (WAJIB DIBACA PERTAMA — ZERO HALLUCINATION)

> [!CAUTION]
> **DILARANG KERAS MENGARANG ANGKA ATAU DATA EKSPERIMEN!**
> 1. **JANGAN PERNAH** menciptakan angka fiktif untuk **WER, Normalized WER, CER, RTF, latensi benchmark RTX 4050 vs CPU `int8`, Silero VAD skip time**, maupun **skor Likert, jumlah responden, atau kutipan partisipan User Testing (`UX-03`)**.
> 2. Untuk setiap data yang belum tersedia di repositori per 16 Desember 2026, **WAJIB** mempertahankan penanda eksplisit `[Pending — menunggu hasil EXP-02]` atau `[Pending — menunggu hasil UX-03]` (atau meminta anggota tim menempelkan output mentah `experiments/results_table.md` / CSV Google Form terlebih dahulu).
> 3. **DILARANG MENCAMPUR ARSITEKTUR DUA EDISI:** Jangan mengklaim bahwa versi Streamlit Cloud berjalan *real-time streaming* di GPU CUDA, dan jangan mengklaim bahwa deliverable utama Gradio bergantung pada cloud. Selalu bedakan secara tegas **Deliverable Utama (Local Real-Time Gradio PWA, CUDA `float16`, `small.en`)** vs **Online Preview / Remote Testing Edition (Parla Web Edition di Streamlit Cloud, batch *record-then-review*, CPU `int8`, `base.en`)**.
> 4. **JANGAN MENGUBAH PARAMETER BAKU:** Gunakan hanya angka parameter yang tercantum di Bagian 2 (diambil langsung dari kode sumber repo).
> 5. **WAJIB PAKAI GLOSSARY RESMI:** Semua istilah di Technical Report (Bab 1–8) dan Pitch Deck (Slide 1–12) harus mengikuti Bagian 5 secara seragam.

---

## 1. Ringkasan Proyek, Branding Resmi & Posisi Produk

### 1.1 Identitas & Branding Resmi (Keputusan Final Tim)
- **Nama Brand Resmi:** **Parla**
- **Judul Akademis Resmi:** **Parla: Local Real-Time English Speaking Coach**
- **Tagline Resmi:** *"Your private studio for fluency."*
- **Logo & Favicon Resmi:** `assets/logo.webp` (`2048×2048 px`, warm espresso `#2e190e` dengan simbol *speech bubble* terracotta dan gelombang suara amber–cream). Ikon legacy Gradio: `assets/icon.png`.
- **Target Pengguna:** Mahasiswa, pejuang beasiswa, dan *fresh graduates* yang berlatih berbicara Bahasa Inggris mandiri untuk **IELTS Speaking Part 2**, **LPDP Scholarship Interview**, dan **English Job Interview**.
- **Proposisi Nilai Inti:** Pelatih kelancaran berbicara Bahasa Inggris berbasis *Automatic Speech Recognition* (`faster-whisper`) yang mengukur **Speaking Pace (WPM)**, **7 High-Precision Lexical Fillers**, dan **Long Pauses ($\ge 1.5\text{s}$)** secara objektif, disertai **Actionable Rule-Based Feedback** dan pelacakan progres antar-sesi — **tanpa API cloud berbayar dan tanpa LLM**.

### 1.2 Pemisahan Tegas Dua Edisi Produk

| Dimensi | Deliverable Utama (Academic Primary Deliverable) | Online Preview & Remote Testing Edition (Parla Web Edition) |
|---|---|---|
| **Peran di Proyek** | Sistem inti tugas akhir: **100% offline, real-time streaming, zero cloud APIs** (untuk demo lokal & validasi real-time) | Preview daring & media **Remote Usability Testing (`UX-03`)** agar partisipan bisa mencoba langsung di laptop sendiri tanpa instalasi |
| **URL / Akses** | Lokal: `http://127.0.0.1:7860` (Gradio PWA, auto-fallback port `7860–7869`) | Live Cloud: `https://speaking-coach-asr.streamlit.app/` (Streamlit Community Cloud, batas RAM **2.7 GB**) |
| **Branch & Entry Point** | `testing` (`0fa7299`) & `main` (`77302cc`) → `app.py` + `page/*` *(tetap kompatibel di `deploy-streamlit`)* | `deploy-streamlit` (`8c58363`) → `streamlit_app.py` + `.streamlit/config.toml` + `packages.txt` |
| **Model & Komputasi** | `faster-whisper` **`small.en`**, `device="cuda"`, `compute_type="float16"` | `faster-whisper` **`base.en`**, `device="cpu"`, `compute_type="int8"` (di-cache `@st.cache_resource`) |
| **Alur Input Audio** | **Real-Time Live Streaming** (`sounddevice.InputStream`, blok `100 ms`, pause-aware RMS/VAD chunking) | **Record-then-Review (Batch)**: `st.audio_input()` (mic browser) atau `st.file_uploader()` (maks. `15 MB`) + 2 sample demo offline |
| **Deteksi Long Pause ($\ge 1.5\text{s}$)** | Timer hening real-time di `RealtimeASREngine._process_loop()` (`rms < 0.012`) | Silero VAD `faster_whisper.vad.get_speech_timestamps()` (`min_silence_duration_ms=400`), fallback ke gap segmen Whisper |
| **Core Analysis & Feedback** | **Identik:** `src/events.py`, `src/analyzer.py`, `src/feedback.py`, `data/prompts.json`, `data/cue_points.json` | **Identik:** `src/events.py`, `src/analyzer.py`, `src/feedback.py`, `data/prompts.json`, `data/cue_points.json` |
| **Penyimpanan Riwayat** | File lokal `data/sessions.json` (**gitignored**, persisten di disk lokal) | `st.session_state["sessions"]` (per sesi browser; ada hapus 1 sesi & *Clear All* 2-langkah) |
| **Fitur UI Spesifik** | Live mic-level meter (`get_current_rms()`), live transcript + highlight per frasa, Focus/Exam Mode live shield, Auto-stop saat target habis, Timer Chime (15d terakhir & selesai), Refresh Mic + hardware mic selector | Rebrand penuh **Parla** + `assets/logo.webp`, Prep Timer client-side (`30s`/`60s` + alarm Web Audio API + mute), `Acak Semua` (lintas mode + prompt), Focus/Review Mode, Duration Check badge, inline hover tooltips, 2 sample demo (`IELTS ~32s` & `LPDP ~1m 26s`) |
| **Catatan Sinkronisasi Kode** | Teks header `page/header.py` & `app.py` (`apple-mobile-web-app-title`) saat ini masih bertuliskan *"English Speaking Coach"* / *"Speaking Coach"* (branding *"Parla"* sudah aktif penuh di `streamlit_app.py`) | Sudah memakai branding resmi **Parla**, tagline *"Your private studio for fluency."*, favicon `assets/logo.webp`, dan nama file export `parla_session_*.md/.txt` |

---

## 2. Arsitektur & Parameter Baku (*Single Source of Truth*)

### 2.1 Peta Modul & File Aktual di Repositori

| Path | Peran & Isi Aktual |
|---|---|
| `app.py` | Entry point Gradio PWA lokal (`http://127.0.0.1:7860`), `PWA_HEAD` (Web Audio API chime & Light/Dark theme persistence), subclass `CoachController` untuk kompatibilitas monkey-patch `QA-01` |
| `streamlit_app.py` | Aplikasi penuh **Parla Web Edition** untuk Streamlit Community Cloud (`base.en` CPU `int8`, `st.audio_input()`, `st.file_uploader()`, Silero VAD long pause, Prep Timer, Light/Dark theme, Session History) |
| `src/events.py` | Dataclass `TranscriptEvent` (`text`, `latency_ms`, `audio_duration_s`, `timestamp`) dan `PauseEvent` (`duration_s`, `timestamp`) — dipisah dari `src/asr_engine.py` agar `src/analyzer.py` aman di-import di Cloud tanpa `sounddevice`/`torch` |
| `src/asr_engine.py` | `RealtimeASREngine` (`small.en` CUDA `float16`), `list_input_devices()`, pause-aware RMS/VAD chunking, `0.3s` pre-roll, `6.0s` max chunk cap, `_deduplicate_overlap()`, getter read-only `current_rms` / `get_current_rms()` |
| `src/analyzer.py` | `LEXICAL_FILLERS` (7 kata), `SessionSummary`, `detect_fillers()`, `highlight_fillers_html()`, `FluencyAnalyzer` (WPM dengan 3s floor, filler counter, pause counter) |
| `src/feedback.py` | `generate_feedback()` (rule-based deterministic 3–4 kartu diagnosis) & `load_sessions()` / `save_session()` / `get_last_session()` ke `data/sessions.json` |
| `page/__init__.py` | Perakit antarmuka Gradio lokal (`Practice Studio` & `Session History`, `gr.Timer(value=0.5)`) |
| `page/controller.py` | `CoachController` thread-safe (`threading.Lock()`), mengelola lifecycle `start()`, `poll()`, `stop()`, `update_options()`, `inspect_session()`, `refresh_history()` |
| `page/header.py` | Masthead Gradio lokal + tombol toggle Light/Dark Mode |
| `page/setup.py` | Panel kiri Gradio: Mode, Prompt, Custom Prompt, Durasi, Mic Selector + Refresh Mic, Shuffle Prompt, dan 4 checkbox Practice Options (`Cue Card Bullet Points`, `Focus / Exam Mode`, `Auto-stop`, `Timer Chime`) |
| `page/monitor.py` | Cue Card + bullet points + warna mode (IELTS biru, LPDP amber, Job hijau), live mic meter, 1+2 metrics HUD, live transcript, dan export `.md`/`.txt` |
| `page/feedback.py` | Renderer kartu `Post-Session Actionable Feedback` (level `good`, `warning`, `alert`) |
| `page/history.py` | Tab `Session History` Gradio: 4 KPI tiles, grafik SVG tren 12 sesi terakhir, tabel 20 sesi terakhir, dan Session Inspector |
| `page/theme.py` | Tema Gradio warm-paper Light Mode & warm-espresso Dark Mode + `CUSTOM_CSS` |
| `data/prompts.json` | **15 prompt latihan** terkurasi: 5 `IELTS Speaking Part 2`, 5 `LPDP Scholarship Interview`, 5 `English Job Interview` |
| `data/cue_points.json` | 4 poin panduan spesifik per prompt (15×4), plus `mode_defaults` (IELTS / LPDP / STAR) & `fallback` (PREP) |
| `data/sessions.json` | Log sesi lokal (**gitignored**, dibuat otomatis saat runtime `app.py`) |
| `assets/` | `logo.webp` (logo resmi Parla), `icon.png` (ikon Gradio), `demo_ielts_sample.mp3` (~32.4s), `demo_lpdp_sample.mp3` (~86.3s) |
| `poc/stream.py` | Prototipe Phase 1 (arsip baseline): hard-cut `2.0s` fixed chunking (`min_silence_duration_ms=500`, tanpa pre-roll/dedup) |
| `experiments/qa_stress_test.py` | Suite otomatis `QA-01` (5 test: unit analyzer, feedback/persistence, overlap dedup, 3x stress + deadlock check, CUDA `small.en` smoke test) |
| `experiments/scripts.json` | 3 skrip ground-truth untuk `EXP-01`/`EXP-02`: `baseline`, `fast`, `noisy` |
| `experiments/record_samples.py` | CLI perekam 16 kHz mono 16-bit PCM `.wav` ke `experiments/samples/` dengan cek RMS otomatis |
| `experiments/eval_wer.py` | Evaluator offline berbasis `jiwer` (`base.en` vs `small.en` × `hard_cut_2s` vs `pause_aware`), menghasilkan `experiments/results_summary.json` & `experiments/results_table.md` |
| `docs/` | `TEAM_AI_CONTEXT.md` (file ini), `handover_agent_context.md`, `handover.html`, `technical_report_draft.md`, `slide_deck_outline.md`, `user_testing_protocol.md`, `ai_usage_log.md`, `branding_logo_brief.md` |
| `.streamlit/config.toml` | Konfigurasi tema Light (`#f6efe2`/`#fffdf9`/`#2e1b10`/`#d8291b`) & Dark (`#14100c`/`#272019`/`#f4eadb`/`#ff5c48`) untuk Streamlit Cloud |
| `requirements.txt` & `packages.txt` | Di branch `deploy-streamlit`: `requirements.txt` = `streamlit>=1.40.0`, `faster-whisper`, `numpy`; `packages.txt` = `ffmpeg`. Di branch `testing` (lokal CUDA): `faster-whisper`, `sounddevice`, `numpy`, `torch`, `torchaudio`, `gradio`, `jiwer`, `nvidia-cublas-cu12; sys_platform == "linux"` |

### 2.2 Parameter Teknis Baku (Persis Sesuai Kode Sumber)

| Kategori | Parameter | Nilai Baku di Kode | Sumber File |
|---|---|---|---|
| **Audio Capture** | Sampling Rate | `16000` Hz (16 kHz, mono, `float32`) | `src/asr_engine.py`, `streamlit_app.py`, `experiments/record_samples.py` |
| **Audio Capture** | Block Duration / Size | `0.1` s (`100 ms`), `BLOCK_SIZE = 1600` sampel | `src/asr_engine.py` |
| **Pause-Aware Chunker** | RMS Voiced Threshold | `rms_threshold = 0.012` ($\text{RMS} = \sqrt{\frac{1}{N}\sum x_i^2}$) | `src/asr_engine.py`, `experiments/eval_wer.py` |
| **Pause-Aware Chunker** | Pre-Roll Buffer | `pre_roll_s = 0.3` s (`3` blok via `deque(maxlen=3)`) | `src/asr_engine.py` |
| **Pause-Aware Chunker** | Silence Trigger Flush | `silence_trigger_s = 0.6` s (`6` blok hening berturut-turut) | `src/asr_engine.py` |
| **Pause-Aware Chunker** | Max Chunk Cap & Overlap | `max_chunk_s = 6.0` s (`60` blok); *forced flush* menyisakan `0.3s` (`3` blok terakhir) | `src/asr_engine.py` |
| **Pause-Aware Chunker** | Minimum Chunk Duration | `< 0.25` s diabaikan sebelum inferensi | `src/asr_engine.py`, `experiments/eval_wer.py` |
| **Overlap Deduplication** | Window & Normalisasi | Maksimal `3` kata terakhir (`max_k = min(3, ...)`), dibandingkan dengan `lower().strip(".,!?")` | `src/asr_engine.py` (`_deduplicate_overlap`) |
| **Hesitation / Pause** | Long Pause Threshold | **`>= 1.5` detik** (`long_pause_s = 1.5` / `LONG_PAUSE_SECONDS = 1.5`) | `src/asr_engine.py`, `streamlit_app.py` |
| **Whisper Inference** | Local Gradio Default | `model_size="small.en"`, `device="cuda"`, `compute_type="float16"`, `language="en"`, `beam_size=1`, `vad_filter=True`, `min_silence_duration_ms=400`, `condition_on_previous_text=False` | `src/asr_engine.py` |
| **Whisper Inference** | Streamlit Cloud Web | `model_size="base.en"`, `device="cpu"`, `compute_type="int8"`, `language="en"`, `beam_size=1`, `vad_filter=True`, `min_silence_duration_ms=400`, `condition_on_previous_text=False`, batas upload `15 MB` | `streamlit_app.py` |
| **PoC Baseline** | Hard-Cut PoC (`poc/stream.py`) | `CHUNK_SECONDS = 2.0` s, `min_silence_duration_ms=500`, tanpa pre-roll/dedup | `poc/stream.py`, `experiments/eval_wer.py` |
| **Fluency Pace (WPM)** | Ideal Zone & Status | **`120–150 WPM`** (`Too Slow` `< 120`, `Ideal` `120–150`, `Too Fast` `> 150`, `Waiting...` jika `0` kata) | `src/analyzer.py` |
| **Fluency Pace (WPM)** | Initial WPM Floor | `max(elapsed / 60.0, 3.0 / 60.0)` (mencegah lonjakan ekstrem 3 detik pertama) | `src/analyzer.py` |
| **Lexical Fillers** | Daftar Eksak (7 Frasa) | **`actually`**, **`basically`**, **`literally`**, **`you know`**, **`i mean`**, **`sort of`**, **`kind of`** (exact word-boundary regex `\b...\b`, case-insensitive). **TIDAK** memasukkan `like`, `so`, `well`, `right` (cegah false positive) dan **TIDAK** mendeteksi *acoustic filled pauses* (`"um"`, `"uh"`) | `src/analyzer.py` |
| **Feedback Rules** | Threshold 3 Dimensi + Progress | **Pacing:** `120–150` (`good`), `<120` atau `>150` (`warning`). **Fillers:** `0` (`good`), `1–3` & `<=2.0/min` (`warning`), `>=4` atau `>2.0/min` (`alert`). **Pauses:** `0` (`good`), `1–2` (`warning`), `>=3` (`alert`, saran kerangka PREP). **Progress:** delta vs sesi terakhir (`good` jika `diff_fillers <= 0` & `diff_pauses <= 0`) | `src/feedback.py` |
| **Practice Options** | Pilihan Durasi Target | `60s` (1 Menit), `90s` (1,5 Menit), `120s` (2 Menit, default), `180s` (3 Menit) | `page/setup.py`, `streamlit_app.py` |
| **UI & Timing** | Gradio vs Streamlit | Gradio: polling `0.5s`, timer warn `15s` terakhir. Streamlit: Prep Timer `30s`/`60s` (warn `10s`), Duration Check `<60%` Terlalu Singkat / `60%–115%` Durasi Pas / `>115%` Melewati Target | `page/monitor.py`, `streamlit_app.py` |
| **OS / CUDA Guardrails** | Windows & Linux DLL | Wajib `import torch` sebelum `faster_whisper` di Windows (`cublas64_12.dll`); wajib `nvidia-cublas-cu12; sys_platform == "linux"` di Linux (`libcublas.so.12`) | `src/asr_engine.py`, `experiments/eval_wer.py`, `docs/handover.html` |

---

## 3. Seluruh Angka & Bukti Terverifikasi Saat Ini (Audit per 16 Des 2026)

| Item Evaluasi | Status di Repo | Fakta / Angka 100% Terverifikasi | Sumber di Repo |
|---|---|---|---|
| **RTX 3050 Live Latency (`small.en` CUDA `float16`)** | ✅ Terverifikasi | **`~146–470 ms`** per chunk ucapan pada pengujian lokal real-time. *(Catatan: `data/sessions.json` lokal yang gitignored juga memuat 11 sesi uji coba dengan `avg_latency_ms` `225.7–513.0 ms`, bukan benchmark terstruktur).* | `docs/handover_agent_context.md`, `docs/ai_usage_log.md`, `docs/slide_deck_outline.md`, `docs/handover.html` |
| **Benchmark RTX 4050 CUDA vs CPU `int8`** | ⚠️ **[Pending — Angka Belum Masuk Repo]** | Yang tercatat di repo hanyalah konfigurasi runtime Linux: Ubuntu Linux, `.venv` Python 3.13.7, GPU **RTX 4050 CUDA**, `torch 2.15.0+cu132` + `nvidia-cublas-cu12`, ukuran cache model `small.en` **`~483.5 MB`**. **Tabel angka perbandingan latensi/RTF RTX 4050 CUDA vs CPU `int8` belum tersimpan di file repo Git mana pun** → minta log asli tim sebelum dikutip di Bab 5/Slide 7! | `docs/handover.html` (L800, L830) |
| **Silero VAD Skip Time** | ⚠️ **[Pending — Angka Belum Masuk Repo]** | Yang tercatat di repo: pada `test_cuda_asr_smoke()`, audio sine-wave `1.0s` dilewati (*skipped*) oleh Silero VAD saat `vad_filter=True` sehingga encoder/decoder CUDA tidak tereksekusi; solusinya ditambah uji eksplisit `vad_filter=False` sebelum `_transcribe_chunk()`. **Angka durasi skip dalam milidetik tidak tercatat di file repo Git** → konfirmasi dari log tim jika akan dicantumkan! | `docs/handover.html` (L801), `experiments/qa_stress_test.py` (L210–L216) |
| **Hasil `QA-01` (`experiments/qa_stress_test.py`)** | ✅ **5/5 PASS** | 1) `Analyzer unit checks` PASS · 2) `Feedback & JSON persistence` PASS · 3) `Overlap deduplication` PASS · 4) `3x controller stress & deadlock check` PASS (3 sesi 120s/150s/180s + 15x concurrent poll + restart-while-recording setelah fix unlock `CoachController.start()`) · 5) `Live CUDA small.en smoke test` PASS. *(Catatan: live mic stress test manual 2–3 menit & git tag `v1.0-mvp` masih terbuka).* | `experiments/qa_stress_test.py`, `docs/handover.html` (L809–L811), `docs/ai_usage_log.md` (L9) |
| **Status `experiments/eval_wer.py` (`EXP-01` / `EXP-02`)** | 🔄 **Pipeline Siap (`--self-test` PASS), Data Manusia `[Pending]`** | Skrip evaluator (`jiwer` 4.0.0, `jiwer.wer_standardize`, 4 kombinasi: `base.en`/`small.en` × `hard_cut_2s`/`pause_aware`), `scripts.json` (3 naskah), dan `record_samples.py` sudah siap & `--self-test` PASS. **Belum ada file `.wav` manusia** di `experiments/samples/` (`baseline.wav`, `fast.wav`, `noisy.wav`), sehingga `experiments/results_summary.json` & `experiments/results_table.md` **belum ada**. | `experiments/eval_wer.py`, `experiments/scripts.json`, `docs/ai_usage_log.md` |
| **Uji Fungsional Sample Demo Web Edition (`base.en` CPU `int8`)** | ✅ Terverifikasi *(Uji Fungsional Saja — BUKAN Data WER Manusia)* | Audio sintetis en-US bawaan untuk demo tab *Upload Audio*:<br>• `assets/demo_ielts_sample.mp3` (`195 KB`, `32.4s`): `129.7 WPM (Ideal)`, `3` fillers (`actually`, `basically`, `you know`), `1` VAD long pause (`2.40s`).<br>• `assets/demo_lpdp_sample.mp3` (`519 KB`, `86.3s`): `127.9 WPM (Ideal)`, `4` fillers (`actually`, `basically`, `you know`, `sort of`), `2` VAD long pauses (`2.34s`, `2.02s`).<br>**Catatan keras:** Data ini hanya untuk verifikasi pipeline Web Edition, **BUKAN** pengganti 3 rekaman suara manusia `EXP-02`! | `streamlit_app.py`, `assets/demo_*_sample.mp3` |
| **Hasil User Testing (`UX-03`)** | ⏳ **[Pending]** | Protokol dasar tersedia di `docs/user_testing_protocol.md`, tetapi pengumpulan data responden belum selesai. **Belum ada skor Likert maupun kutipan partisipan.** | `docs/user_testing_protocol.md` |

---

## 4. Status Pekerjaan, Strategi User Testing (`UX-03`), & Daftar Bagian `[Pending]`

### 4.1 Keputusan Final Strategi User Testing (`UX-03`)
1. **Metode Utama — Remote Usability Testing via Parla Web Edition:**
   - Partisipan menguji secara mandiri di laptop masing-masing menggunakan link live Streamlit Cloud: **`https://speaking-coach-asr.streamlit.app/`** (model `base.en` CPU `int8`, alur **record-then-review** / batch via `st.audio_input()` atau upload audio).
   - Alasan metodologis: memudahkan perekrutan & pengujian lintas perangkat nyata tanpa hambatan instalasi Python, PortAudio, atau GPU CUDA di laptop partisipan.
2. **Validasi Pendamping — Real-Time Streaming Lokal:**
   - Tim melengkapi evaluasi dengan pengujian lokal pada deliverable utama (**Gradio PWA lokal**, `small.en` CUDA `float16`) untuk memvalidasi kapabilitas *real-time streaming*, latensi per frasa, live mic meter, dan *100% offline privacy*.
3. **Penyesuaian Wajib pada Kuesioner (`Q3` — Kecepatan Pemrosesan):**
   - Pada `docs/user_testing_protocol.md` versi awal (yang ditulis untuk Gradio lokal), butir kecepatan menanyakan *"kecepatan tampil transkrip real-time saat berbicara"*.
   - Untuk partisipan remote di Parla Web Edition, **Q3 kuesioner wajib disesuaikan** untuk menilai **kecepatan pemrosesan transkrip & feedback pasca-klik Stop** (alur *record-then-review*), agar instrumen pengukuran sesuai dengan perilaku sistem yang benar-benar dialami partisipan.
4. **Target Partisipan Bertahap:**
   - **Submisi Awal:** minimal **$N = 5$** partisipan.
   - **Tahap Revisi:** diperluas menjadi **$N = 10$** partisipan.

### 4.2 Daftar Lengkap Pekerjaan & Bagian `[Pending]`

| ID / Deliverable | Status | Yang Masih `[Pending]` (Jangan Dikarang oleh AI!) |
|---|---|---|
| **`EXP-02` (Rekam 3 WAV Manusia + Jalankan `eval_wer.py`)** | ⏳ Pending | Rekam `experiments/samples/{baseline,fast,noisy}.wav` dengan suara manusia asli (`python experiments/record_samples.py --sample all`), lalu jalankan `python experiments/eval_wer.py` pada mesin CUDA untuk menghasilkan `experiments/results_summary.json` & `experiments/results_table.md`. |
| **Benchmark RTX 4050 CUDA vs CPU `int8` & Silero VAD Skip Time** | ⏳ Pending verifikasi di repo | Tempelkan log angka asli (jika sudah pernah diukur di luar repo) atau jalankan ulang secara reproducible agar masuk repo sebelum finalisasi Bab 5. |
| **`UX-03` (Remote User Testing + Validasi Lokal)** | ⏳ Pending | Perbarui butir Q3 Google Form (kecepatan pemrosesan pasca-Stop), kumpulkan minimal **$N = 5$** responden (submisi awal) lalu ekspansi ke **$N = 10$** (revisi) via `https://speaking-coach-asr.streamlit.app/`, serta catat bukti validasi streaming lokal Gradio CUDA. |
| **Technical Report (`docs/technical_report_draft.md`)** | 🔄 Bab 1–3 Draft, Bab 4–8 `[Pending]` | • Perbarui judul/istilah Bab 1–3 ke branding **Parla** & jelaskan pembedaan Local Gradio vs Streamlit Cloud.<br>• **Bab 4:** Lengkapi screenshot Gradio PWA (Light/Dark) + Parla Web Edition, arsitektur modular `page/*`, `data/cue_points.json`, `src/events.py`.<br>• **Bab 5:** `[Pending]` Isi tabel & analisis dari `experiments/results_table.md` (`EXP-02`).<br>• **Bab 6:** `[Pending]` Isi rekap Likert ($N=5$ awal → $N=10$ revisi) & temuan kualitatif `UX-03`.<br>• **Bab 7 & 8:** Finalisasi keterbatasan, *future work*, dan kesimpulan berbasis data nyata Bab 5–6. |
| **Pitch Deck (`docs/slide_deck_outline.md` → Slide 1–12)** | 🔄 Outline 11 slide lama | • Update judul ke **Parla: Local Real-Time English Speaking Coach** + tagline *"Your private studio for fluency."* + logo `assets/logo.webp`.<br>• Sesuaikan struktur ke Slide 1–12 (memisahkan deliverable utama offline CUDA vs Parla Web Edition untuk remote testing).<br>• Slide Hasil `EXP-02` & `UX-03`: tetap `[Pending]` sampai data nyata masuk. |
| **Video Backup Demo Lokal (1–2 menit)** | ⏳ Pending | Rekam demo lokal Gradio CUDA (`app.py`) sebagai cadangan presentasi jika mikrofon/GPU ruang presentasi bermasalah. |
| **AI Usage Log (`docs/ai_usage_log.md`)** | 🔄 Perlu dilengkapi | Baru mencatat 3 entri (3–4 Des 2026). Wajib ditambah entri perubahan `5–16 Des 2026` (rework `page/*`, UI `testing`, `streamlit_app.py`, rebrand Parla) serta seluruh sesi AI Abe, Steven, & Matthew di Fase 3–4. |

---

## 5. Glossary Istilah Resmi & Aturan Konsistensi Report / Pitch Deck

### 5.1 Glossary Resmi (Gunakan Istilah Persis Ini di Bab 1–8 & Slide 1–12)

| Istilah Resmi | Definisi & Pemakaian Baku |
|---|---|
| **Parla** | Nama brand resmi produk (bukan *"SpeakAI"*, *"WhisperCoach"*, atau nama lama tanpa konteks). |
| **Parla: Local Real-Time English Speaking Coach** | Judul akademis resmi untuk Technical Report, Cover Slide, dan abstrak. |
| **Your private studio for fluency.** | Tagline resmi Parla. |
| **Parla Local Edition (Gradio PWA)** | Deliverable utama 100% offline (`app.py` + `page/*`, `small.en`, CUDA `float16`, real-time streaming). |
| **Parla Web Edition (Streamlit Cloud)** | Edisi preview daring & remote testing (`streamlit_app.py`, `base.en`, CPU `int8`, alur *record-then-review*, `https://speaking-coach-asr.streamlit.app/`). |
| **Real-Time Streaming** | Alur penangkapan audio langsung per blok `100 ms` dengan transkripsi per frasa pada Local Edition (`src/asr_engine.py`). |
| **Record-then-Review (Batch)** | Alur merekam/mengunggah audio penuh lalu memproses transkripsi & analisis pasca-klik Stop pada Web Edition (`streamlit_app.py`). |
| **Pause-Aware Chunking** | Strategi pemotongan audio berbasis energi RMS (`rms_threshold = 0.012`), memicu transkripsi saat jeda hening `0.6s` atau batas maksimum `6.0s` (menggantikan *Fixed Hard-Cut 2.0s* di PoC). |
| **Pre-Roll Buffer** | Penyangga bergulir `0.3s` (`3` blok `100 ms`) yang ditempelkan di awal ucapan agar suku kata pertama tidak terpotong. |
| **Overlap Deduplication** | Mekanisme `_deduplicate_overlap()` yang memeriksa hingga `3` kata tumpang-tindih setelah *forced flush* `6.0s` agar tidak ada kata berulang di transkrip. |
| **Speaking Pace (WPM)** | Kecepatan bicara dalam *Words Per Minute* dengan *3-second initial floor*. Kategori baku: **`Too Slow`** (`< 120`), **`Ideal`** (`120–150 WPM`), **`Too Fast`** (`> 150`). |
| **Lexical Fillers** | 7 kata/frasa pengisi presisi tinggi (`actually`, `basically`, `literally`, `you know`, `i mean`, `sort of`, `kind of`) yang dideteksi via *word-boundary regex* dan ditandai `<mark>`. **Bukan** *acoustic filled pauses* (`"um"`, `"uh"`). |
| **Long Pause (Hesitation Counter)** | Jeda hening berkepanjangan **$\ge 1.5\text{s}$** setelah pembicara mulai berbicara; menjadi indikator keraguan (*hesitation*). |
| **Actionable Rule-Based Feedback** | Umpan balik diagnostik deterministik (`src/feedback.py`, 100% tanpa LLM) mencakup *Pacing (WPM)*, *Lexical Fillers*, *Pause & Hesitation*, dan *Progress vs Sesi Sebelumnya*. |
| **WER / Normalized WER / CER / RTF** | Metrik evaluasi offline (`experiments/eval_wer.py`, `jiwer`): *Word Error Rate* mentah, WER ternormalisasi (`jiwer.wer_standardize`), *Character Error Rate*, dan *Real-Time Factor* ($\text{waktu inferensi} / \text{durasi audio}$, target $\text{RTF} < 1.0$). |
| **Kerangka PREP & STAR** | Panduan struktur jawaban di Cue Card & feedback: **PREP** (*Point–Reason–Example–Point*) untuk IELTS/umum & saran pause, **STAR** (*Situation–Task–Action–Result*) untuk English Job Interview. |

### 5.2 Aturan Konsistensi Report (Bab 1–8) & Pitch Deck (Slide 1–12)
1. **Satu Judul & Satu Identitas:** Sampul Technical Report dan Slide 1 wajib memakai **"Parla: Local Real-Time English Speaking Coach"** + tagline *"Your private studio for fluency."*.
2. **Satuan Numerik Seragam:** Selalu tulis latensi dalam **`ms`** (`avg_latency_ms`), durasi audio/jeda dalam **`s`** atau **detik** (`0.3s`, `0.6s`, `1.5s`, `6.0s`), pace dalam **`WPM`** (`120–150 WPM`), WER/CER dalam **`%`** (2 angka desimal), dan RTF hingga **3 angka desimal** (`0.xxx`).
3. **Kejujuran Arsitektur di Setiap Bab/Slide:**
   - Saat membahas **inovasi engineering & demo offline** (Bab 3, Bab 4, Bab 5, Slide Arsitektur, Slide Live Demo): rujuk **Parla Local Edition** (`small.en` CUDA `float16`, pause-aware streaming).
   - Saat membahas **aksesibilitas & Remote Usability Testing (`UX-03`)** (Bab 4, Bab 6, Slide User Testing): jelaskan transparan bahwa partisipan remote menguji **Parla Web Edition** (`base.en` CPU `int8`, record-then-review, `https://speaking-coach-asr.streamlit.app/`) dengan **Q3 disesuaikan ke kecepatan pemrosesan pasca-Stop**, disertai validasi streaming lokal CUDA.
4. **Update Keterbatasan (`Bab 7` & Slide Limitations):** Perhatikan bahwa fitur *Refresh Mic*, *Export `.md`/`.txt`*, dan *Cue Card Bullet Points* **SUDAH DIIMPLEMENTASIKAN** pada branch `testing` dan `deploy-streamlit` — **JANGAN** lagi menulisnya sebagai *"Future Work"* seperti di draft lama `docs/technical_report_draft.md` L90 dan `docs/slide_deck_outline.md` L57! Yang tetap valid sebagai keterbatasan & *Future Work*:
   - Static `rms_threshold = 0.012` sensitif terhadap *background noise* konstan → *Future Work*: auto noise-floor calibration 2 detik saat mulai.
   - Offset pencatatan `pause_start_time` pada `src/asr_engine.py` dimulai sesudah `0.6s` *silence trigger*.
   - Tidak mendeteksi *acoustic filled pauses* (`"um"`, `"uh"`) karena normalisasi Whisper → *Future Work*: classifier akustik ringan terpisah.
   - Perbedaan mode Web Edition (batch CPU `int8`) vs Local Edition (real-time streaming CUDA `float16`) karena keterbatasan RAM `2.7 GB` & arsitektur `st.audio_input()` di Streamlit Community Cloud.

---

## 6. Panduan Singkat AI Usage Log (`COMP6822001` Seksi 21.2 & 21.8)

> **Catatan Kepatuhan Akademik:** Setiap penggunaan AI (ChatGPT, Claude, Gemini, Copilot, Antigravity, dll.) oleh anggota tim (**Abe, Steven, Matthew**, dst.) dalam penulisan kode, pengolahan data eksperimen/kuesioner, penyusunan narasi Technical Report, maupun pembuatan aset/slide Pitch Deck **WAJIB dicatat secara transparan** di `docs/ai_usage_log.md` sesuai kebijakan transparansi AI mata kuliah **COMP6822001 (Seksi 21.2 & 21.8)**. *(Tetap lakukan cross-check redaksi akhir rubrik resmi Seksi 21.2 & 21.8 pada panduan mata kuliah sebelum submisi final karena berkas PDF panduan kuliah tidak tersimpan di repo ini.)*

### 6.1 Aturan Wajib Pencatatan
1. **Catat setiap sesi bermakna** (bukan hanya coding, tetapi juga drafting report, tabel analisis, editing slide, dan pembuatan logo/aset).
2. **Wajib cantumkan Verifikasi Manusia (*Human-in-the-Loop*):** Tidak boleh menulis *"Sudah dibaca"* atau *"OK"* saja. Harus konkret menyebutkan apa yang diperiksa, diuji, atau dikoreksi oleh manusia (misalnya: *"Mencocokkan seluruh angka tabel Bab 5 terhadap `experiments/results_table.md`, memperbaiki klaim fitur Streamlit vs Gradio, dan menjalankan `qa_stress_test.py`"*).
3. **Dilarang memakai AI untuk mengarang data primer:** AI hanya boleh membantu memformat, merangkum, atau menganalisis data **setelah** anggota tim menyuplai output mentah terverifikasi.

### 6.2 Format Standar Tabel untuk `docs/ai_usage_log.md`

```markdown
| Tanggal | Anggota | Tool & Model AI | Tahap / Tugas | Ringkasan Prompt / Konteks | Output & File Terdampak | Verifikasi Manusia (Wajib Konkret) |
|---|---|---|---|---|---|---|
| YYYY-MM-DD | Nama (mis. Abe / Steven / Matthew) | Nama Tool & Model (mis. Gemini 2.5 Pro / Claude / ChatGPT) | Fase 3/4 — mis. Analisis Bab 5 EXP-02 | Mengunggah `TEAM_AI_CONTEXT.md` + `experiments/results_table.md` untuk menyusun analisis perbandingan `base.en` vs `small.en` | Draft tabel & narasi Bab 5 di `docs/technical_report_draft.md` | Cek manual setiap angka WER/CER/RTF terhadap `results_summary.json`, revisi 2 interpretasi RTF pada kondisi *Noisy* |
```

### 6.3 Checklist Backlog `docs/ai_usage_log.md` Sebelum Submisi
- [ ] Lengkapi entri pengembangan `5–16 Des 2026` (rework `page/*`, upgrade UI branch `testing`, pembuatan `streamlit_app.py`, rebrand **Parla** + pembuatan logo `assets/logo.webp`, dan penyusunan `docs/TEAM_AI_CONTEXT.md`).
- [ ] Tambahkan semua entri Fase 3–4 dari **Abe, Steven, dan Matthew** (analisis `EXP-02`, rekap `UX-03`, finalisasi Bab 1–8 Technical Report, dan penyusunan Slide 1–12 Pitch Deck) lengkap dengan bukti verifikasi manusia masing-masing.
