# Technical Report Draft — Local Real-Time English Speaking Coach

> **Status Dokumen:** Draft Bab 1–3 selesai (`DOC-01`, Fase 2). Bab 4–8 berisi kerangka siap isi hasil benchmark Fase 3 (`EXP-01` & `UX-01`).

---

## Bab 1 — Pendahuluan

### 1.1 Latar Belakang
Kemampuan berbicara bahasa Inggris secara lancar (*fluency*) dan terstruktur menjadi syarat krusial bagi mahasiswa dan lulusan baru di Indonesia, khususnya dalam menghadapi **IELTS Speaking Part 2**, **wawancara beasiswa LPDP**, maupun **English Job Interview**. Dalam praktik mandiri (*self-practice*), pembelajar kerap tidak menyadari kebiasaan verbal berulang (*lexical fillers* seperti *"actually"*, *"basically"*, *"you know"*), tempo bicara yang terlalu cepat atau terlalu lambat, serta jeda ragu (*hesitation pauses*) yang memutus alur argumen.

Di sisi lain, mayoritas aplikasi *speaking coach* modern bergantung pada API *cloud* berbayar (seperti OpenAI Whisper API atau Deepgram) yang menuntut koneksi internet stabil, menimbulkan biaya pemakaian, serta mengirim rekaman suara pribadi ke server eksternal. Kondisi ini memunculkan kebutuhan akan sistem pelatih berbicara berbasis **Automatic Speech Recognition (ASR) lokal secara real-time** yang berjalan 100% offline dengan latensi rendah pada perangkat keras konsumen (GPU laptop kelas menengah).

### 1.2 Rumusan Masalah
1. Bagaimana merancang pipeline ASR real-time 100% offline menggunakan `faster-whisper` agar mampu melakukan transkripsi *streaming* dengan latensi rendah tanpa memotong kata di tengah kalimat?
2. Bagaimana mengekstrak metrik kelancaran berbicara secara objektif (*Words Per Minute*, *lexical fillers*, dan *long pauses* $\ge 1.5\text{s}$) langsung dari aliran transkrip dan sinyal audio?
3. Bagaimana menyajikan evaluasi diagnostik yang konkret dan mudah dipahami setelah sesi latihan tanpa bergantung pada model bahasa besar (LLM) maupun layanan *cloud*?

### 1.3 Tujuan Proyek
1. Membangun aplikasi **Local Real-Time English Speaking Coach** berbasis desktop web lokal (Gradio) yang berjalan 100% offline pada GPU CUDA (`float16`).
2. Mengimplementasikan mekanisme *pause-aware audio chunking* dengan *pre-roll buffer* dan *overlap deduplication* untuk menggantikan pendekatan pemotongan waktu tetap (*hard-cut* 2 detik).
3. Mengukur akurasi transkripsi (*Word Error Rate* / WER) dan latensi sistem lintas konfigurasi model (`base.en` vs `small.en`) dan strategi chunking (`hard-cut` vs `pause-aware`), serta mengevaluasi kegunaan sistem melalui *user testing*.

### 1.4 Batasan Masalah (*Scope*)
- Bahasa target adalah **bahasa Inggris** (`language="en"`).
- Deteksi *filler* dibatasi pada 7 **lexical fillers** presisi tinggi (`actually`, `basically`, `literally`, `you know`, `i mean`, `sort of`, `kind of`) menggunakan *word-boundary regex*. Suara jeda akustik seperti *"um"* atau *"uh"* sengaja tidak dilacak karena Whisper cenderung menormalisasinya keluar dari transkrip; sebagai gantinya, keraguan (*hesitation*) diukur melalui durasi hening VAD (*long pauses* $\ge 1.5\text{s}$).
- Tidak menggunakan API eksternal maupun koreksi tata bahasa berbasis LLM (*100% offline, deterministic rule-based feedback*).

---

## Bab 2 — Tinjauan Pustaka & Landasan Teori

### 2.1 Automatic Speech Recognition & Whisper (`faster-whisper`)
Whisper merupakan model *sequence-to-sequence Transformer* yang dilatih secara *weakly supervised* pada ratusan ribu jam data audio multibahasa. Pada sistem real-time lokal, inferensi model PyTorch standar sering terkendala penggunaan memori dan latensi. Oleh karena itu, proyek ini menggunakan **`faster-whisper`**, yaitu re-implementasi Whisper di atas **CTranslate2** dengan dukungan komputasi presisi campuran `float16` pada CUDA serta integrasi **Silero VAD** (*Voice Activity Detection*) untuk menyaring segmen hening sebelum dekoding.

### 2.2 Streaming Chunking: Fixed Hard-Cut vs Pause-Aware Chunking
Pendekatan *streaming* sederhana memotong sinyal audio dalam jendela berdurasi tetap (misalnya setiap $2{,}0\text{s}$, seperti pada prototipe awal `poc/stream.py`). Kelemahan utama *hard-cut* adalah risiko memotong fonem/kata tepat di batas jendela sehingga menurunkan akurasi transkripsi dan memperbanyak kesalahan WER. Sebagai solusi, pendekatan *pause-aware chunking* memantau energi **Root Mean Square (RMS)** per blok audio $100\text{ ms}$:
$$\text{RMS} = \sqrt{\frac{1}{N}\sum_{i=1}^{N} x_i^2}$$
Ucapan dikumpulkan hingga terdeteksi jeda hening alami (`silence_trigger_s = 0.6s`) atau mencapai batas panjang maksimum (`max_chunk_s = 6.0s`).

### 2.3 Metrik Kelancaran Berbicara (*Speaking Fluency Metrics*)
- **Speaking Pace (WPM):** Dihitung dari jumlah kata per menit. Pada konteks tes berbicara terstandar dan wawancara profesional berbahasa Inggris, zona ideal ditetapkan pada **120–150 WPM** (`Too Slow` $< 120$, `Ideal` $120\text{–}150$, `Too Fast` $> 150$).
- **Lexical Fillers:** Pengulangan kata/frasa pengisi yang menurunkan kejelasan pesan (*crutch words*). Dihitung baik dalam jumlah total maupun laju kemunculan per menit (*fillers/min*).
- **Hesitation / Long Pause:** Jeda hening berkepanjangan ($\ge 1{,}5\text{s}$) setelah pembicara mulai berbicara, menandakan terputusnya alur ide.

### 2.4 Evaluasi Akurasi Transkripsi (WER & CER)
Akurasi transkripsi diukur secara offline terhadap teks referensi (*ground truth*) menggunakan pustaka `jiwer`:
$$\text{WER} = \frac{S + D + I}{N}$$
dengan $S$ adalah jumlah substitusi kata, $D$ penghapusan (*deletion*), $I$ penyisipan (*insertion*), dan $N$ jumlah kata referensi. Pengukuran dilengkapi *Real-Time Factor* ($\text{RTF} = \text{waktu inferensi} / \text{durasi audio}$) untuk memastikan sistem mampu berjalan lebih cepat daripada waktu bicara nyata ($\text{RTF} < 1{,}0$).

---

## Bab 3 — Metodologi & Arsitektur Sistem

### 3.1 Gambaran Umum Arsitektur End-to-End
Sistem terdiri atas empat lapisan modular yang saling terhubung secara lokal:
1. **Audio Capture & Chunking Engine (`src/asr_engine.py`):** Menangkap audio $16\text{ kHz}$ mono dalam blok $100\text{ ms}$ (`BLOCK_SIZE = 1600`) melalui `sounddevice.InputStream` ke `queue.Queue`, lalu diproses di *daemon worker thread*.
2. **Real-Time Fluency Analyzer (`src/analyzer.py`):** Menerima `TranscriptEvent` dan `PauseEvent`, menghitung WPM dengan pengaman *floor* 3 detik pertama (`max(elapsed/60, 3/60)`), mendeteksi 7 *lexical fillers*, dan menghasilkan HTML dengan tag `<mark>`.
3. **Rule-Based Feedback & Session Logger (`src/feedback.py`):** Mengevaluasi ringkasan sesi terhadap ambang batas (*threshold*) pada tiga dimensi (Pacing, Lexical Fillers, Pause & Hesitation) serta menghitung selisih progres dibanding sesi terakhir di `data/sessions.json`.
4. **Gradio Local Dashboard (`app.py` & `data/prompts.json`):** Antarmuka lokal di `http://127.0.0.1:7860` yang dikelola `CoachController` dengan `threading.Lock()` dan polling UI setiap $0{,}5\text{s}$ (`gr.Timer(value=0.5)`).

### 3.2 Desain Pause-Aware Chunking, Pre-Roll & Overlap Deduplication
Untuk mengatasi kelemahan *hard-cut* $2\text{s}$, `RealtimeASREngine` menerapkan tiga mekanisme utama:
1. **Pre-Roll Buffer (`0.3s` / 3 blok):** `collections.deque(maxlen=3)` menyimpan $300\text{ ms}$ audio terakhir selama kondisi hening. Begitu RMS melewati `rms_threshold = 0.012`, isi *pre-roll* langsung digabungkan ke awal `speech_buffer` agar suku kata pertama tidak terpotong.
2. **Pause Trigger (`0.6s`) & Max Chunk Cap (`6.0s`):** Jika pembicara berhenti sejenak selama $0{,}6\text{s}$ (6 blok hening berturut-turut), fragmen ucapan langsung ditranskripsikan. Jika pembicara terus berbicara tanpa jeda melebihi $6{,}0\text{s}$ (60 blok), engine melakukan *forced flush* sambil menyisakan $0{,}3\text{s}$ audio terakhir sebagai konteks transisi.
3. **Overlap Deduplication (`_deduplicate_overlap`):** Saat *forced flush* menyisakan $0{,}3\text{s}$ audio tumpang tindih, 1–3 kata terakhir di segmen sebelumnya berpotensi muncul kembali di awal segmen berikutnya. Fungsi ini membandingkan hingga 3 kata terakhir (setelah normalisasi huruf kecil dan strip tanda baca `.,!?`) dengan awal teks baru lalu membuang bagian yang berulang.

> **Catatan Implementasi Windows CUDA:** Di `src/asr_engine.py`, `import torch` wajib ditempatkan sebelum `from faster_whisper import WhisperModel` agar pustaka CUDA DLL (`cublas64_12.dll`) pada Windows ter-load dengan benar.

### 3.3 Desain Evaluasi Eksperimen (`EXP-01`) & Uji Pengguna (`UX-01`)
- **Evaluasi Offline (`experiments/eval_wer.py`):** Membandingkan 4 kombinasi (`base.en` vs `small.en` × `hard_cut_2s` vs `pause_aware`) pada 3 rekaman `.wav` statis (*Baseline* tempo normal, *Fast* >160 WPM, dan *Noisy* dengan ambient noise) menggunakan skrip referensi seragam (`experiments/scripts.json`).
- **Uji Pengguna (`docs/user_testing_protocol.md`):** Menguji aplikasi dengan 5–6 partisipan (10–12 Des) pada dua skenario latihan (IELTS & Interview) menggunakan kuesioner Likert 1–5 dan pertanyaan terbuka.

---

## Bab 4 — Implementasi Antarmuka & Modul *(Placeholder — Diisi/Dilengkapi Fase 4)*
- Screenshot Gradio dashboard (Dark & Light Mode).
- Rincian struktur `data/prompts.json` (15 prompt across 3 modes) & `CoachController` thread safety.

## Bab 5 — Hasil Eksperimen & Analisis *(Placeholder — Diisi Setelah `EXP-01` Fase 3)*
- Tabel hasil `experiments/results_table.md`: Raw WER, Normalized WER, CER, Avg/Max Latency (ms), RTF, dan Filler Recall across *Baseline*, *Fast*, *Noisy*.
- Analisis perbandingan `base.en` vs `small.en` dan `hard_cut_2s` vs `pause_aware`.

## Bab 6 — Hasil User Testing & Evaluasi UX *(Placeholder — Diisi Setelah `UX-01` Fase 3)*
- Rekap skor kuesioner 5–6 tester (Akurasi, Latency, Kegunaan Metrik, Kualitas Feedback, UI) + temuan kualitatif.

## Bab 7 — Keterbatasan Sistem & Pengembangan Lanjutan *(Placeholder — Diisi Fase 4)*
- Keterbatasan *static `rms_threshold=0.012`* pada lingkungan bising & *offset* pencatatan `pause_start_time` sesudah `0.6s` *silence trigger*.
- Ketiadaan deteksi *acoustic filled pauses* (*"um"*, *"uh"*) karena normalisasi Whisper.
- Rekomendasi *Future Work*: kalibrasi noise floor otomatis 2 detik saat mulai, tombol *Refresh Mic*, dan ekspor laporan sesi.

## Bab 8 — Kesimpulan *(Placeholder — Diisi Fase 4)*
- Ringkasan pencapaian MVP offline dan hasil metrik utama.
