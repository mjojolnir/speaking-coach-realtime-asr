# Brand Naming & Logo Design Brief — English Speaking Coach

> Gunakan dokumen ini sebagai **konteks langsung untuk Gemini** (upload file ini atau copy-paste isinya) untuk menghasilkan **nama brand/produk yang keren** sekaligus **logo modern** yang menyatu dengan UI aplikasi.

---

## 1. Konteks Produk
- **Apa aplikasinya:** Web & desktop app **AI English Speaking Coach** berbasis *Automatic Speech Recognition (ASR)* (`faster-whisper`) yang berjalan ringan & *privacy-first* (tanpa kirim suara ke API berbayar).
- **Target Pengguna:** Mahasiswa, pejuang beasiswa, dan *fresh graduates* Indonesia yang sedang latihan mandiri untuk:
  1. **IELTS Speaking Part 2** (monolog terstruktur 1–2 menit dengan Cue Card)
  2. **LPDP Scholarship Interview** (wawancara beasiswa & rencana kontribusi)
  3. **English Job Interview** (wawancara kerja berbasis kerangka STAR)
- **Nilai Utama (*Core Features*):**
  - Mengukur **Speaking Pace (WPM)** dengan zona ideal **120–150 WPM**.
  - Mendeteksi & menandai **7 Lexical Fillers** (*actually, basically, literally, you know, I mean, sort of, kind of*).
  - Menghitung **Hesitation / Long Pauses** (jeda hening ≥ 1,5 detik via VAD).
  - Memberikan **Actionable Diagnostic Feedback** otomatis & melacak progres antar-sesi.

---

## 2. Kepribadian Brand (*Brand Personality*)
- **Vibe:** *Warm editorial studio* — tenang, cerdas, akademis tapi tidak kaku, modern, dan memicu rasa percaya diri saat berbicara.
- **Referensi rasa desain:** Perpaduan **Notion / Claude (warm paper minimalism)** × **studio podcast modern** × **pelatih berbicara kelas atas**.
- **Hindari:**
  - Kesan terlalu "robotik / cyberpunk / neon biru AI generik".
  - Nama generik seperti *"English Speaking Coach"*, *"SpeakAI"*, *"WhisperCoach"*, atau *"FluencyApp"*.
  - Ikon klise **mikrofon merah** yang terlalu umum.

---

## 3. Palet Warna Resmi UI (Wajib Selaras di Light & Dark Mode)

Logo harus terlihat tajam di atas **kedua latar** berikut:

| Peran | Light Mode (Warm Paper) | Dark Mode (Warm Espresso) |
|---|---|---|
| **Canvas Background** | `#f6efe2` | `#14100c` |
| **Card / Surface** | `#fffdf9` | `#272019` |
| **Primary Text / Ink** | `#2e1b10` | `#f4eadb` |
| **Brand Accent (Warm Terracotta / Crimson)** | `#d8291b` | `#ff5c48` |
| **Secondary Accent (Scholarship Amber / Gold)** | `#c6863a` | `#e0a85c` |
| **Supporting Accents (Mode Pills)** | Blue `#2c6e8d` · Emerald `#3f7a4f` | Sky `#6fb3d1` · Sage `#7cc08d` |

---

## 4. Arahan Nama Produk (*Naming Guidelines*)
- **Panjang ideal:** 1 kata pendek (4–9 huruf) atau 2 kata ringkas yang mudah dilafalkan dalam bahasa Inggris maupun Indonesia.
- **Konsep/akar kata yang cocok dieksplorasi:**
  - **Cadence / Rhythm / Tempo** (ritme bicara 120–150 WPM)
  - **Clarity / Lucid / Articulation / Poise** (kejelasan & ketenangan menjawab)
  - **Voice / Vox / Echo / Lingo / Orate / Fluence**
  - **Studio / Compass / Pulse / Loom**
- **Kriteria lolos:** Mudah diingat, terdengar profesional di slide presentasi & portofolio GitHub, dan tetap relevan untuk IELTS, LPDP, maupun wawancara kerja.

---

## 5. Arahan Desain Logo (*Logo Art Direction*)
- **Bentuk:** *App icon / brand mark* persegi (`1:1`), **tanpa teks kecil di dalam ikon** (karena akan tampil di ukuran **`42×42 px`** pada header web dan **`32×32 px`** pada favicon tab browser).
- **Metafora visual yang disarankan (pilih salah satu arah terbaik):**
  1. **Cadence Soundwave + Speech Bubble:** 3–4 garis gelombang suara geometris yang membentuk siluet balon percakapan atau huruf inisial brand.
  2. **Rhythm / Metronome Wave:** Lengkungan ritme suara lembut yang melambangkan *flow* berbicara tanpa jeda ragu.
  3. **Editorial Monogram:** Huruf awal nama brand yang dipadukan secara halus dengan aksen gelombang suara (*minimalist negative space*).
- **Gaya visual:** Flat modern geometric vector, garis tegas & seimbang, sudut membulat lembut (*rounded corners* serasi dengan `border-radius: 12px`), latar ikon solid hangat (mis. `#2e1b10` deep espresso atau `#f4e1be` warm parchment dengan aksen `#d8291b` terracotta & `#c6863a` gold), **tanpa efek 3D glossy, tanpa bayangan ramai, tanpa ikon mikrofon klasik**.

---

## 6. Prompt Siap Pakai untuk Gemini

### Prompt A — Brainstorm Nama Produk & Tagline
> Copy-paste prompt ini ke Gemini (sambil melampirkan file ini):

```text
Berdasarkan brief produk di atas, buatkan 10 kandidat nama brand yang modern, mudah diingat, dan terasa seperti produk SaaS edukasi/studio berbicara kelas atas (bukan nama generik seperti "English Speaking Coach" atau "SpeakAI").

Untuk setiap kandidat, berikan:
1. Nama Brand (1–2 kata, mudah diucapkan user Indonesia & internasional)
2. Tagline singkat (maks. 6 kata dalam Bahasa Inggris)
3. Makna / alasan kenapa cocok dengan konsep tempo bicara 120–150 WPM, IELTS, LPDP, & Job Interview
4. Ide simbol logo minimalis (tanpa ikon mikrofon klise) yang cocok untuk nama tersebut

Lalu pilih Top 3 rekomendasi terbaikmu.
```

### Prompt B — Generate Logo di Gemini (Setelah Memilih Nama)
> Ganti `[NAMA_BRAND]` dan `[SIMBOL_PILIHAN]` sesuai pilihanmu dari Prompt A:

```text
Design a minimalist, modern square (1:1) app logo icon for "[NAMA_BRAND]", a warm editorial AI English speaking fluency coach (for IELTS, scholarship, and job interviews).

Visual concept: [SIMBOL_PILIHAN — e.g., an abstract geometric soundwave seamlessly forming a subtle speech bubble / letter monogram with balanced rhythmic cadence bars].

Style & composition:
- Flat geometric vector emblem, crisp shapes, generous padding, centered composition, legible even at 32x32 px favicon size.
- Warm editorial color palette: deep espresso background (#2e1b10) with warm cream (#f6efe2), soft amber gold (#e0a85c), and a subtle terracotta accent (#d8291b).
- Clean, calm, intelligent aesthetic inspired by Notion, Claude, and modern audio studios.

Strict negative constraints:
- NO classic microphone icon, NO headphones, NO neon cyberpunk glow, NO 3D glossy gradients, NO busy textures, NO small text or watermarks inside the icon.
```

---

## 7. Cara Pasang Logo & Nama Baru ke Aplikasi
1. Simpan hasil logo dari Gemini (crop kotak `1:1`, format PNG/SVG/WebP) ke:
   `assets/logo.png`
2. `streamlit_app.py` sudah otomatis mendeteksi `assets/logo.png` untuk **logo header (`42×42 px`)** sekaligus **favicon tab browser**!
3. Ubah konstanta `APP_NAME` (dan opsional `APP_SUBTITLE`) di bagian atas `streamlit_app.py` sesuai nama baru yang kamu pilih.
4. *(Jika pakai format `.png`, sudah tidak ter-ignore oleh `.gitignore` sehingga langsung ikut ter-commit ke Streamlit Cloud.)*
