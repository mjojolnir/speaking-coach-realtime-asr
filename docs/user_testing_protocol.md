# UX-01 — User Testing Protocol & Google Form Questionnaire

**Target Pelaksanaan:** Dec 10–12 (Fase 3)
**Target Partisipan:** 5–6 mahasiswa / fresh graduates (persiapan IELTS, beasiswa LPDP, atau English job interview)
**Durasi per Sesi:** ±15 menit per tester (lokal di mesin demo dengan headset/mikrofon)

---

## 1. Tujuan Evaluasi (UX Goals)

1. Mengukur persepsi pengguna terhadap **kecepatan respons transkrip real-time** (*perceived latency*) saat berbicara tanpa henti.
2. Menguji apakah **highlight kuning lexical fillers**, **kartu WPM (120–150)**, dan **penghitung Long Pause ($\ge 1.5\text{s}$)** mudah dipahami dalam sekali lihat.
3. Menilai apakah **Post-Session Actionable Feedback** (dan *Progress vs Sesi Sebelumnya*) terasa relevan dan membantu perbaikan sesi berikutnya.
4. Menemukan edge-case UI, salah baca instruksi, atau masalah hardware mic sebelum Presentasi Dec 19.

---

## 2. Alur Fasilitasi Sesi (15 Menit)

### Persiapan Fasilitator (Sebelum Tester Datang)
- Pastikan server Gradio aktif (`python app.py` → `http://127.0.0.1:7860`).
- Pilih input mikrofon yang benar di dropdown **Input Mikrofon**.
- Catat kondisi ruangan (tenang vs ada ambient noise) dan siapkan link Google Form.

### Skenario Tugas Tester (Think-Aloud Ringan)
1. **Orientasi (2 menit):** Jelaskan singkat bahwa aplikasi berjalan **100% offline** untuk latihan speaking. Jangan bantu klik dulu—amati apakah tester langsung paham panel setup.
2. **Task 1 — Sesi IELTS Speaking Part 2 (3 menit):**
   - Minta tester memilih mode `IELTS Speaking Part 2`, durasi `1,5 Menit (90s)` atau `2 Menit (120s)`, memilih salah satu prompt, lalu klik **Start Practice**.
   - Setelah selesai, minta tester klik **Stop & Review** dan membaca 3 kartu feedback.
3. **Task 2 — Sesi Kedua untuk Cek Progress Diff (3 menit):**
   - Minta tester memilih mode `LPDP Scholarship Interview` atau `English Job Interview` (atau menulis *Custom Prompt* sendiri), bicara 60–90 detik dengan mencoba menjaga tempo di zona `120–150 WPM` dan mengurangi filler.
   - Klik **Stop & Review**, buka accordion **Riwayat 5 Sesi Terakhir**, dan cek kartu **Progress vs Sesi Sebelumnya**.
4. **Pengisian Google Form & Debrief Singkat (5 menit).**

### Checklist Observasi Fasilitator
- [ ] Tester berhasil memilih mode, prompt, dan memulai sesi tanpa bantuan (< 30 detik)?
- [ ] Apakah ada suku kata awal yang terpotong atau overlap kata yang mengganggu di transkrip?
- [ ] Apakah status `RECORDING` / `IDLE` dan peringatan `Target tercapai` terlihat jelas di layar?
- [ ] Apakah tester sempat menoleh ke metric cards saat sedang bicara (mengganggu konsentrasi atau justru membantu pacing)?
- [ ] Ada error Python / mic freeze / Gradio disconnect?

---

## 3. Template Pertanyaan Google Form (Siap Copy-Paste)

### Bagian A — Profil Tester
1. **Nama / Inisial** *(Short answer)*
2. **Tujuan Latihan Speaking Saat Ini** *(Multiple choice)*
   - Persiapan IELTS Speaking
   - Persiapan Wawancara Beasiswa (LPDP / lainnya)
   - Persiapan English Job Interview
   - Latihan kelancaran umum
3. **Seberapa sering berlatih English speaking secara mandiri per minggu?** *(Multiple choice: Jarang / 1–2x / 3+x)*

### Bagian B — Evaluasi Sistem (Skala Likert 1 = Sangat Tidak Setuju, 5 = Sangat Setuju)
4. **Kemudahan Memulai Sesi:** Pengaturan mode, durasi, mikrofon, dan pemilihan prompt mudah dipahami tanpa panduan panjang. *(1–5)*
5. **Akurasi Transkrip:** Kata bahasa Inggris yang saya ucapkan tertangkap cukup akurat oleh transkrip real-time. *(1–5)*
6. **Kecepatan Tampil (Latency):** Munculnya teks transkrip terasa cukup cepat dan tidak mengganggu alur berpikir saya saat berbicara. *(1–5)*
7. **Kegunaan Live Highlight & Metrik:** Highlight kuning *lexical fillers* (`actually`, `basically`, `you know`, dll.), angka **WPM**, dan **Long Pauses ($\ge 1.5\text{s}$)** membantu saya sadar kebiasaan bicara saya. *(1–5)*
8. **Kualitas Post-Session Feedback:** Saran perbaikan (termasuk perbandingan progres antar-sesi) terasa konkret dan langsung bisa dipraktikkan. *(1–5)*
9. **Keterbacaan & Kenyamanan UI:** Tampilan kartu metrik, transkrip, dan feedback nyaman dibaca (kontras jelas di tema layar saya). *(1–5)*
10. **Keinginan Menggunakan Ulang:** Saya bersedia memakai alat offline seperti ini untuk latihan rutin sebelum tes/interview asli. *(1–5)*

### Bagian C — Pertanyaan Terbuka
11. **Bagian mana yang paling membantu selama sesi latihan?** *(Paragraph)*
12. **Masalah atau hal membingungkan apa yang kamu temui (mis. kata salah transkrip, jeda tidak tercatat, tampilan kurang jelas)?** *(Paragraph)*
13. **Jika boleh menambah 1 fitur setelah versi MVP ini, fitur apa yang paling kamu butuhkan?** *(Paragraph)*
