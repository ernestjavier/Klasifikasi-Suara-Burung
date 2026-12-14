# Proyek: Klasifikasi Spesies Burung Berdasarkan Suara (MFCC + Late Fusion)

Proyek kelompok mata kuliah Machine Learning (Project-Based Learning), S1 Informatika, Universitas Pignatelli Triputra, semester 5.
Judul laporan: **Klasifikasi Spesies Burung Berdasarkan Fitur Akustik MFCC dengan Perbandingan KNN, XGBoost, SVM, dan Class-Based Late Fusion**.

Tim: Bening Radiktya (ketua, 243016024), M Ernest Javier (243016022), Damasus Sapri C (243016008), Yosephina Ota (243016004).
Pengguna yang bekerja denganmu: Ernest. Gunakan **bahasa Indonesia** untuk percakapan, komentar kode, dan teks laporan.

## Aturan utama

1. **Laporan adalah acuan.** File `docs/LaporanBurung_Revisi4.docx` sudah final untuk Bagian 1–6, kecuali bagian bertanda kuning. Aplikasi harus dibangun persis sesuai Bagian 5. Jika implementasi terpaksa berbeda dari laporan (stack, endpoint, aturan validasi, alur), beri tahu Ernest dan perbarui teks laporan agar keduanya tetap cocok.
2. **Jangan mengarang angka.** Bagian bertanda kuning di laporan (hasil uji aplikasi, ambang OOD, Tabel 1) hanya boleh diisi dari hasil run atau data asli.
3. **Fitur di aplikasi harus identik dengan fitur saat training.** Pakai satu modul preprocessing dan ekstraksi fitur yang diimpor oleh skrip training dan backend (mencegah training-serving skew).
4. Mengedit `.docx`: unpack, edit `word/document.xml`, zip lagi, validasi, lalu render ke PDF untuk dicek. Jangan menulis ulang dokumen dari nol.

## Pembaruan 14 Desember 2026 (malam)

- Laporan terbaru: `docs/LaporanBurung_Revisi5.docx` (+ PDF), dibangun oleh `docs/revisi/revisi_laporan.py` dari Revisi4 + angka di `analisis/hasil/`. Semua kuning sudah terisi dari hasil run.
- Model aplikasi = `model.joblib`, **hybrid KNN→XGBoost (stacking)**, bukan late fusion. Dilatih pada split 80/20 seed 42 tim (1.600 rekaman); data asli dari **GBIF** (WAV 16 kHz), bukan API xeno-canto.
- Aplikasi ada di `aplikasi/` (FastAPI + HTML/JS), mengimpor `src` tim dari `KIcauv3/klasifikasi_suara_burung`. Ambang keyakinan 0,65 (dari uji OOD).
- Skrip analisis `analisis/01–12_*.py`; hasil di `analisis/hasil/`.
- Bagian "Status saat ini" di bawah adalah kondisi sebelum pembaruan ini.

## Status saat ini (14 Desember 2026)

- Bagian 1–4 laporan: selesai (data, preprocessing, model, hasil evaluasi).
- Bagian 5 (Desain dan Implementasi Aplikasi): rancangan selesai di laporan, **aplikasi belum dibuat**.
- Bagian 6 (Pengujian dan Analisis): skenario uji sudah ditulis; **Tabel 9 dan Tabel 10 kolom hasil masih kosong**.
- Kode training (Skenario A dan B) ada di repositori/folder tim, bukan di paket ini. Cari modul preprocessing dan ekstraksi fitur di sana sebelum menulis backend.
- Script lama berbasis YouTube (`01_download_youtube.py`, `bird_config.py`, dst.) sudah **tidak dipakai**. Data sekarang dari xeno-canto.

## Data

- Sumber: xeno-canto.org (API v3, butuh API key). 1.996 rekaman, 10 spesies (±200 per spesies), 12.885 segmen 4 detik setelah preprocessing. Empat file duplikat berlabel beda dikeluarkan.
- 10 kelas (kode label mengikuti urutan `LabelEncoder`, cek `le.classes_`): Cinenen Pisang, Hwamei, Kacer, Kenari, Kepodang, Murai Batu, Perkutut, Pleci, Sriganti, Trucukan.
- Pelabelan tiga tahap: verifikasi rekaman → folder per spesies dibaca `os.walk` ke CSV metadata → label diturunkan ke segmen (cek manual 20 segmen acak per kelas).
- Pembagian data per rekaman, 15% rekaman per kelas sebagai hold-out, diulang 5 seed (42, 43, ...). Data tidak memuat info perekam.

## Pipeline Skenario A (pipeline utama, dipakai aplikasi)

1. Resample 22.050 Hz mono.
2. Band-pass Butterworth orde 4, 500 Hz–10 kHz.
3. Reduksi noise spectral gating (noisereduce).
4. Buang bagian sinyal > 30 dB di bawah puncak rekaman; rekaman dengan sisa sinyal < 2 detik dibuang.
5. Segmen 4 detik, overlap 50%; segmen dengan RMS < 10% RMS rekaman dibuang; potongan terakhir ≥ 2 detik dipad ke 4 detik.
6. Normalisasi puncak per segmen.
7. Fitur: 20 MFCC (64 mel, n_fft 2048, hop 512) + delta + delta-delta + fitur spektral dan temporal, tiap deret diringkas 6 statistik → **432 fitur per segmen**.
8. StandardScaler di dalam pipeline untuk KNN dan SVM (fit hanya pada data latih).

Skenario B (mengikuti jurnal rujukan secara ketat, 140 fitur per rekaman) kalah 0,175–0,214 macro F1 dan hanya dipakai sebagai pembanding.

## Model

- KNN: weights='distance'; hasil tuning k = 15–21, metric manhattan.
- XGBoost: multi:softprob, max_depth 3 (hasil tuning), learning_rate 0.1, subsample 0.8, colsample_bytree 0.8, early stopping 30 (410–498 pohon), class weight balanced.
- SVM: RBF, gamma='scale', C = 1 atau 100 (selisih CV < 0,002), class weight balanced, dikalibrasi `CalibratedClassifierCV` sigmoid 5-fold.
- **Class-based late fusion (Xie et al., 2019):** tiap model memprediksi satu kelas; skor sebuah kelas = jumlah probabilitas posterior dari model-model yang memilih kelas itu; kelas dengan skor tertinggi = keputusan. Tanpa parameter terlatih.
- Tingkat rekaman: skor seluruh segmen satu rekaman dirata-rata.

Hasil hold-out tingkat rekaman, Skenario A (rata-rata 2 dari 5 pengulangan; 3 pengulangan sisanya belum selesai):

| Model | Accuracy | Macro F1 | ROC-AUC |
|---|---|---|---|
| KNN | 0,649 | 0,649 | 0,926 |
| XGBoost | 0,779 | 0,777 | 0,966 |
| SVM | 0,751 | 0,745 | 0,955 |
| Late Fusion | 0,781 | 0,779 | 0,965 |

Tingkat segmen late fusion: macro F1 0,653. Spesies tersulit: Kacer dan Kepodang (F1 0,66–0,71). Kesalahan tersering: Kacer → Kenari, Kepodang → Murai Batu / Hwamei.

## Spesifikasi aplikasi (Bagian 5 laporan)

Diagram: `docs/figures/arsitektur.png`. Mockup: `docs/mockup/mockup.html` (dua halaman: unggah/rekam dan hasil) — pakai sebagai titik awal frontend.

- **Stack:** Python 3.11, FastAPI + Uvicorn, ffmpeg, librosa, noisereduce, SciPy, scikit-learn, XGBoost, joblib, Matplotlib. Frontend HTML, CSS, JavaScript murni (Fetch API, MediaRecorder API), disajikan oleh FastAPI.
- **Artefak:** `knn_pipeline.joblib`, `xgboost.joblib`, `svm_calibrated.joblib`, `label_encoder.joblib`, `config.json` (sr, panjang/overlap segmen, ambang hening, ambang keyakinan), `species.json` (nama lokal, nama ilmiah, deskripsi singkat). Dimuat sekali saat server mulai. Model final dilatih ulang pada seluruh dataset dengan hyperparameter hasil tuning.
- **Endpoint:**
  - `GET /` halaman utama
  - `GET /api/health` status server
  - `GET /api/species` daftar 10 spesies
  - `POST /api/predict` (multipart/form-data, field file; parameter opsional `model` = `fusion` | `xgboost`, default `fusion`)
- **Validasi:** format WAV, MP3, FLAC, OGG, M4A (dan WebM dari perekaman browser); maksimal 20 MB; pesan kesalahan untuk format tidak didukung, file > 20 MB, dan rekaman tanpa kicauan setelah bagian hening dibuang.
- **Alur prediksi:** decode ke WAV mono 22.050 Hz (ffmpeg) → preprocessing Skenario A → 432 fitur per segmen → probabilitas KNN, XGBoost, SVM → late fusion per segmen → rata-rata seluruh segmen → 3 spesies teratas → bandingkan skor tertinggi dengan ambang keyakinan (status "tidak dikenali" bila di bawah ambang, tetap tampilkan 3 kandidat).
- **Respons JSON:** tiga spesies teratas (label, nama lokal, nama ilmiah, skor), status dikenali, durasi, jumlah segmen, model, waktu proses, spektrogram (PNG base64).

## Pengujian yang harus dijalankan setelah aplikasi jadi (Bagian 6)

- **Tabel 9 (black-box, 9 skenario):** unggah WAV Kenari; MP3 dan M4A; file .txt/.jpg; file > 20 MB; rekaman hening 10 detik; rekam mikrofon ±15 detik; spesies di luar 10 kelas → "tidak dikenali"; daftar spesies dari `/api/species`; tampilan di browser ponsel. Isi kolom Hasil dan Status.
- **Validasi prediksi:** 2 rekaman xeno-canto baru per spesies (total 20) yang XC ID-nya tidak ada di dataset; laporkan akurasi peringkat pertama dan tiga teratas.
- **Tabel 10:**
  - Uji konsistensi: jalankan backend dengan model seed 42 (dilatih 85% data), kirim semua rekaman uji seed 42 lewat `/api/predict`, bandingkan dengan prediksi skrip evaluasi. Harus identik.
  - Isi accuracy, balanced accuracy, macro F1, ROC-AUC "Di Aplikasi", kesesuaian prediksi (%), akurasi top-1 dan top-3 rekaman baru, rata-rata waktu proses per rekaman.
- **Pengujian OOD:** rekaman spesies di luar 10 kelas untuk menentukan ambang keyakinan, lalu isi nilainya di Bagian 5 langkah 4.

## Sisa pekerjaan laporan

- Tabel 1 (nama lokal, nama ilmiah, jumlah rekaman, rentang durasi, negara) masih "...".
- Hasil EDA (grafik distribusi kelas dan durasi) belum ada.
- Kriteria seleksi di Asal Dataset masih bertanda kuning (kualitas, tipe suara, batas rekaman per kelas).
- Selesaikan 3 pengulangan Skenario A yang tersisa, perbarui Tabel 2, 3, 6, 7 dan angka di Analisis, Model Final, Bagian 6, dan Kesimpulan.
- Status jadwal minggu 13–16 di Bagian 8.
- Daftar pustaka APA 7 (gaya keluaran Mendeley); rujukan alur utama: Suwita et al. (2026, JUTIM) dan Xie et al. (2019, IEEE Access).
