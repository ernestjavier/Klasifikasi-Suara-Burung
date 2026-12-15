# Pengenal Suara Burung (prototipe)

Aplikasi web sesuai Bagian 5 laporan. Backend FastAPI memuat `model-dama/model.joblib` (hybrid KNN–XGBoost) satu kali saat server mulai. Preprocessing dan ekstraksi fitur diimpor langsung dari kode training tim (`KIcauv3/klasifikasi_suara_burung/src`), sehingga fitur di aplikasi identik dengan fitur saat training.

## Menjalankan

Kebutuhan: Python 3.12 (diuji pada 3.12.10), ffmpeg di PATH.

```bash
pip install -r aplikasi/requirements.txt
```

Dari folder `ML`:

```bash
python -m uvicorn backend.main:app --app-dir aplikasi --port 8000
```

Buka http://localhost:8000.

## Struktur

| Path | Isi |
|---|---|
| `backend/main.py` | Endpoint `GET /`, `GET /api/health`, `GET /api/species`, `POST /api/predict` |
| `backend/inferensi.py` | Decode audio, panggil modul preprocessing/fitur tim, prediksi, spektrogram |
| `artefak/config.json` | Path model, batas ukuran, format, ambang hening, ambang keyakinan |
| `artefak/species.json` | Nama lokal, nama ilmiah, deskripsi singkat 10 spesies |
| `frontend/` | HTML, CSS, JavaScript (Fetch API, MediaRecorder API) |

## Respons `POST /api/predict`

`top3` (label, nama lokal, nama ilmiah, deskripsi, skor), `dikenali`, `ambang_keyakinan`, `durasi_s`, `jumlah_segmen`, `model`, `probabilitas` (10 kelas), `spektrogram_png` (base64), `waktu_proses_s`.

Kode galat: 415 (format tidak didukung / gagal didekode), 413 (file > 20 MB), 422 (tidak ada kicauan setelah bagian hening dibuang).
