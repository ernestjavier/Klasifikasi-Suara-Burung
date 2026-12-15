# Klasifikasi Spesies Burung dari Suara (MFCC + Hybrid KNN–XGBoost)

Proyek PBL Machine Learning, S1 Informatika semester 5, Kelompok Bening.

| Folder / file | Isi |
|---|---|
| `aplikasi/` | Aplikasi web (FastAPI + HTML/JS). Lihat `aplikasi/README.md`. |
| `model-dama/` | Model hybrid KNN–XGBoost yang dipakai aplikasi (`model.joblib`, ≈50 MB, dilatih di CPU) beserta metrik dan confusion matrix run `2026-12-14_224222_hybrid_default`. |
| `KIcauv3/klasifikasi_suara_burung/` | Pipeline training tim (`run_pipeline.py`, `src/`, `config/`). Aplikasi mengimpor `src/` dari sini. |
| `KIcauv3/01_download_data.py` | Skrip unduh dataset dari GBIF. |
| `analisis/` | Skrip evaluasi, EDA, uji aplikasi (`01`–`12`) dan ringkasan hasilnya di `analisis/hasil/`. |
| `docs/` | Laporan (`LaporanBurung_Revisi5.docx/.pdf`), gambar, skrip revisi laporan. |

Dataset (`KIcauv3/dataset/`, ±2,6 GB, 2.000 WAV) **tidak ada di repo**. Minta salinannya ke tim, atau unduh ulang dengan `KIcauv3/01_download_data.py`. Hasil unduhan ulang bisa berbeda karena isi GBIF berubah.

## Setup

Python 3.12, plus ffmpeg di PATH (`winget install Gyan.FFmpeg`).

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r aplikasi\requirements.txt
```

## Menjalankan aplikasi

Dari folder repo (yang berisi `model-dama/`):

```powershell
python -m uvicorn backend.main:app --app-dir aplikasi --port 8000
```

Buka http://localhost:8000. Hentikan dengan `Ctrl + C`.

## Mengulang analisis (butuh dataset di `KIcauv3/dataset/`)

```powershell
python analisis\01_ekstrak_fitur.py     # ±50 menit, fitur 2.000 rekaman
python analisis\02_evaluasi.py
python analisis\03_eda.py
```

Tambahan paket untuk analisis dan revisi laporan: `pip install pandas requests lxml pillow playwright`. Skrip `11` dan `12` memakai Microsoft Edge lewat Playwright. Skrip `07`, `10`, `11`, dan `12` butuh server aplikasi yang sedang berjalan.
