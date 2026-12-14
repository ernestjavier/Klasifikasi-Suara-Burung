"""Backend FastAPI aplikasi Pengenal Suara Burung.

Jalankan dari folder aplikasi:
    python -m uvicorn backend.main:app --port 8000
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .inferensi import CONFIG, SPECIES, GagalDecode, Model, TidakAdaKicauan

FRONTEND = Path(__file__).resolve().parents[1] / "frontend"
MAKS_BYTE = int(CONFIG["ukuran_maks_mb"]) * 1024 * 1024
FORMAT = set(CONFIG["format_didukung"])
STATE: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    STATE["model"] = Model()  # artefak dimuat sekali saat server mulai
    yield


app = FastAPI(title="Pengenal Suara Burung", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=FRONTEND), name="static")


@app.get("/")
def halaman_utama():
    return FileResponse(FRONTEND / "index.html")


@app.get("/api/health")
def health():
    m = STATE.get("model")
    return {"status": "ok" if m else "memuat", "model": "Hybrid KNN-XGBoost", "jumlah_kelas": len(m.classes) if m else 0}


@app.get("/api/species")
def species():
    m = STATE["model"]
    return [{"label": k, **SPECIES[k]} for k in m.classes]


@app.post("/api/predict")
async def predict(file: UploadFile = File(...)):
    nama = file.filename or "rekaman"
    ext = Path(nama).suffix.lower()
    if not ext and file.content_type:  # rekaman mikrofon dari browser
        ext = {"audio/webm": ".webm", "audio/ogg": ".ogg", "audio/mp4": ".m4a", "audio/wav": ".wav"}.get(
            file.content_type.split(";")[0], "")
    if ext not in FORMAT:
        raise HTTPException(415, "Format tidak didukung. Gunakan WAV, MP3, FLAC, OGG, atau M4A.")
    data = await file.read(MAKS_BYTE + 1)
    if len(data) > MAKS_BYTE:
        raise HTTPException(413, f"Ukuran file melebihi {CONFIG['ukuran_maks_mb']} MB.")
    try:
        return STATE["model"].prediksi(data, ext, nama)
    except TidakAdaKicauan:
        raise HTTPException(422, "Tidak ada kicauan yang terdeteksi setelah bagian hening dibuang.")
    except GagalDecode:
        raise HTTPException(415, "File tidak dapat dibaca sebagai audio.")
