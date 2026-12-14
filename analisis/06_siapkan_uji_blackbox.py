"""Siapkan file uji black-box (Tabel 9) di analisis/uji_blackbox/."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analisis" / "uji_blackbox"
OUT.mkdir(parents=True, exist_ok=True)
split = pd.read_csv(ROOT / "KIcauv3" / "klasifikasi_suara_burung" / "data" / "split.csv")
rek = pd.read_csv(ROOT / "analisis" / "hasil" / "rekaman.csv")
uji = split[split.subset == "test"].merge(rek[["recording_id", "n_segmen"]], on="recording_id")


def pilih(sp, i=0):
    d = uji[(uji.species == sp) & (uji.n_segmen >= 3)].sort_values("recording_id")
    r = d.iloc[i]  # path relatif ke repo, bukan file_path absolut di split.csv
    return ROOT / "KIcauv3" / "dataset" / r.species / f"{r.recording_id}.wav"


# 1. WAV Kenari dari data uji
shutil.copy(pilih("kenari"), OUT / "01_kenari_uji.wav")
# 2. MP3 dan M4A (dari rekaman uji Murai Batu dan Trucukan)
subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(pilih("murai_batu")), "-b:a", "128k", str(OUT / "02_murai_batu_uji.mp3")], check=True)
subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(pilih("trucukan")), "-c:a", "aac", "-b:a", "128k", str(OUT / "02_trucukan_uji.m4a")], check=True)
# 3. format tidak didukung
(OUT / "03_catatan.txt").write_text("bukan file audio\n", encoding="utf-8")
shutil.copy(ROOT / "docs" / "figures" / "alur.png", OUT / "03_gambar.png")
subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(OUT / "03_gambar.png"), str(OUT / "03_gambar.jpg")], check=True)
(OUT / "03_gambar.png").unlink()
# 4. file > 20 MB (WAV 16-bit 44,1 kHz stereo, 2 menit 10 detik = ±22,9 MB)
rng = np.random.default_rng(0)
y = (rng.normal(size=(44100 * 130, 2)) * 0.05).astype(np.float32)
sf.write(OUT / "04_lebih_20mb.wav", y, 44100, subtype="PCM_16")
# 5. rekaman hening 10 detik (derau sangat lemah, puncak sekitar -60 dBFS)
z = (rng.normal(size=16000 * 10) * 0.0003).astype(np.float32)
sf.write(OUT / "05_hening_10s.wav", z, 16000, subtype="PCM_16")
for f in sorted(OUT.iterdir()):
    print(f.name, round(f.stat().st_size / 1e6, 2), "MB")
