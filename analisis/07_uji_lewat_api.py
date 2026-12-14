"""Kirim rekaman ke aplikasi yang sedang berjalan (POST /api/predict) dan simpan responsnya.

    python analisis/07_uji_lewat_api.py uji        # 400 rekaman uji split.csv (uji konsistensi, Tabel 10)
    python analisis/07_uji_lewat_api.py validasi   # rekaman baru GBIF (validasi top-1/top-3)
    python analisis/07_uji_lewat_api.py ood        # rekaman spesies di luar 10 kelas
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analisis" / "hasil"
URL = "http://localhost:8000/api/predict"


def kirim(path: Path) -> dict:
    t0 = time.perf_counter()
    with open(path, "rb") as fh:
        r = requests.post(URL, files={"file": (path.name, fh)}, timeout=600)
    dt = time.perf_counter() - t0
    d = r.json()
    d.pop("spektrogram_png", None)
    return {"status_http": r.status_code, "waktu_klien_s": round(dt, 2), **d}


def main(mode: str):
    if mode == "uji":
        split = pd.read_csv(ROOT / "KIcauv3" / "klasifikasi_suara_burung" / "data" / "split.csv")
        ds = ROOT / "KIcauv3" / "dataset"  # path relatif ke repo, bukan file_path absolut di split.csv
        daftar = [(ds / r.species / f"{r.recording_id}.wav", r.species, r.recording_id) for r in split[split.subset == "test"].itertuples()]
    else:
        folder = ROOT / "analisis" / ("data_validasi" if mode == "validasi" else "data_ood")
        meta = pd.read_csv(folder / "metadata.csv")
        daftar = [(folder / r.file, r.label, Path(r.file).stem) for r in meta.itertuples()]
        if mode == "ood":
            for f in sorted((ROOT / "KIcauv3" / "test_samples" / "random_bird").glob("*.wav")):
                daftar.append((f, "burung_gereja_erasia", "gbif_test_" + f.stem))
            for f in sorted((ROOT / "KicauManuk2.0" / "raw_random_bird").glob("*.mp3")):
                daftar.append((f, "burung_gereja_rumah", f.stem.split(" ")[0]))
    rows = []
    for i, (p, label, rid) in enumerate(daftar, 1):
        res = kirim(p)
        top = res.get("top3", [])
        rows.append({
            "recording_id": rid, "file": str(p), "label": label, "status_http": res["status_http"],
            "pesan": res.get("detail", ""), "top1": top[0]["label"] if top else "",
            "skor_top1": top[0]["skor"] if top else None, "top3": "|".join(t["label"] for t in top),
            "dikenali": res.get("dikenali"), "durasi_s": res.get("durasi_s"), "jumlah_segmen": res.get("jumlah_segmen"),
            "waktu_proses_s": res.get("waktu_proses_s"), "waktu_klien_s": res["waktu_klien_s"],
            "probabilitas": json.dumps(res.get("probabilitas", {})),
        })
        if i % 20 == 0 or i == len(daftar):
            print(f"{i}/{len(daftar)}", flush=True)
            pd.DataFrame(rows).to_csv(OUT / f"api_{mode}.csv", index=False)


if __name__ == "__main__":
    main(sys.argv[1])
