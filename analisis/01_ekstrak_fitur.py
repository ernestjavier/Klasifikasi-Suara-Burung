"""Ekstraksi fitur 432 dimensi untuk seluruh 2.000 rekaman memakai modul tim yang sama
dengan training (signal_to_segments + extract_features) dan konfigurasi yang tersimpan
di dalam model.joblib. Hasil: analisis/hasil/fitur_segmen.npz dan rekaman.csv.

Jalankan dari folder ML:
    python analisis/01_ekstrak_fitur.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parents[1]
TEAM = ROOT / "KIcauv3" / "klasifikasi_suara_burung"
sys.path.insert(0, str(TEAM))

from src.data.preprocess import signal_to_segments  # noqa: E402
from src.features.extractors import extract_features  # noqa: E402
from src.utils.audio_io import load_audio  # noqa: E402

OUT = ROOT / "analisis" / "hasil"
OUT.mkdir(parents=True, exist_ok=True)


def proses(row: dict, pre: dict, bp: dict, fcfg: dict):
    # path di split.csv absolut ke laptop pembuatnya; cari ulang relatif ke folder repo
    y, sr0 = load_audio(str(ROOT / "KIcauv3" / "dataset" / row["species"] / f"{row['recording_id']}.wav"), mono=True)
    dur = len(y) / sr0
    segs, sr = signal_to_segments(y, sr0, pre, bp)
    X = np.vstack([extract_features(s, sr, fcfg)[1] for _, s in segs]) if segs else np.zeros((0, 432), np.float32)
    return row["recording_id"], dur, sr0, X


def main():
    bundle = joblib.load(ROOT / "model-dama" / "model.joblib")
    cfg = bundle["config"]
    split = pd.read_csv(TEAM / "data" / "split.csv")
    rows = split.to_dict("records")
    t0 = time.time()
    res = Parallel(n_jobs=-1, verbose=5)(
        delayed(proses)(r, cfg["preprocess"], bundle["bandpass"], cfg["features"]) for r in rows
    )
    print(f"selesai {time.time() - t0:.0f} detik")
    meta, Xs, recs = [], [], []
    for (rid, dur, sr0, X), r in zip(res, rows):
        meta.append({"recording_id": rid, "species": r["species"], "subset": r["subset"],
                     "fold": r["fold"], "durasi_s": round(dur, 3), "sr_asli": sr0, "n_segmen": len(X)})
        Xs.append(X)
        recs += [rid] * len(X)
    pd.DataFrame(meta).to_csv(OUT / "rekaman.csv", index=False)
    np.savez_compressed(OUT / "fitur_segmen.npz", X=np.vstack(Xs), rec=np.array(recs))
    print("total segmen:", sum(len(x) for x in Xs))


if __name__ == "__main__":
    main()
