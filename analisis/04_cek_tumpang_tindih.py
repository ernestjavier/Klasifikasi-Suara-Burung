"""Cek apakah rekaman xeno-canto di KIcauv3/dataset_xc sudah ada di dataset latih (GBIF).

Dataset GBIF tidak menyimpan XC ID, jadi kecocokan diperiksa dari isi audio:
1) hash isi sampel identik, atau
2) durasi sama (selisih <= 0,05 s) DAN korelasi 10 detik pertama > 0,9.
Rekaman yang lolos keduanya dianggap baru dan boleh dipakai untuk validasi.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
DS = ROOT / "KIcauv3" / "dataset"
XC = ROOT / "KIcauv3" / "dataset_xc"
OUT = ROOT / "analisis" / "hasil"


def baca(p):
    y, sr = sf.read(str(p), dtype="int16", always_2d=True)
    return y[:, 0], sr


def main():
    meta = pd.read_csv(XC / "metadata.csv")
    rows = []
    for sp in sorted(p.name for p in XC.iterdir() if p.is_dir()):
        ds = {}
        for f in (DS / sp).glob("*.wav"):
            y, sr = baca(f)
            ds[f.name] = (hashlib.md5(y.tobytes()).hexdigest(), len(y) / sr, y[: sr * 10].astype(np.float32))
        hashes = {v[0]: k for k, v in ds.items()}
        for f in sorted((XC / sp).glob("*.wav")):
            y, sr = baca(f)
            h = hashlib.md5(y.tobytes()).hexdigest()
            dur = len(y) / sr
            cocok, alasan = hashes.get(h), "hash"
            if not cocok:
                a = y[: sr * 10].astype(np.float32)
                for k, (_, d2, b) in ds.items():
                    if abs(d2 - dur) <= 0.05:
                        n = min(len(a), len(b))
                        if n > sr and np.corrcoef(a[:n], b[:n])[0, 1] > 0.9:
                            cocok, alasan = k, "durasi+korelasi"
                            break
            rows.append({"species": sp, "file_name": f.name, "durasi_s": round(dur, 2),
                         "ada_di_dataset": bool(cocok), "cocok_dengan": cocok or "", "alasan": alasan if cocok else ""})
    df = pd.DataFrame(rows).merge(meta, on=["file_name", "species"], how="left")
    df.to_csv(OUT / "xc_vs_dataset.csv", index=False)
    print(df.groupby("species").agg(total=("file_name", "size"), sudah_ada=("ada_di_dataset", "sum")))


if __name__ == "__main__":
    main()
