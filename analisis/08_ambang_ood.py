"""Tentukan ambang keyakinan dari skor top-1 aplikasi:
  - in-distribution: 400 rekaman uji (api_uji.csv)
  - OOD: rekaman spesies di luar 10 kelas (api_ood.csv)
Ambang dipilih dari grid 0,30-0,90 (langkah 0,05) yang memaksimalkan
J = (rekaman uji yang diterima) + (rekaman OOD yang ditolak) - 1.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "analisis" / "hasil"


def main():
    idd = pd.read_csv(OUT / "api_uji.csv")
    idd = idd[idd.status_http == 200]
    ood = pd.read_csv(OUT / "api_ood.csv")
    ood_ok = ood[ood.status_http == 200]
    s_id, s_ood = idd.skor_top1.values, ood_ok.skor_top1.values
    benar = (idd.top1 == idd.label).values
    rows = []
    for t in np.round(np.arange(0.30, 0.901, 0.05), 2):
        acc = s_id >= t
        rows.append({"ambang": t, "uji_diterima": acc.mean(), "ood_ditolak": (s_ood < t).mean(),
                     "akurasi_yang_diterima": benar[acc].mean() if acc.any() else np.nan,
                     "benar_tetapi_ditolak": (benar & ~acc).mean()})
    g = pd.DataFrame(rows)
    g["J"] = g.uji_diterima + g.ood_ditolak - 1
    best = g.loc[g.J.idxmax()]
    g.to_csv(OUT / "ambang_grid.csv", index=False)
    hasil = {"ambang": float(best.ambang), "n_uji": int(len(s_id)), "n_ood": int(len(s_ood)),
             "n_ood_tanpa_segmen": int((ood.status_http == 422).sum()),
             "uji_diterima": float(best.uji_diterima), "ood_ditolak": float(best.ood_ditolak),
             "akurasi_yang_diterima": float(best.akurasi_yang_diterima),
             "median_skor_uji": float(np.median(s_id)), "median_skor_ood": float(np.median(s_ood)),
             "median_skor_uji_benar": float(np.median(s_id[benar])), "median_skor_uji_salah": float(np.median(s_id[~benar])),
             "ood_top1": ood_ok.top1.value_counts().to_dict()}
    (OUT / "ambang.json").write_text(json.dumps(hasil, indent=2), encoding="utf-8")
    print(g.to_string()); print(json.dumps(hasil, indent=2))

    fig, ax = plt.subplots(figsize=(8, 3.8))
    bins = np.linspace(0, 1, 21)
    ax.hist(s_id[benar], bins, alpha=.75, label="Rekaman uji, prediksi benar", color="#1f5f4a")
    ax.hist(s_id[~benar], bins, alpha=.75, label="Rekaman uji, prediksi salah", color="#d98a4e")
    ax.hist(s_ood, bins, alpha=.85, label="Spesies di luar 10 kelas (OOD)", color="#6c7a89", histtype="step", lw=2)
    ax.axvline(best.ambang, color="#c0392b", ls="--")
    ax.text(best.ambang + 0.01, ax.get_ylim()[1] * 0.9, f"ambang {best.ambang:.2f}".replace(".", ","), color="#c0392b", fontsize=9)
    ax.set_xlabel("Skor tertinggi (rata-rata probabilitas segmen)"); ax.set_ylabel("Jumlah rekaman")
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout(); fig.savefig(OUT / "ambang_ood.png", dpi=200); plt.close(fig)


if __name__ == "__main__":
    main()
