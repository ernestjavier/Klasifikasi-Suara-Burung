"""Tabel 1 dan grafik EDA dari data asli (manifest/split + hasil 01_ekstrak_fitur.py)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analisis" / "hasil"
SP = json.loads((ROOT / "aplikasi" / "artefak" / "species.json").read_text(encoding="utf-8"))
DUPLIKAT = {"murai_batu_242", "perkutut_155", "perkutut_156", "pleci_185"}  # dua pasang file identik beda label
F = "DejaVu Serif"


def main():
    rek = pd.read_csv(OUT / "rekaman.csv")
    classes = sorted(rek.species.unique())
    rek["duplikat"] = rek.recording_id.isin(DUPLIKAT)
    bersih = rek[~rek.duplikat]
    rows = []
    for i, c in enumerate(classes):
        d = bersih[bersih.species == c]
        rows.append({
            "No": i + 1, "Nama Lokal": SP[c]["nama_lokal"], "Nama Ilmiah": SP[c]["nama_ilmiah"], "Kode Label": i,
            "Jumlah Rekaman": len(d), "Durasi Min (s)": d.durasi_s.min(), "Durasi Maks (s)": d.durasi_s.max(),
            "Median Durasi (s)": d.durasi_s.median(), "Total Durasi (menit)": d.durasi_s.sum() / 60,
            "Jumlah Segmen": int(d.n_segmen.sum()), "Rekaman Tanpa Segmen": int((d.n_segmen == 0).sum()),
            "Latih": int((d.subset == "train").sum()), "Uji": int((d.subset == "test").sum()),
        })
    t1 = pd.DataFrame(rows)
    t1.to_csv(OUT / "tabel1.csv", index=False)
    print(t1.to_string())
    print("TOTAL rekaman", len(bersih), "segmen", int(bersih.n_segmen.sum()),
          "durasi total jam", round(bersih.durasi_s.sum() / 3600, 2),
          "sr asli", bersih.sr_asli.unique().tolist())
    print("semua 2000: segmen", int(rek.n_segmen.sum()), "train seg", int(rek[rek.subset == 'train'].n_segmen.sum()),
          "test seg", int(rek[rek.subset == 'test'].n_segmen.sum()))

    lab = [SP[c]["nama_lokal"] for c in classes]
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.6))
    axs[0].bar(lab, t1["Jumlah Rekaman"], color="#7aa995")
    axs[0].set_title("(a) Jumlah rekaman per spesies", family=F)
    ax2 = axs[1]
    ax2.bar(lab, t1["Jumlah Segmen"], color="#1f5f4a")
    ax2.set_title("(b) Jumlah segmen 4 detik per spesies", family=F)
    for ax, col in ((axs[0], "Jumlah Rekaman"), (ax2, "Jumlah Segmen")):
        ax.tick_params(axis="x", rotation=45)
        for lbl in ax.get_xticklabels():
            lbl.set_ha("right")
        for x, v in enumerate(t1[col]):
            ax.text(x, v, str(v), ha="center", va="bottom", fontsize=8)
        ax.set_ylabel("Jumlah")
    fig.tight_layout(); fig.savefig(OUT / "eda_distribusi_kelas.png", dpi=200); plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 4.6))
    data = [bersih[bersih.species == c].durasi_s.values for c in classes]
    ax.boxplot(data, tick_labels=lab, showfliers=True, flierprops={"markersize": 3})
    ax.set_yscale("log")
    ax.set_ylabel("Durasi rekaman (detik, skala log)")
    ax.axhline(2, color="#c0392b", ls="--", lw=1)
    ax.text(len(lab) + 0.4, 2, "2 detik", color="#c0392b", va="center", fontsize=8)
    ax.set_title("Sebaran durasi rekaman per spesies", family=F)
    ax.tick_params(axis="x", rotation=45)
    for lbl in ax.get_xticklabels():
        lbl.set_ha("right")
    fig.tight_layout(); fig.savefig(OUT / "eda_durasi.png", dpi=200); plt.close(fig)


if __name__ == "__main__":
    main()
