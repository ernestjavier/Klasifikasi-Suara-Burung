"""Ringkas hasil uji aplikasi (api_uji.csv, api_validasi.csv, api_ood.csv) untuk Tabel 11 dan Bagian 6.
Keluaran: hasil/ringkasan_aplikasi.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analisis" / "hasil"
SP = json.loads((ROOT / "aplikasi" / "artefak" / "species.json").read_text(encoding="utf-8"))
NAMA_OOD = {
    "burung_gereja_erasia": "Burung Gereja Erasia (Passer montanus)",
    "burung_gereja_rumah": "Burung Gereja Rumah (Passer domesticus)",
    "cucak_kutilang": "Cucak Kutilang (Pycnonotus aurigaster)",
    "tekukur": "Tekukur (Streptopelia chinensis)",
    "bondol_peking": "Bondol Peking (Lonchura punctulata)",
    "cabai_jawa": "Cabai Jawa (Dicaeum trochileum)",
}


def main():
    classes = sorted(SP)
    ev = pd.read_csv(OUT / "prediksi_skrip_evaluasi.csv")
    api = pd.read_csv(OUT / "api_uji.csv")
    ok = api[api.status_http == 200].copy()
    P = np.vstack([[json.loads(s)[c] for c in classes] for s in ok.probabilitas])
    y = np.array([classes.index(l) for l in ok.label])
    pred = P.argmax(1)
    m = ev.merge(ok[["recording_id", "top1", "skor_top1"]], on="recording_id", how="outer", indicator=True)
    both = m[m._merge == "both"]
    sama = int((both.prediksi == both.top1).sum())
    selisih_skor = float(np.abs(both.skor - both.skor_top1).max())
    hanya_skrip = m[m._merge == "left_only"].recording_id.tolist()
    hanya_app = m[m._merge == "right_only"].recording_id.tolist()
    n_422 = int((api.status_http == 422).sum())
    catatan = (f"dengan selisih skor maksimum {selisih_skor:.5f} pada rekaman yang sama, yang berasal dari "
               "pembulatan skor pada respons JSON. ").replace(".", ",", 1)
    if hanya_skrip or hanya_app:
        catatan += (f"Rekaman yang hanya diprediksi skrip: {len(hanya_skrip)}, hanya oleh aplikasi: {len(hanya_app)}. ")
    catatan += f"Sebanyak {n_422} rekaman uji ditolak aplikasi karena tidak ada kicauan, sama dengan rekaman tanpa segmen pada skrip."
    w = ok.waktu_proses_s.values
    uji = {
        "n": int(len(both)), "sama": sama, "kesesuaian": sama / len(both), "selisih_skor_maks": selisih_skor,
        "hanya_skrip": hanya_skrip, "hanya_app": hanya_app, "n_422": n_422,
        "accuracy": accuracy_score(y, pred), "balanced_accuracy": balanced_accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, average="macro"),
        "roc_auc_ovr": roc_auc_score(y, P, multi_class="ovr", average="macro", labels=list(range(len(classes)))),
        "waktu_rata": float(w.mean()), "waktu_median": float(np.median(w)),
        "waktu_klien_rata": float(ok.waktu_klien_s.mean()), "durasi_rata": float(ok.durasi_s.mean()),
        "catatan_konsistensi": catatan,
    }

    va = pd.read_csv(OUT / "api_validasi.csv")
    vok = va[va.status_http == 200]
    top1 = int((vok.top1 == vok.label).sum())
    top3 = int(sum(l in t.split("|") for l, t in zip(vok.label, vok.top3)))
    n = int(len(va))
    salah = vok[vok.top1 != vok.label]
    sal_txt = "; ".join(f"{SP[a]['nama_lokal']} → {SP[b]['nama_lokal']}" for a, b in zip(salah.label, salah.top1))
    tolak = va[va.status_http != 200]
    catatan_v = ""
    if len(tolak):
        catatan_v += (f"Sebanyak {len(tolak)} rekaman ditolak karena tidak ada kicauan setelah bagian hening dibuang "
                      "dan dihitung sebagai salah. ")
    if sal_txt:
        catatan_v += f"Kesalahan peringkat pertama: {sal_txt}."
    acc_v, acc_t = top1 / n, uji["accuracy"]
    banding = "lebih rendah dari" if acc_v < acc_t - 0.05 else ("lebih tinggi dari" if acc_v > acc_t + 0.05 else "sebanding dengan")
    validasi = {"n": n, "per_spesies": int(va.label.value_counts().max()), "top1": top1, "top3": top3,
                "ditolak": int(len(tolak)), "tidak_dikenali": int((vok.dikenali == False).sum()),  # noqa: E712
                "catatan": catatan_v, "banding": banding,
                "waktu_rata": float(vok.waktu_proses_s.mean())}

    od = pd.read_csv(OUT / "api_ood.csv")
    labs = sorted(od.label.unique())
    nama = sorted({NAMA_OOD.get(l, l) for l in labs})
    ood = {"n": int(len(od)), "n_spesies": len(nama), "daftar": ", ".join(nama),
           "ditolak_422": int((od.status_http == 422).sum())}
    hasil = {"uji": uji, "validasi": validasi, "ood": ood}
    (OUT / "ringkasan_aplikasi.json").write_text(json.dumps(hasil, indent=2, ensure_ascii=False, default=float),
                                                 encoding="utf-8")
    print(json.dumps(hasil, indent=2, ensure_ascii=False, default=float))


if __name__ == "__main__":
    main()
