"""Evaluasi model.joblib (hybrid KNN-XGBoost) pada 400 rekaman uji split.csv.
Butuh keluaran 01_ekstrak_fitur.py. Hasil ke analisis/hasil/.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)

ROOT = Path(__file__).resolve().parents[1]
TEAM = ROOT / "KIcauv3" / "klasifikasi_suara_burung"
sys.path.insert(0, str(TEAM))
OUT = ROOT / "analisis" / "hasil"
sys.path.insert(0, str(ROOT / "aplikasi" / "backend"))

DUPLIKAT = {"murai_batu_242", "perkutut_155", "perkutut_156", "pleci_185"}
NAMA = {k: v["nama_lokal"] for k, v in json.loads((ROOT / "aplikasi" / "artefak" / "species.json").read_text(encoding="utf-8")).items()}


def metrik(y, P, C):
    pred = P.argmax(1)
    top3 = np.argsort(-P, 1)[:, :3]
    return {
        "n": int(len(y)),
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "macro_precision": precision_score(y, pred, average="macro", zero_division=0),
        "macro_recall": recall_score(y, pred, average="macro", zero_division=0),
        "macro_f1": f1_score(y, pred, average="macro", zero_division=0),
        "weighted_f1": f1_score(y, pred, average="weighted", zero_division=0),
        "roc_auc_ovr": roc_auc_score(y, P, multi_class="ovr", average="macro", labels=list(range(C))),
        "top3_accuracy": float(np.mean([y[i] in top3[i] for i in range(len(y))])),
    }


def plot_cm(cm, labels, title, path):
    n = len(labels)
    norm = cm / np.clip(cm.sum(1, keepdims=True), 1, None)
    fig, ax = plt.subplots(figsize=(7.2, 6.4))
    im = ax.imshow(norm, cmap="Greens", vmin=0, vmax=1)
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=9); ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("Prediksi"); ax.set_ylabel("Label sebenarnya"); ax.set_title(title, fontsize=11)
    for i in range(n):
        for j in range(n):
            if cm[i, j]:
                ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=8,
                        color="white" if norm[i, j] > 0.5 else "black")
    fig.colorbar(im, fraction=0.046, pad=0.04)
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def main():
    b = joblib.load(ROOT / "model-dama" / "model.joblib")
    model, classes = b["model"], list(b["classes"])
    try:
        model.xgb_.model_.set_params(device="cpu")
    except Exception:
        pass
    C = len(classes)
    rek = pd.read_csv(OUT / "rekaman.csv")
    z = np.load(OUT / "fitur_segmen.npz", allow_pickle=True)
    X, rec = z["X"], z["rec"]
    sp = dict(zip(rek.recording_id, rek.species))
    sub = dict(zip(rek.recording_id, rek.subset))
    te = np.array([sub[r] == "test" for r in rec])
    y_seg = np.array([classes.index(sp[r]) for r in rec[te]])

    t0 = time.time()
    P = model.predict_proba(np.nan_to_num(X[te]))
    t_pred = time.time() - t0
    knn_P = model.knn_gen_.transform(np.nan_to_num(X[te]))[:, :C]

    ids = pd.unique(rec[te])
    Pr = np.vstack([P[rec[te] == r].mean(0) for r in ids])
    Kr = np.vstack([knn_P[rec[te] == r].mean(0) for r in ids])
    y_rec = np.array([classes.index(sp[r]) for r in ids])

    uji = rek[rek.subset == "test"]
    hasil = {
        "rekaman_uji_total": int(len(uji)),
        "rekaman_uji_tanpa_segmen": int((uji.n_segmen == 0).sum()),
        "rekaman_uji_tanpa_segmen_per_spesies": uji[uji.n_segmen == 0].species.value_counts().to_dict(),
        "segmen_uji": int(te.sum()),
        "detik_prediksi_per_1000_segmen": round(t_pred / te.sum() * 1000, 3),
        "segmen": metrik(y_seg, P, C),
        "rekaman": metrik(y_rec, Pr, C),
        "rekaman_tanpa_duplikat": metrik(y_rec[~np.isin(ids, list(DUPLIKAT))], Pr[~np.isin(ids, list(DUPLIKAT))], C),
        "duplikat_di_uji": {r: classes[int(Pr[k].argmax())] for k, r in enumerate(ids) if r in DUPLIKAT},
        "komponen_knn_rekaman": metrik(y_rec, Kr, C),
        "knn_oof_acc_train": b["knn_oof_acc"],
        "knn_acc_test_segmen": float(np.mean(knn_P.argmax(1) == y_seg)),
        "xgb_best_iteration": int(model.xgb_.best_iteration_),
        "xgb_n_pohon_per_kelas": int(model.xgb_.model_.get_booster().num_boosted_rounds()),
    }
    lab = [NAMA[c] for c in classes]
    for lvl, yy, PP in (("rekaman", y_rec, Pr), ("segmen", y_seg, P)):
        pred = PP.argmax(1)
        f1 = f1_score(yy, pred, average=None, labels=list(range(C)), zero_division=0)
        pr = precision_score(yy, pred, average=None, labels=list(range(C)), zero_division=0)
        rc = recall_score(yy, pred, average=None, labels=list(range(C)), zero_division=0)
        pd.DataFrame({"spesies": lab, "precision": pr, "recall": rc, "f1": f1,
                      "n": np.bincount(yy, minlength=C)}).to_csv(OUT / f"per_spesies_{lvl}.csv", index=False)
        cm = confusion_matrix(yy, pred, labels=list(range(C)))
        pd.DataFrame(cm, index=lab, columns=lab).to_csv(OUT / f"confusion_{lvl}.csv")
        plot_cm(cm, lab, f"Confusion matrix hybrid KNN-XGBoost (tingkat {lvl})", OUT / f"confusion_{lvl}.png")
        off = [(lab[i], lab[j], int(cm[i, j])) for i in range(C) for j in range(C) if i != j and cm[i, j]]
        hasil[f"kesalahan_terbanyak_{lvl}"] = sorted(off, key=lambda t: -t[2])[:8]
    # prediksi per rekaman untuk uji konsistensi aplikasi
    pd.DataFrame({"recording_id": ids, "label": [classes[i] for i in y_rec],
                  "prediksi": [classes[i] for i in Pr.argmax(1)], "skor": Pr.max(1),
                  **{f"p_{c}": Pr[:, k] for k, c in enumerate(classes)}}).to_csv(OUT / "prediksi_skrip_evaluasi.csv", index=False)
    (OUT / "metrik_hybrid.json").write_text(json.dumps(hasil, indent=2, default=float), encoding="utf-8")
    print(json.dumps(hasil, indent=2, default=float))


if __name__ == "__main__":
    main()
