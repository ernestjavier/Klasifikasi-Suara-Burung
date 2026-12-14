"""Inferensi model hybrid KNN-XGBoost.

Preprocessing dan ekstraksi fitur TIDAK ditulis ulang di sini: fungsi
`signal_to_segments` dan `extract_features` diimpor langsung dari kode training tim
(KIcauv3/klasifikasi_suara_burung/src), dengan konfigurasi yang tersimpan di dalam
model.joblib. Dengan begitu fitur di aplikasi identik dengan fitur saat training.
"""
from __future__ import annotations

import base64
import io
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import joblib
import numpy as np

ARTEFAK = Path(__file__).resolve().parents[1] / "artefak"
# utf-8-sig: tetap terbaca bila file disimpan editor Windows dengan BOM
CONFIG = json.loads((ARTEFAK / "config.json").read_text(encoding="utf-8-sig"))
SPECIES = json.loads((ARTEFAK / "species.json").read_text(encoding="utf-8-sig"))

_kode_tim = (ARTEFAK / CONFIG["kode_tim"]).resolve()
if str(_kode_tim) not in sys.path:
    sys.path.insert(0, str(_kode_tim))

from src.data.preprocess import reduce_noise, signal_to_segments  # noqa: E402
from src.features.extractors import extract_features  # noqa: E402
from src.utils.audio_io import load_audio  # noqa: E402
from src.utils.dsp import bandpass  # noqa: E402


class TidakAdaKicauan(Exception):
    """Rekaman tidak menyisakan segmen bersuara setelah bagian hening dibuang."""


class GagalDecode(Exception):
    """File tidak dapat dibaca sebagai audio."""


class Model:
    def __init__(self, path: Path | None = None):
        path = path or (ARTEFAK / CONFIG["model_path"]).resolve()
        b = joblib.load(path)
        self.path = path
        self.model = b["model"]
        self.classes: list[str] = list(b["classes"])
        self.pre = b["config"]["preprocess"]
        self.fcfg = b["config"]["features"]
        self.bp = b["bandpass"]
        # XGBoost dilatih di GPU; untuk inferensi di laptop dipaksa memakai CPU
        try:
            self.model.xgb_.model_.set_params(device="cpu")
        except Exception:
            pass
        # KNN: hindari proses paralel berlebihan saat melayani satu permintaan
        try:
            self.model.knn_gen_.nn_.set_params(n_jobs=1)
        except Exception:
            pass

    # ---------- decode ----------
    @staticmethod
    def decode(data: bytes, ext: str) -> tuple[np.ndarray, int]:
        """WAV/FLAC dibaca dengan soundfile (sama seperti training). Format lain didekode
        ffmpeg ke WAV mono tanpa mengubah frekuensi sampling; resampling ke 22.050 Hz
        dilakukan oleh modul preprocessing tim, sama seperti saat training."""
        fd, src = tempfile.mkstemp(suffix=ext)
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        dst = None
        try:
            if ext in (".wav", ".flac"):
                try:
                    return load_audio(src, mono=True)
                except Exception:
                    pass
            fd2, dst = tempfile.mkstemp(suffix=".wav")
            os.close(fd2)
            proc = subprocess.run(
                ["ffmpeg", "-v", "error", "-y", "-i", src, "-ac", "1", "-c:a", "pcm_s16le", dst],
                capture_output=True, timeout=120,
            )
            if proc.returncode != 0:
                raise GagalDecode(proc.stderr.decode(errors="ignore")[:300])
            return load_audio(dst, mono=True)
        finally:
            for p in (src, dst):
                if p and os.path.exists(p):
                    os.remove(p)

    # ---------- spektrogram (hanya tampilan) ----------
    def spektrogram_png(self, y: np.ndarray, sr0: int) -> str:
        import librosa
        import librosa.display
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        sr = int(self.pre["sample_rate"])
        z = librosa.resample(y, orig_sr=sr0, target_sr=sr) if sr0 != sr else y
        z = z[: sr * 60]  # tampilkan maksimal 60 detik pertama
        if self.bp.get("enabled"):
            z = bandpass(z, sr, self.bp.get("low_hz"), self.bp.get("high_hz"), self.bp.get("order", 4))
        if self.pre.get("noise_reduction", {}).get("enabled"):
            z = reduce_noise(z, sr, self.pre["noise_reduction"])
        S = librosa.power_to_db(librosa.feature.melspectrogram(y=z, sr=sr, n_mels=128, fmax=sr // 2), ref=np.max)
        fig, ax = plt.subplots(figsize=(10, 2.4), dpi=110)
        librosa.display.specshow(S, sr=sr, x_axis="time", y_axis="mel", fmax=sr // 2, cmap="magma", ax=ax)
        ax.set_xlabel("Waktu (detik)", fontsize=8)
        ax.set_ylabel("Hz", fontsize=8)
        ax.tick_params(labelsize=7)
        fig.tight_layout(pad=0.3)
        buf = io.BytesIO()
        fig.savefig(buf, format="png")
        plt.close(fig)
        return base64.b64encode(buf.getvalue()).decode()

    # ---------- prediksi ----------
    def proba_rekaman(self, y: np.ndarray, sr0: int) -> tuple[np.ndarray, int]:
        peak = float(np.max(np.abs(y))) if len(y) else 0.0
        if peak <= 0 or 20 * np.log10(peak) < float(CONFIG["ambang_hening_dbfs"]):
            raise TidakAdaKicauan()
        segs, sr = signal_to_segments(y, sr0, self.pre, self.bp)
        if not segs:
            raise TidakAdaKicauan()
        X = np.vstack([extract_features(s, sr, self.fcfg)[1] for _, s in segs])
        proba = self.model.predict_proba(np.nan_to_num(X))
        return proba.mean(axis=0), len(segs)

    def prediksi(self, data: bytes, ext: str, nama_file: str = "") -> dict:
        t0 = time.perf_counter()
        y, sr0 = self.decode(data, ext)
        durasi = len(y) / sr0
        proba, n_seg = self.proba_rekaman(y, sr0)
        order = np.argsort(-proba)[:3]
        top3 = []
        for j in order:
            key = self.classes[j]
            info = SPECIES.get(key, {})
            top3.append({
                "label": key,
                "nama_lokal": info.get("nama_lokal", key),
                "nama_ilmiah": info.get("nama_ilmiah", ""),
                "deskripsi": info.get("deskripsi", ""),
                "skor": round(float(proba[j]), 4),
            })
        ambang = float(CONFIG["ambang_keyakinan"])
        hasil = {
            "file": nama_file,
            "top3": top3,
            "dikenali": bool(top3[0]["skor"] >= ambang),
            "ambang_keyakinan": ambang,
            "durasi_s": round(durasi, 2),
            "jumlah_segmen": n_seg,
            "model": "Hybrid KNN-XGBoost",
            "probabilitas": {k: round(float(p), 6) for k, p in zip(self.classes, proba)},
        }
        hasil["spektrogram_png"] = self.spektrogram_png(y, sr0)
        hasil["waktu_proses_s"] = round(time.perf_counter() - t0, 2)
        return hasil
