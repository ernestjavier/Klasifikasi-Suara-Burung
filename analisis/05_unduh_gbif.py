"""Unduh rekaman baru dari GBIF (sumber yang sama dengan dataset latih) untuk:
  - validasi: 2 rekaman per spesies dari 10 kelas, dipastikan TIDAK ada di dataset latih
    (cek isi audio: hash sampel 16 kHz identik, atau durasi sama + korelasi > 0,9);
  - OOD: 2 rekaman per spesies dari 5 spesies di luar 10 kelas.
File asli (mp3/m4a/wav/...) disimpan apa adanya agar bisa diunggah ke aplikasi.
Metadata (occurrence key, URL, lisensi, pemegang hak, negara, tanggal) ke CSV.

    python analisis/05_unduh_gbif.py
"""
from __future__ import annotations

import csv
import hashlib
import io
import os
import random
import subprocess
import tempfile
import time
from pathlib import Path

import librosa
import numpy as np
import requests
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
DS = ROOT / "KIcauv3" / "dataset"
OUT_VAL = ROOT / "analisis" / "data_validasi"
OUT_OOD = ROOT / "analisis" / "data_ood"
HEADERS = {"User-Agent": "BirdSoundClassifier/1.0 (academic research)"}
SR = 16000
PER_SPESIES = 2
MAKS_BYTE = 19 * 1024 * 1024

VALIDASI = {
    "cinenen_pisang": "Orthotomus sutorius", "hwamei": "Garrulax canorus", "kacer": "Copsychus saularis",
    "kenari": "Serinus canaria", "kepodang": "Oriolus chinensis", "murai_batu": "Copsychus malabaricus",
    "perkutut": "Geopelia striata", "pleci": "Zosterops japonicus", "sriganti": "Cinnyris jugularis",
    "trucukan": "Pycnonotus goiavier",
}
OOD = {
    "burung_gereja_erasia": "Passer montanus", "cucak_kutilang": "Pycnonotus aurigaster",
    "tekukur": "Streptopelia chinensis", "bondol_peking": "Lonchura punctulata",
    "cabai_jawa": "Dicaeum trochileum",
}
FIELDS = ["tujuan", "label", "nama_ilmiah", "file", "gbif_occurrence", "media_url", "format", "durasi_s",
          "negara", "tanggal", "lisensi", "pemegang_hak", "penerbit", "ukuran_byte"]


def get_json(url, params):
    for a in range(6):
        try:
            r = requests.get(url, params=params, headers=HEADERS, timeout=(10, 60))
            if r.status_code == 200:
                return r.json()
        except Exception:
            pass
        time.sleep(2 ** a)
    raise RuntimeError(f"GBIF gagal: {params}")


def kandidat(nama, maks=600):
    """Daftar (occurrence, media) bersuara untuk satu nama ilmiah."""
    out, seen, off = [], set(), 0
    while len(out) < maks:
        d = get_json("https://api.gbif.org/v1/occurrence/search",
                     {"scientificName": nama, "mediaType": "Sound", "limit": 100, "offset": off})
        res = d.get("results", [])
        for occ in res:
            for m in occ.get("media", []):
                u = m.get("identifier")
                if m.get("type") == "Sound" and u and u.split("?")[0] not in seen:
                    seen.add(u.split("?")[0])
                    out.append((occ, m))
        if d.get("endOfRecords", True) or not res:
            break
        off += 100
        time.sleep(1)
    return out


def decode16k(data: bytes) -> np.ndarray:
    """Dekode persis seperti skrip pengunduh dataset (librosa 16 kHz, fallback ffmpeg)."""
    try:
        y, _ = librosa.load(io.BytesIO(data), sr=SR, mono=True)
    except Exception:
        fd, tmp = tempfile.mkstemp(suffix=".audio")
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        try:
            p = subprocess.run(["ffmpeg", "-v", "error", "-i", tmp, "-f", "s16le", "-ac", "1", "-ar", str(SR), "pipe:1"],
                               capture_output=True, timeout=180)
        finally:
            os.remove(tmp)
        if p.returncode != 0 or not p.stdout:
            raise
        y = np.frombuffer(p.stdout, dtype=np.int16).astype(np.float32) / 32768.0
    return y


def to_int16(y):
    return (np.clip(y, -1, 1) * 32767).astype(np.int16)  # setara sf.write PCM_16


def indeks_dataset(label):
    idx = []
    for f in (DS / label).glob("*.wav"):
        y, sr = sf.read(str(f), dtype="int16", always_2d=True)
        y = y[:, 0]
        idx.append((hashlib.md5(y.tobytes()).hexdigest(), len(y) / sr, y[: sr * 10].astype(np.float32)))
    return idx


def ada_di_dataset(y16, idx):
    h = hashlib.md5(y16.tobytes()).hexdigest()
    dur = len(y16) / SR
    a = y16[: SR * 10].astype(np.float32)
    for h2, d2, b in idx:
        if h == h2:
            return True
        if abs(d2 - dur) <= 0.05:
            n = min(len(a), len(b))
            if n > SR and np.corrcoef(a[:n], b[:n])[0, 1] > 0.9:
                return True
    return False


def ekstensi(m, data):
    fmt = (m.get("format") or "").lower()
    for k, e in (("mpeg", ".mp3"), ("mp3", ".mp3"), ("wav", ".wav"), ("x-wav", ".wav"), ("mp4", ".m4a"),
                 ("m4a", ".m4a"), ("aac", ".m4a"), ("ogg", ".ogg"), ("flac", ".flac")):
        if k in fmt:
            return e
    u = m["identifier"].split("?")[0].lower()
    for e in (".mp3", ".wav", ".m4a", ".ogg", ".flac"):
        if u.endswith(e):
            return e
    return ".mp3" if data[:3] == b"ID3" or data[:2] == b"\xff\xfb" else ".m4a"


def proses(tujuan, label, nama, out_dir, idx, writer, rng):
    folder = out_dir / label
    folder.mkdir(parents=True, exist_ok=True)
    cands = kandidat(nama)
    rng.shuffle(cands)
    print(f"[{tujuan}] {label} ({nama}): {len(cands)} media kandidat", flush=True)
    simpan = 0
    for occ, m in cands:
        if simpan >= PER_SPESIES:
            break
        try:
            r = requests.get(m["identifier"], headers=HEADERS, timeout=(10, 120))
            data = r.content
            if r.status_code != 200 or len(data) < 1500 or len(data) > MAKS_BYTE:
                continue
            y = decode16k(data)
            dur = len(y) / SR
            if dur < 3:
                continue
            if idx is not None and ada_di_dataset(to_int16(y), idx):
                print("   lewati: sudah ada di dataset latih", flush=True)
                continue
        except Exception:
            continue
        nama_file = f"gbif{occ['key']}{ekstensi(m, data)}"
        (folder / nama_file).write_bytes(data)
        writer.writerow({"tujuan": tujuan, "label": label, "nama_ilmiah": nama, "file": f"{label}/{nama_file}",
                         "gbif_occurrence": occ["key"], "media_url": m["identifier"], "format": m.get("format", ""),
                         "durasi_s": round(dur, 2), "negara": occ.get("country", ""), "tanggal": occ.get("eventDate", ""),
                         "lisensi": m.get("license", occ.get("license", "")), "pemegang_hak": m.get("rightsHolder", ""),
                         "penerbit": m.get("publisher", ""), "ukuran_byte": len(data)})
        simpan += 1
        print(f"   simpan {nama_file} ({len(data)/1e6:.1f} MB, {dur:.0f} s)", flush=True)
    return simpan


def main():
    rng = random.Random(7)
    for out_dir, daftar, tujuan, cek in ((OUT_VAL, VALIDASI, "validasi", True), (OUT_OOD, OOD, "ood", False)):
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / "metadata.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=FIELDS)
            w.writeheader()
            for label, nama in daftar.items():
                idx = indeks_dataset(label) if cek else None
                n = proses(tujuan, label, nama, out_dir, idx, w, rng)
                fh.flush()
                if n < PER_SPESIES:
                    print(f"   PERINGATAN: hanya {n} rekaman untuk {label}", flush=True)


if __name__ == "__main__":
    main()
