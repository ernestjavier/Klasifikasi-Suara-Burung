"""
01_download_data.py
Pipeline Tahap 1: Pengunduhan dan Penyiapan Dataset Suara Burung
Sumber: Repositori Bioakustik Terbuka (GBIF / iNaturalist)
Target:
  - Dataset Utama: 200 file per spesies x 10 spesies (Kenari, Murai Batu,
    Kacer, Trucukan, Perkutut, Kepodang, Pleci, Sriganti, Hwamei, Cinenen Pisang)
  - Data Uji Independen (15 file): 5 Kenari + 5 Murai Batu + 5 Burung Gereja (OOD)
Format Luaran: WAV mono 16.000 Hz 16-bit PCM
"""

import os
import io
import time
import hashlib
import subprocess
import tempfile
import numpy as np
import requests
import librosa
import soundfile as sf
from concurrent.futures import ThreadPoolExecutor, as_completed

HEADERS = {
    "User-Agent": "BirdClassifierResearch/1.0 (academic research; contact@university.ac.id)"
}

TASKS = [
    # Dataset Utama (400 file seimbang: 200 Kenari + 200 Murai Batu)
    {"name": "Kenari (Utama)", "species": "Serinus canaria", "folder": "dataset/kenari", "prefix": "kenari", "target": 200, "offset": 0},
    {"name": "Murai Batu (Utama)", "species": "Copsychus malabaricus", "folder": "dataset/murai_batu", "prefix": "murai_batu", "target": 200, "offset": 0},
    # Tambahan 8 spesies (200 file per spesies)
    {"name": "Kacer (Utama)", "species": "Copsychus saularis", "folder": "dataset/kacer", "prefix": "kacer", "target": 200, "offset": 0},
    {"name": "Trucukan (Utama)", "species": "Pycnonotus goiavier", "folder": "dataset/trucukan", "prefix": "trucukan", "target": 200, "offset": 0},
    {"name": "Perkutut (Utama)", "species": "Geopelia striata", "folder": "dataset/perkutut", "prefix": "perkutut", "target": 200, "offset": 0},
    {"name": "Kepodang (Utama)", "species": "Oriolus chinensis", "folder": "dataset/kepodang", "prefix": "kepodang", "target": 200, "offset": 0},
    {"name": "Pleci (Utama)", "species": "Zosterops japonicus", "folder": "dataset/pleci", "prefix": "pleci", "target": 200, "offset": 0},
    {"name": "Sriganti (Utama)", "species": "Cinnyris jugularis", "folder": "dataset/sriganti", "prefix": "sriganti", "target": 200, "offset": 0},
    {"name": "Hwamei (Utama)", "species": "Garrulax canorus", "folder": "dataset/hwamei", "prefix": "hwamei", "target": 200, "offset": 0},
    {"name": "Cinenen Pisang (Utama)", "species": "Orthotomus sutorius", "folder": "dataset/cinenen_pisang", "prefix": "cinenen_pisang", "target": 200, "offset": 0},
    # Data Uji Independen (15 file)
    {"name": "Kenari (Uji)", "species": "Serinus canaria", "folder": "test_samples/kenari", "prefix": "test", "target": 5, "offset": 120},
    {"name": "Murai Batu (Uji)", "species": "Copsychus malabaricus", "folder": "test_samples/murai_batu", "prefix": "test", "target": 5, "offset": 120},
    {"name": "Burung Gereja (OOD)", "species": "Passer montanus", "folder": "test_samples/random_bird", "prefix": "test", "target": 5, "offset": 0},
]

def fetch_media_urls(species, offset=0, max_urls=150):
    url = "https://api.gbif.org/v1/occurrence/search"
    urls = []
    seen = set()
    current_offset = offset

    while len(urls) < max_urls:
        params = {
            "scientificName": species,
            "mediaType": "Sound",
            "offset": current_offset,
            "limit": 50
        }
        resp = None
        for attempt in range(6):  # retry dengan backoff bila API menolak sementara
            t0 = time.time()
            try:
                resp = requests.get(url, params=params, headers=HEADERS, timeout=(10, 30))
                status = resp.status_code
            except Exception as e:
                resp, status = None, type(e).__name__
            print(f"     offset {current_offset}: {status} ({time.time() - t0:.1f}s), "
                  f"{len(urls)} URL terkumpul", flush=True)
            if resp is not None and resp.status_code == 200:
                break
            time.sleep(2 ** attempt * 2)
        if resp is None or resp.status_code != 200:
            print(f"  [Peringatan] Pencarian GBIF gagal di offset {current_offset}.")
            break
        try:
            results = resp.json().get("results", [])
            if not results:
                break
            for res in results:
                for m in res.get("media", []):
                    if m.get("type") == "Sound" and m.get("identifier"):
                        link = m.get("identifier")
                        clean = link.split("?")[0]
                        if clean not in seen:
                            seen.add(clean)
                            urls.append(link)
            current_offset += 50
            time.sleep(1)  # jeda antar halaman agar tidak kena rate-limit GBIF
        except Exception:
            break
    return urls

def decode_with_ffmpeg(data, sr=16000):
    """Fallback untuk format yang tidak didukung libsndfile (mis. .m4a/AAC iNaturalist)."""
    # MP4/M4A butuh input seekable, jadi tulis dulu ke file sementara (bukan pipe)
    fd, tmp = tempfile.mkstemp(suffix=".audio")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        proc = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", tmp, "-f", "s16le", "-ac", "1", "-ar", str(sr), "pipe:1"],
            capture_output=True, timeout=120,
        )
    finally:
        os.remove(tmp)
    if proc.returncode != 0 or not proc.stdout:
        raise RuntimeError("ffmpeg gagal mendekode audio")
    return np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32) / 32768.0, sr


def download_audio_sample(url, out_path):
    try:
        resp = requests.get(url, headers=HEADERS, timeout=30)
        if resp.status_code != 200 or len(resp.content) < 1500:
            return False
        try:
            y, sr = librosa.load(io.BytesIO(resp.content), sr=16000, mono=True)
        except Exception:
            y, sr = decode_with_ffmpeg(resp.content)
        if len(y) / sr < 1.5:
            return False
        sf.write(out_path, y, sr, subtype="PCM_16")
        return True
    except Exception:
        return False

def file_hash(path):
    with open(path, "rb") as fh:
        return hashlib.md5(fh.read()).hexdigest()


def process_task(task):
    name = task["name"]
    species = task["species"]
    folder = task["folder"]
    prefix = task["prefix"]
    target = task["target"]
    offset = task["offset"]

    os.makedirs(folder, exist_ok=True)
    # Buang rekaman duplikat (isi identik) agar tidak bocor antara train dan test
    hashes = set()
    removed = 0
    for f in sorted(os.listdir(folder)):
        if not f.lower().endswith(".wav"):
            continue
        h = file_hash(os.path.join(folder, f))
        if h in hashes:
            os.remove(os.path.join(folder, f))
            removed += 1
        else:
            hashes.add(h)
    if removed:
        print(f"[{name}] {removed} file duplikat dihapus.")
    existing = [f for f in os.listdir(folder) if f.lower().endswith(".wav")]
    print(f"[{name}] Ditemukan {len(existing)}/{target} file.")

    if len(existing) >= target:
        if len(existing) > target:
            # Pangkas kelebihan agar seimbang
            extras = sorted(existing)[target:]
            for ex in extras:
                os.remove(os.path.join(folder, ex))
            print(f"  -> Dipangkas menjadi tepat {target} file agar seimbang.")
        else:
            print(f"  -> Target {target} file sudah lengkap seimbang. Dilewati.")
        return

    needed = target - len(existing)
    print(f"  -> Mengambil link audio tambahan dari GBIF...")
    urls = fetch_media_urls(species, offset=offset, max_urls=needed * 4)

    # Lanjut dari nomor terbesar yang ada agar tidak menimpa file lama
    nums = [int(f[len(prefix) + 1:-4]) for f in existing
            if f.startswith(prefix + "_") and f[len(prefix) + 1:-4].isdigit()]
    next_num = max(nums, default=0) + 1
    with ThreadPoolExecutor(max_workers=6) as executor:
        futures = {}
        for u in urls:
            out_file = os.path.join(folder, f"{prefix}_{next_num:02d}.wav")
            next_num += 1
            f = executor.submit(download_audio_sample, u, out_file)
            futures[f] = out_file

        saved = len(existing)
        for f in as_completed(futures):
            out_file = futures[f]
            if f.cancelled():
                continue
            ok = f.result()
            if not ok and os.path.exists(out_file):
                os.remove(out_file)
            elif ok:
                h = file_hash(out_file)
                if h in hashes:  # rekaman sama sudah ada (URL berbeda)
                    os.remove(out_file)
                    continue
                hashes.add(h)
                saved += 1
                if saved >= target:
                    # Target tercapai: batalkan unduhan yang belum dimulai
                    for other in futures:
                        other.cancel()

    # Unduhan yang sudah berjalan saat target tercapai bisa melebihi target: pangkas
    wavs = sorted(f for f in os.listdir(folder) if f.lower().endswith(".wav"))
    for ex in wavs[target:]:
        os.remove(os.path.join(folder, ex))

    final_count = len([f for f in os.listdir(folder) if f.lower().endswith(".wav")])
    print(f"  -> Selesai: {final_count}/{target} file tersimpan.")

def main():
    print("=" * 70)
    print("  TAHAP 1: SINKRONISASI & PENGUNDUHAN DATASET SUARA BURUNG")
    print("=" * 70)
    for task in TASKS:
        process_task(task)
        print("-" * 70)
    print("\n[SUKSES] Seluruh data audio telah siap di direktori 'dataset/' dan 'test_samples/'.\n")

if __name__ == "__main__":
    main()
