"""Skenario black-box Tabel 10 (dulu Tabel 9) lewat API aplikasi yang sedang berjalan.
Skenario 6 (mikrofon) dan 9 (ponsel) diuji di browser; hasilnya ditambahkan dari berkas
hasil/blackbox_browser.json bila ada. Keluaran: hasil/blackbox_api.json dan hasil/tabel9.json
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
UJI = ROOT / "analisis" / "uji_blackbox"
OUT = ROOT / "analisis" / "hasil"
BASE = "http://localhost:8000"
SP = json.loads((ROOT / "aplikasi" / "artefak" / "species.json").read_text(encoding="utf-8"))


def post(nama):
    with open(UJI / nama, "rb") as fh:
        r = requests.post(BASE + "/api/predict", files={"file": (nama, fh)}, timeout=600)
    d = r.json()
    d.pop("spektrogram_png_", None)
    ada_spek = bool(d.pop("spektrogram_png", None))
    return {"file": nama, "http": r.status_code, "spektrogram": ada_spek, **d}


def pct(x):
    return f"{x * 100:.0f}%"


def ringkas_top(d):
    return ", ".join(f"{t['nama_lokal']} {pct(t['skor'])}" for t in d["top3"])


def main():
    raw = {k: post(k) for k in ["01_kenari_uji.wav", "02_murai_batu_uji.mp3", "02_trucukan_uji.m4a",
                                "03_catatan.txt", "03_gambar.jpg", "04_lebih_20mb.wav", "05_hening_10s.wav"]}
    raw["species"] = requests.get(BASE + "/api/species", timeout=30).json()
    (OUT / "blackbox_api.json").write_text(json.dumps(raw, indent=2, ensure_ascii=False), encoding="utf-8")

    rows = []
    k = raw["01_kenari_uji.wav"]
    ok1 = k["http"] == 200 and len(k["top3"]) == 3 and k["spektrogram"]
    rows.append({"hasil": f"Tiga spesies tampil ({ringkas_top(k)}) beserta spektrogram; {k['jumlah_segmen']} segmen, "
                          f"waktu proses {k['waktu_proses_s']:.1f} dtk".replace(".", ","),
                 "status": "Berhasil" if ok1 and k["top3"][0]["label"] == "kenari" else "Gagal"})
    m, t = raw["02_murai_batu_uji.mp3"], raw["02_trucukan_uji.m4a"]
    ok2 = m["http"] == 200 and t["http"] == 200
    ev = pd.read_csv(OUT / "prediksi_skrip_evaluasi.csv").set_index("recording_id")
    sm, st = ev.loc["murai_batu_150"], ev.loc["trucukan_141"]
    nm = lambda k: SP[k]["nama_lokal"]  # noqa: E731
    rows.append({"hasil": (f"Keduanya diproses. MP3 (rekaman uji Murai Batu): {m['top3'][0]['nama_lokal']} "
                           f"{pct(m['top3'][0]['skor'])}, versi WAV: {nm(sm.prediksi)} {pct(sm.skor)}. "
                           f"M4A (rekaman uji Trucukan): {t['top3'][0]['nama_lokal']} {pct(t['top3'][0]['skor'])}, "
                           f"versi WAV: {nm(st.prediksi)} {pct(st.skor)}") if ok2 else
                          f"HTTP {m['http']} / {t['http']}", "status": "Berhasil" if ok2 else "Gagal"})
    a, b = raw["03_catatan.txt"], raw["03_gambar.jpg"]
    ok3 = a["http"] == 415 and b["http"] == 415
    rows.append({"hasil": f"HTTP 415, pesan “{a.get('detail')}” untuk .txt dan .jpg, tanpa prediksi",
                 "status": "Berhasil" if ok3 else "Gagal"})
    c = raw["04_lebih_20mb.wav"]
    mb = (UJI / "04_lebih_20mb.wav").stat().st_size / 1024 / 1024
    rows.append({"hasil": f"File {mb:.1f} MB ditolak: HTTP {c['http']}, pesan “{c.get('detail')}”".replace(".", ",", 1),
                 "status": "Berhasil" if c["http"] == 413 else "Gagal"})
    h = raw["05_hening_10s.wav"]
    rows.append({"hasil": f"HTTP {h['http']}, pesan “{h.get('detail')}”",
                 "status": "Berhasil" if h["http"] == 422 else "Gagal"})

    br = {}
    if (OUT / "blackbox_browser.json").exists():
        br = json.loads((OUT / "blackbox_browser.json").read_text(encoding="utf-8"))
    rows.append(br.get("mikrofon", {"hasil": "Belum diuji dengan mikrofon dan suara burung asli", "status": "Belum diuji"}))

    amb = json.loads((OUT / "ambang.json").read_text(encoding="utf-8"))
    od = pd.read_csv(OUT / "api_ood.csv")
    ok_od = od[od.status_http == 200]
    tolak = int((ok_od.skor_top1 < amb["ambang"]).sum())
    rows.append({"hasil": f"{tolak} dari {len(ok_od)} rekaman OOD berstatus “tidak dikenali” (ambang "
                          f"{amb['ambang']:.2f}); {len(ok_od) - tolak} lainnya tetap dikenali sebagai salah satu dari 10 "
                          f"spesies".replace(".", ",", 1)
                          + (f"; {len(od) - len(ok_od)} rekaman ditolak karena tidak ada kicauan" if len(od) > len(ok_od) else ""),
                 "status": "Berhasil" if tolak == len(ok_od) else "Berhasil sebagian"})
    sp = raw["species"]
    rows.append({"hasil": f"{len(sp)} spesies tampil sebagai chip di halaman unggah, data dari GET /api/species",
                 "status": "Berhasil" if len(sp) == 10 else "Gagal"})
    rows.append(br.get("ponsel", {"hasil": "Belum diuji", "status": "Belum diuji"}))

    # teks pendukung untuk Bagian 6, seluruh angka dari berkas hasil run
    A = json.loads((OUT / "ringkasan_aplikasi.json").read_text(encoding="utf-8"))
    M = json.loads((OUT / "metrik_hybrid.json").read_text(encoding="utf-8"))
    U, V = A["uji"], A["validasi"]
    f = lambda x, d=2: f"{x:.{d}f}".replace(".", ",")  # noqa: E731
    temuan = (
        f"(1) prediksi aplikasi identik dengan prediksi skrip evaluasi pada {U['n']} rekaman uji, sehingga pemakaian "
        "modul preprocessing yang sama terbukti mencegah perbedaan fitur antara pelatihan dan aplikasi; "
        f"(2) akurasi pada {V['n']} rekaman baru ({f(V['top1'] / V['n'] * 100, 0)}% peringkat pertama, "
        f"{f(V['top3'] / V['n'] * 100, 0)}% tiga teratas) jauh di bawah akurasi data uji "
        f"({f(M['rekaman']['accuracy'] * 100, 1)}%), sehingga model belum cukup tangguh untuk rekaman di luar "
        "dataset, meskipun jumlah rekaman validasi masih kecil; "
        f"(3) konversi ke MP3 mengubah peringkat pertama rekaman uji Murai Batu yang keyakinannya rendah "
        f"({nm(sm.prediksi)} {pct(sm.skor)} pada WAV, {m['top3'][0]['nama_lokal']} {pct(m['top3'][0]['skor'])} pada MP3), "
        "sedangkan rekaman berkeyakinan tinggi tidak berubah; "
        f"(4) ambang {f(amb['ambang'])} menolak {f(amb['ood_ditolak'] * 100, 0)}% rekaman OOD, tetapi "
        f"{f((1 - amb['uji_diterima']) * 100, 0)}% rekaman uji juga berstatus “tidak dikenali”, sehingga aplikasi tetap "
        "menampilkan tiga kandidat pada status tersebut; "
        f"(5) waktu proses bertambah seiring durasi rekaman: rata-rata {f(U['waktu_rata'])} detik untuk rekaman uji "
        f"(rata-rata durasi {f(U['durasi_rata'], 1)} detik) dan {f(k['waktu_proses_s'], 1)} detik untuk rekaman Kenari "
        f"{f(k['durasi_s'], 0)} detik.")
    rencana = ("Menguji aplikasi dengan mikrofon ponsel asli di lapangan dan menambah rekaman validasi baru per spesies, "
               "karena akurasi pada rekaman baru masih jauh di bawah akurasi data uji.")
    hasil = {"baris": rows, "mic_belum": br.get("mic_belum", rows[5]["status"] == "Belum diuji"),
             "temuan": temuan, "rencana": rencana, "status_minggu15": "Selesai"}
    (OUT / "tabel9.json").write_text(json.dumps(hasil, indent=2, ensure_ascii=False), encoding="utf-8")
    for i, r in enumerate(rows, 1):
        print(i, r["status"], "|", r["hasil"])


if __name__ == "__main__":
    main()
