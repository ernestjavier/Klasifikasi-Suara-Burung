"""Skenario 6 Tabel 10: tombol "Rekam dari mikrofon" (MediaRecorder API) di Edge.

Mikrofon fisik diganti mikrofon tiruan Chromium (--use-fake-device-for-media-stream) yang
memutar potongan 15 detik rekaman uji Kenari, sehingga seluruh alur browser -> WebM -> backend diuji
tanpa campur tangan manusia. Hasil dicatat ke hasil/blackbox_browser.json.
"""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
UJI = ROOT / "analisis" / "uji_blackbox"
SUMBER = UJI / "01_kenari_uji.wav"
KLIP = UJI / "06_kenari_15s_mik.wav"
URL = "http://localhost:8000/"


def main():
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", "10", "-t", "15", "-i", str(SUMBER), "-ac", "1", "-ar", "48000",
                    "-c:a", "pcm_s16le", str(KLIP)], check=True)
    with sync_playwright() as p:
        b = p.chromium.launch(channel="msedge", args=[
            "--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream",
            f"--use-file-for-fake-audio-capture={KLIP}%noloop"])
        ctx = b.new_context(permissions=["microphone"])
        page = ctx.new_page()
        respons = {}
        page.on("response", lambda r: respons.update(url=r.url, status=r.status) if "/api/predict" in r.url else None)
        page.goto(URL)
        page.click("#btn-rekam")
        t0 = time.time()
        time.sleep(15.5)
        page.click("#btn-rekam")  # berhenti
        durasi_rekam = time.time() - t0
        page.wait_for_function("!document.getElementById('btn-analisis').disabled", timeout=10_000)
        nama = page.inner_text("#drop-judul")
        page.click("#btn-analisis")
        page.wait_for_selector("#hal-hasil:not([hidden]), #err:not([hidden])", timeout=180_000)
        if page.is_visible("#hal-hasil"):
            top = [page.inner_text("#top-nama"), page.inner_text("#top-pct")]
            hasil = {"ok": True, "berkas": nama, "durasi_rekam_s": round(durasi_rekam, 1), "top1": top,
                     "status": page.inner_text("#top-status"), "segmen": page.inner_text("#m-segmen"),
                     "durasi": page.inner_text("#m-durasi"), "http": respons.get("status")}
        else:
            hasil = {"ok": False, "berkas": nama, "error": page.inner_text("#err"), "http": respons.get("status")}
        b.close()
    print(json.dumps(hasil, ensure_ascii=False, indent=2))

    f = ROOT / "analisis" / "hasil" / "blackbox_browser.json"
    br = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    if hasil["ok"]:
        br["mikrofon"] = {
            "hasil": (f"Perekaman {hasil['durasi_rekam_s']:.0f} detik lewat MediaRecorder menghasilkan {hasil['berkas']}, "
                      f"terkirim ke /api/predict, dan hasil tampil ({hasil['top1'][0]} {hasil['top1'][1]}, "
                      f"{hasil['segmen']} segmen). Masukan mikrofon memakai mikrofon tiruan Edge yang memutar 15 detik "
                      "rekaman uji Kenari").replace(".", ",", 0),
            "status": "Berhasil (mikrofon tiruan)",
        }
        br["mic_belum"] = True
    else:
        br["mikrofon"] = {"hasil": f"Gagal: {hasil['error']}", "status": "Gagal"}
    br["mikrofon_raw"] = hasil
    f.write_text(json.dumps(br, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
