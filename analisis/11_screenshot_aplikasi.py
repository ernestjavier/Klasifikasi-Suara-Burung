"""Screenshot aplikasi asli (Edge via Playwright) untuk Gambar 6 laporan, sekaligus uji UI:
  (a) halaman unggah desktop, (b) hasil rekaman uji Kenari, (c) hasil rekaman OOD di layar ponsel.
Skenario 9 Tabel 10 (tampilan ponsel) dicatat ke hasil/blackbox_browser.json.

    python analisis/11_screenshot_aplikasi.py
"""
from __future__ import annotations

import json
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analisis" / "hasil" / "screenshot"
OUT.mkdir(parents=True, exist_ok=True)
URL = "http://localhost:8000/"
KENARI = ROOT / "analisis" / "uji_blackbox" / "01_kenari_uji.wav"
OOD = ROOT / "KicauManuk2.0" / "raw_random_bird" / "XC998399 - House Sparrow - Passer domesticus.mp3"


def analisis(page, f):
    page.set_input_files("#file", str(f))
    page.click("#btn-analisis")
    page.wait_for_selector("#hal-hasil:not([hidden])", timeout=180_000)
    page.wait_for_function("document.getElementById('spec').complete")


def main():
    hasil = {}
    with sync_playwright() as p:
        b = p.chromium.launch(channel="msedge")
        # (a) dan (b): desktop 1100 px
        page = b.new_page(viewport={"width": 1100, "height": 900}, device_scale_factor=2)
        page.goto(URL)
        page.wait_for_function("document.querySelectorAll('#chips .chip').length === 10")
        page.screenshot(path=OUT / "a_unggah.png", full_page=True)
        analisis(page, KENARI)
        page.screenshot(path=OUT / "b_hasil_kenari.png", full_page=True)
        hasil["desktop_kenari"] = page.inner_text("#top-nama") + " " + page.inner_text("#top-pct")

        # (c): ponsel 390x844
        ctx = b.new_context(viewport={"width": 390, "height": 844}, device_scale_factor=3, is_mobile=True,
                            has_touch=True)
        m = ctx.new_page()
        m.goto(URL)
        m.wait_for_function("document.querySelectorAll('#chips .chip').length === 10")
        lebar_dok = m.evaluate("document.documentElement.scrollWidth")
        m.screenshot(path=OUT / "c_ponsel_unggah.png", full_page=True)
        analisis(m, OOD)
        lebar_hasil = m.evaluate("document.documentElement.scrollWidth")
        m.screenshot(path=OUT / "c_ponsel_hasil_ood.png", full_page=True)
        status = m.inner_text("#top-status")
        hasil["ponsel"] = {"lebar_viewport": 390, "lebar_dokumen_unggah": lebar_dok, "lebar_dokumen_hasil": lebar_hasil,
                           "status_ood": status, "top_ood": m.inner_text("#top-nama") + " " + m.inner_text("#top-pct")}
        b.close()

    f = ROOT / "analisis" / "hasil" / "blackbox_browser.json"
    br = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    pas = hasil["ponsel"]["lebar_dokumen_unggah"] <= 390 and hasil["ponsel"]["lebar_dokumen_hasil"] <= 390
    br["ponsel"] = {
        "hasil": ("Diuji dengan emulasi layar ponsel 390 × 844 px (Microsoft Edge): kedua halaman tampil satu kolom "
                  "tanpa gulir horizontal, tombol dan kartu hasil memenuhi lebar layar" if pas else
                  f"Halaman melebar {hasil['ponsel']['lebar_dokumen_hasil']} px pada layar 390 px"),
        "status": "Berhasil (emulasi)" if pas else "Gagal",
    }
    br["screenshot"] = hasil
    f.write_text(json.dumps(br, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(hasil, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
