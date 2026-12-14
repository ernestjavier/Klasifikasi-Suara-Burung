"""Gabungkan screenshot aplikasi asli menjadi Gambar 6 laporan.

    python docs/figures/tampilan_aplikasi.py unggah.png hasil.png ponsel.png
Tata letak: (a) unggah dan (b) hasil bertumpuk di kolom kiri, (c) ponsel di kolom kanan.
Keluaran: docs/figures/tampilan_aplikasi.png
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).resolve().parent / "tampilan_aplikasi.png"


def font(size):
    for f in ("C:/Windows/Fonts/times.ttf", "DejaVuSerif.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default()


def potong_bawah(im, margin=24):
    """Buang baris latar polos di bagian bawah halaman (sisa tinggi viewport)."""
    a = np.asarray(im).astype(int)
    bg = a[-1, a.shape[1] // 2]
    beda = np.abs(a - bg).sum(2).max(1) > 12
    last = np.where(beda)[0].max() if beda.any() else a.shape[0] - 1
    return im.crop((0, 0, im.width, min(im.height, last + margin)))


def skala_lebar(im, w):
    return im.resize((w, round(im.height * w / im.width)), Image.LANCZOS)


def main(a, b, c):
    A, B, C = (potong_bawah(Image.open(p).convert("RGB")) for p in (a, b, c))
    WL, gap, pad, lab = 1800, 50, 40, 80
    A, B = skala_lebar(A, WL), skala_lebar(B, WL)
    hl = A.height + lab + gap + B.height
    C = C.resize((round(C.width * (hl - lab) / C.height), hl - lab), Image.LANCZOS)
    W = pad * 2 + WL + gap + C.width
    H = pad * 2 + hl + lab
    cv = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(cv)
    f = font(56)

    def tempel(im, x, y, teks):
        cv.paste(im, (x, y))
        d.rectangle([x - 2, y - 2, x + im.width + 1, y + im.height + 1], outline="#9a9a9a", width=3)
        tw = d.textlength(teks, font=f)
        d.text((x + (im.width - tw) / 2, y + im.height + 12), teks, fill="black", font=f)

    tempel(A, pad, pad, "(a)")
    tempel(B, pad, pad + A.height + lab + gap, "(b)")
    tempel(C, pad + WL + gap, pad, "(c)")
    cv.save(OUT, dpi=(200, 200))
    print(OUT, cv.size)


if __name__ == "__main__":
    main(*sys.argv[1:4])
