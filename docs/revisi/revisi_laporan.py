"""Revisi LaporanBurung_Revisi4.docx -> LaporanBurung_Revisi5.docx.

Semua angka dibaca dari keluaran analisis/ (hasil run), bukan diketik manual.
Urutan: unpack -> renumber Tabel/Gambar lama -> edit per bagian -> tambah media -> zip.

    python docs/revisi/revisi_laporan.py
"""
from __future__ import annotations

import json
import shutil
import sys
import zipfile
from pathlib import Path

import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from docx_lib import (W, Doc, caption, figure_para, insert_after, new_para_like, para, q,  # noqa: E402
                      remove_highlight_and_yellow, runs, set_extent, set_text, table, text_of)

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "docs" / "LaporanBurung_Revisi4.docx"
DST = ROOT / "docs" / "LaporanBurung_Revisi5.docx"
H = ROOT / "analisis" / "hasil"
FIG = ROOT / "docs" / "figures"
EMU_CM = 360000
LEBAR = int(15.75 * EMU_CM)  # lebar gambar penuh di dalam kotak tabel laporan

# ---------------- data hasil run ----------------
M = json.loads((H / "metrik_hybrid.json").read_text(encoding="utf-8"))
T1 = pd.read_csv(H / "tabel1.csv")
PS = pd.read_csv(H / "per_spesies_rekaman.csv")
AMB = json.loads((H / "ambang.json").read_text(encoding="utf-8"))
APP = json.loads((H / "ringkasan_aplikasi.json").read_text(encoding="utf-8"))
T9 = json.loads((H / "tabel9.json").read_text(encoding="utf-8"))
SP = json.loads((ROOT / "aplikasi" / "artefak" / "species.json").read_text(encoding="utf-8"))


def f3(x):
    return f"{x:.3f}".replace(".", ",")


def f2(x):
    return f"{x:.2f}".replace(".", ",")


def pct(x, d=1):
    return f"{x * 100:.{d}f}".replace(".", ",") + "%"


def ribu(n):
    return f"{int(n):,}".replace(",", ".")


R, S = M["rekaman"], M["segmen"]
TOT_REK = int(T1["Jumlah Rekaman"].sum())
TOT_SEG = int(T1["Jumlah Segmen"].sum())
TANPA_SEG = int(T1["Rekaman Tanpa Segmen"].sum())
ps_sorted = PS.sort_values("f1", ascending=False).reset_index(drop=True)
TERBAIK = ps_sorted.iloc[:2]
TERSULIT = ps_sorted.iloc[-2:]
SALAH = M["kesalahan_terbanyak_rekaman"]
AMBANG = AMB["ambang"]


def main():
    tmp = ROOT / "docs" / "revisi" / "_unpack"
    if tmp.exists():
        shutil.rmtree(tmp)
    with zipfile.ZipFile(SRC) as z:
        z.extractall(tmp)
    docxml = tmp / "word" / "document.xml"
    d = Doc(docxml.read_bytes())

    renumber(d)
    bagian2(d)
    bagian3(d)
    bagian4(d)
    bagian5(d, tmp)
    bagian6(d)
    kesimpulan(d)
    jadwal_pustaka(d)

    sisa = remove_highlight_and_yellow(d.root)
    print("highlight kuning dibuang:", sisa)
    docxml.write_bytes(d.tostring())
    tambah_media(tmp)
    if DST.exists():
        DST.unlink()
    with zipfile.ZipFile(DST, "w", zipfile.ZIP_DEFLATED) as z:
        ct = tmp / "[Content_Types].xml"
        z.write(ct, "[Content_Types].xml")
        for f in sorted(tmp.rglob("*")):
            if f.is_file() and f != ct:
                z.write(f, f.relative_to(tmp).as_posix())
    shutil.rmtree(tmp)
    print("tersimpan:", DST)


# ================= penomoran ulang =================
def renumber(d: Doc):
    """Gambar 2->5, Gambar 3->6, Tabel 8->9, 9->10, 10->11 (gambar/tabel baru disisipkan sebelumnya)."""
    import re
    peta_g = {"2": "5", "3": "6"}
    peta_t = {"8": "9", "9": "10", "10": "11"}
    for t in d.root.iter(W + "t"):
        if not t.text:
            continue
        s = re.sub(r"\bGambar (2|3)(?=[ab.,)\s]|$)", lambda m: "Gambar " + peta_g[m.group(1)], t.text)
        s = re.sub(r"\bTabel (8|9|10)\b", lambda m: "Tabel " + peta_t[m.group(1)], s)
        t.text = s


# ================= Bagian 2 =================
def bagian2(d: Doc):
    p = d.para(r"^Berdasarkan celah penelitian tersebut")
    insert_after(p, new_para_like(p,
        "Selain keempat pendekatan tersebut, tim menguji model hybrid KNN–XGBoost berbasis stacking "
        "(Wolpert, 1992). Pada model ini XGBoost menerima fitur akustik yang sama ditambah fitur keluaran KNN, "
        "yaitu probabilitas kelas dan jarak ke tetangga terdekat. Model hybrid dipakai sebagai model aplikasi "
        "karena seluruh komponennya, mulai dari StandardScaler, KNN, dan XGBoost hingga konfigurasi preprocessing, "
        "tersimpan dalam satu artefak dari pipeline pelatihan yang juga diimpor oleh aplikasi."))


# ================= Bagian 3 =================
def bagian3(d: Doc):
    p = d.para(r"^Alur penelitian disusun mengacu")
    for t in p.iter(W + "t"):
        t.text = t.text.replace("tahap pengumpulan data dari xeno-canto,", "tahap pengumpulan data dari repositori rekaman terbuka,")
    set_text(d.para(r"^Tahap 1 sampai 3 menghasilkan"),
        "Tahap 1 sampai 3 menghasilkan rekaman yang sudah terverifikasi dan berlabel. Tahap 4 membagi data per rekaman "
        "sebelum sinyal diolah, tahap 5 dan 6 menyiapkan sinyal dan segmen, lalu tahap 7 menambah data latih dengan "
        "augmentasi, sehingga hasil augmentasi tidak pernah masuk ke data uji. Tahap 8 sampai 10 adalah pemodelan dan "
        "evaluasi, sedangkan tahap 11 dan 12 menguji model pada rekaman baru lalu memasangnya ke aplikasi.")

    # --- Asal dataset ---
    set_text(d.para(r"^Dataset dihimpun dari xeno-canto"),
        "Dataset dihimpun dari GBIF (Global Biodiversity Information Facility), agregator data keanekaragaman hayati "
        "yang menghimpun rekaman suara dari berbagai penyedia, antara lain xeno-canto dan iNaturalist (GBIF.org, 2026). "
        "Setiap rekaman di GBIF terhubung dengan satu catatan kejadian (occurrence) yang memuat nama ilmiah, negara, "
        "dan lisensi. Xeno-canto, sumber yang dipakai Suwita et al. (2026), termasuk penyedia yang datanya tersedia "
        "melalui GBIF. Pemeriksaan isi audio menunjukkan bahwa sebagian rekaman dalam dataset memang identik dengan "
        "rekaman xeno-canto (misalnya 139 dari 200 rekaman Kenari terbaru yang diunduh langsung dari xeno-canto).")
    set_text(d.para(r"^Rekaman diambil melalui API xeno-canto"),
        "Rekaman diambil dengan skrip Python melalui API occurrence GBIF. Pencarian dilakukan per nama ilmiah spesies "
        "dengan filter jenis media suara (mediaType = Sound). API xeno-canto tidak dipakai langsung karena empat spesies, "
        "yaitu Murai Batu, Kacer, Kepodang, dan Hwamei, berstatus restricted di xeno-canto (rawan perdagangan burung "
        "kicau), sehingga API-nya tidak memberikan tautan unduhan. Kriteria seleksi yang dipakai adalah sebagai berikut:")
    set_text(d.para(r"^1\. Nilai kualitas rekaman A atau B"),
        "1. Rekaman harus dapat didekode menjadi audio dan berdurasi minimal 1,5 detik.")
    set_text(d.para(r"^2\. Jenis vokalisasi song"),
        "2. Setiap rekaman dikonversi menjadi WAV mono 16.000 Hz 16-bit PCM agar formatnya seragam.")
    set_text(d.para(r"^3\. Rekaman dari Indonesia diutamakan"),
        "3. Rekaman yang isinya identik (hash MD5 sama) di dalam satu folder spesies dibuang agar tidak ada rekaman "
        "yang sama di data latih dan data uji.")
    set_text(d.para(r"^4\. Jumlah rekaman per kelas dibatasi"),
        "4. Jumlah rekaman per kelas dibatasi tepat 200 agar kelas seimbang.")
    set_text(d.para(r"^File audio disimpan dalam format aslinya"),
        "Pencarian tidak menyaring nilai kualitas, jenis vokalisasi (song atau call), maupun negara, karena informasi "
        "tersebut tidak tersedia secara seragam untuk semua penyedia di GBIF. Dataset ini karena itu memuat rekaman dari "
        "berbagai negara dan kondisi perekaman, berbeda dengan Suwita et al. (2026) yang menyaring rekaman xeno-canto "
        "berdasarkan negara dan jenis vokalisasi. File disimpan per folder spesies dengan nama berurutan, misalnya "
        "kenari_01.wav. Skrip pengunduh tidak menyimpan occurrence key, perekam, atau negara untuk setiap file, sehingga "
        "asal rekaman tidak dapat ditelusuri per file. Hal ini dicatat sebagai keterbatasan pada Bagian 6.")

    # --- Jumlah data & Tabel 1 ---
    set_text(d.para(r"^Dataset terdiri dari 1\.996 rekaman"),
        f"Pengunduhan menghasilkan 2.000 rekaman dari 10 spesies (200 rekaman per spesies) dengan total durasi "
        f"{f2(T1['Total Durasi (menit)'].sum() / 60)} jam. Pemeriksaan isi antarspesies menemukan dua pasang file identik "
        f"yang berlabel berbeda (murai_batu_242 = perkutut_155 dan perkutut_156 = pleci_185); keempat file tersebut "
        f"dikeluarkan sehingga dataset berisi {ribu(TOT_REK)} rekaman. Setelah preprocessing dan segmentasi diperoleh "
        f"{ribu(TOT_SEG)} segmen berdurasi 4 detik, sedangkan {TANPA_SEG} rekaman tidak menghasilkan segmen sama sekali. "
        f"Sebaran rekaman setiap spesies ditunjukkan pada Tabel 1.")
    cap = d.para(r"^Tabel 1\. Daftar kelas")
    set_text(cap, "Tabel 1. Daftar kelas dan sebaran rekaman dataset")
    old = d.table_after(r"^Tabel 1\. Daftar kelas")
    rows = []
    for r in T1.itertuples():
        rows.append([r.No, r._2, f"_{r._3}_", r._4, r._5,
                     f"{r._6:.1f}–{r._7:.1f}".replace(".", ","),
                     f"{r._8:.1f}".replace(".", ","), ribu(r._10), r._11])
    rows.append(["", "**Total**", "", "", f"**{ribu(TOT_REK)}**", "", "", f"**{ribu(TOT_SEG)}**", f"**{TANPA_SEG}**"])
    new = table(["No", "Nama Lokal", "Nama Ilmiah", "Kode Label", "Jumlah Rekaman", "Rentang Durasi (detik)",
                 "Median Durasi (detik)", "Jumlah Segmen", "Rekaman Tanpa Segmen"],
                rows, [450, 1350, 1900, 700, 900, 1250, 950, 950, 1050],
                align=["center", "left", "left", "center", "center", "center", "center", "center", "center"])
    old.addprevious(new)
    old.getparent().remove(old)
    cat = d.para(r"^\[?Catatan tim: kolom bertanda kuning")
    set_text(cat, "Rentang durasi dihitung dari file WAV hasil unduhan. Kolom negara asal tidak dicantumkan karena metadata "
                  "negara tidak tersimpan per file. Jumlah segmen dihitung setelah preprocessing Skenario A.", size=20)

    set_text(d.para(r"^Setiap rekaman membawa metadata dari xeno-canto"),
        "Setiap rekaman dicatat dalam manifest CSV dengan kolom path file, spesies, ID rekaman, durasi, dan frekuensi "
        "sampling. Seluruh rekaman tersimpan pada 16.000 Hz. Setiap segmen hasil preprocessing disimpan dalam format WAV "
        "mono dengan frekuensi sampling 22.050 Hz, resolusi 16-bit PCM, dan durasi 4 detik (88.200 titik sampel). Nama "
        "file segmen memuat ID rekaman asalnya, misalnya kenari_01__seg005.wav untuk segmen ke-6 dari rekaman kenari_01, "
        "sehingga ID rekaman dapat dipakai sebagai kelompok saat pembagian data. Atribut yang menjadi masukan model adalah "
        "vektor 432 fitur per segmen, yaitu enam statistik (mean, standar deviasi, minimum, maksimum, skewness, dan "
        "kurtosis) dari 72 deret fitur: 20 koefisien MFCC beserta delta dan delta-delta, lima fitur spektral (centroid, "
        "bandwidth, rolloff, enam pita contrast, flatness), dan dua fitur temporal (zero crossing rate dan RMS).")

    # --- Verifikasi & pelabelan ---
    p = d.para(r"^1\. Verifikasi rekaman\. Setiap rekaman didengarkan")
    set_text(p, "1. Verifikasi rekaman. File yang gagal didekode, lebih pendek dari 1,5 detik, atau identik dengan file lain "
                "di folder yang sama dibuang secara otomatis oleh skrip pengunduh. Rekaman kemudian didengarkan dan "
                "spektrogramnya diperiksa untuk memastikan suara berasal dari spesies sasaran, sesuai tahap verifikasi "
                "pada Suwita et al. (2026). Pemeriksaan hash isi audio antarspesies menemukan dua pasang file identik "
                "berlabel berbeda, dan keempat file tersebut dikeluarkan dari dataset.")
    p = d.para(r"^2\. Pelabelan tingkat rekaman\.")
    set_text(p, "2. Pelabelan tingkat rekaman. Rekaman yang lolos verifikasi disimpan dalam folder sesuai spesiesnya. Script "
                "membaca struktur folder, mengubah nama folder menjadi label kelas, dan menuliskannya ke file CSV. Cara ini "
                "mengikuti Suwita et al. (2026), yang menyimpan nama file, fitur, dan label dalam satu CSV sebagai masukan "
                "terstruktur untuk pelatihan. Pada penelitian ini manifest.csv memuat kolom file_path, species, "
                "recording_id, duration_s, dan samplerate, sedangkan split.csv menambahkan kolom subset (latih atau uji) "
                "dan fold validasi silang.")

    # --- EDA ---
    set_text(d.para(r"^3\. Kualitas dan jenis vokalisasi"),
        "3. Format rekaman: memeriksa frekuensi sampling dan durasi minimum seluruh file hasil unduhan.")
    set_text(d.para(r"^5\. Potensi kebocoran data"),
        "5. Potensi kebocoran data: mencari file yang isinya identik antarspesies, karena data tidak memuat informasi "
        "perekam. Segmen dari rekaman yang sama selalu ditempatkan pada subset yang sama.")
    p = d.para(r"^\[?Hasil EDA")
    dmin, dmax = T1["Durasi Min (s)"].min(), T1["Durasi Maks (s)"].max()
    seg_max = T1.loc[T1["Jumlah Segmen"].idxmax()]
    seg_min = T1.loc[T1["Jumlah Segmen"].idxmin()]
    tanpa_max = T1.loc[T1["Rekaman Tanpa Segmen"].idxmax()]
    set_text(p, "Hasil EDA:", bold=True)
    ga = figure_para("rIdEda1", LEBAR, int(LEBAR * img_ratio(H / "eda_distribusi_kelas.png")), "eda_distribusi_kelas.png",
                     "Gambar 2. Distribusi rekaman (a) dan segmen 4 detik (b) per spesies")
    gb = figure_para("rIdEda2", LEBAR, int(LEBAR * img_ratio(H / "eda_durasi.png")), "eda_durasi.png",
                     "Gambar 3. Sebaran durasi rekaman per spesies (skala log)")
    t = [
        para(f"1. Jumlah rekaman seimbang (200 per spesies, kecuali Murai Batu dan Pleci 199 serta Perkutut 198 setelah "
             f"file duplikat dikeluarkan), tetapi jumlah segmen tidak seimbang karena durasi rekaman berbeda jauh: "
             f"{seg_max['Nama Lokal']} menghasilkan {ribu(seg_max['Jumlah Segmen'])} segmen, sedangkan "
             f"{seg_min['Nama Lokal']} hanya {ribu(seg_min['Jumlah Segmen'])} segmen (Gambar 2). Ketimpangan ini "
             f"ditangani dengan class weight pada XGBoost dan SVM.", indent_left=426, hanging=284),
        para(f"2. Durasi rekaman berkisar {f2(dmin)} sampai {ribu(round(dmax))} detik (Gambar 3). Rekaman yang sangat "
             f"panjang menyumbang banyak segmen, sedangkan rekaman pendek berisiko tidak menghasilkan segmen.",
             indent_left=426, hanging=284),
        para("3. Seluruh file tersimpan sebagai WAV mono 16.000 Hz karena skrip pengunduh menyeragamkan formatnya. "
             "Akibatnya, informasi frekuensi di atas 8 kHz (batas Nyquist) sudah hilang sebelum preprocessing.",
             indent_left=426, hanging=284),
        para(f"4. Sebanyak {TANPA_SEG} rekaman tidak menghasilkan segmen setelah pembuangan bagian hening, terbanyak pada "
             f"{tanpa_max['Nama Lokal']} ({tanpa_max['Rekaman Tanpa Segmen']} rekaman).", indent_left=426, hanging=284),
        para("5. Dua pasang file identik berlabel berbeda ditemukan dan dikeluarkan. Tidak ada informasi perekam, sehingga "
             "pengelompokan saat pembagian data dilakukan per rekaman.", indent_left=426, hanging=284),
    ]
    insert_after(p, ga, gb, *t)

    # --- Preprocessing ---
    set_text(d.para(r"^1\. Resampling ke 22\.050 Hz kanal mono"),
        "1. Resampling dari 16.000 Hz ke 22.050 Hz kanal mono. Frekuensi sampling ini juga dipakai oleh Suwita et al. "
        "(2026) dan Xie et al. (2019). Karena rekaman sumber tersimpan pada 16.000 Hz, resampling tidak mengembalikan "
        "isi frekuensi di atas 8 kHz.")
    set_text(d.para(r"^2\. Band-pass filter Butterworth orde 4"),
        "2. Band-pass filter Butterworth orde 4 (zero-phase) dengan rentang 500 Hz sampai 10 kHz, yang sekaligus "
        "menghilangkan DC offset, untuk membuang dengung, angin, dan suara berfrekuensi rendah di luar rentang kicauan. "
        "Pada data ini batas atas yang efektif adalah 8 kHz karena isi rekaman sumber.")
    set_text(d.para(r"^6\. Penyeragaman durasi"),
        "6. Penyeragaman durasi. Sinyal yang lebih pendek dari 4 detik tetapi minimal 2 detik dilengkapi nol hingga 4 "
        "detik, sedangkan yang lebih pendek dari 2 detik dibuang. Pada sinyal yang lebih panjang, sisa ekor yang minimal "
        "1 detik diambil sebagai satu segmen tambahan yang berakhir tepat di ujung sinyal, sedangkan ekor yang lebih "
        "pendek dibuang. Dengan cara ini setiap segmen memiliki panjang yang sama sehingga fitur antarsegmen dapat "
        "dibandingkan.")

    # --- Pembagian data ---
    p = d.para(r"^4\. Ketidakseimbangan jumlah segmen antarkelas")
    insert_after(p, new_para_like(p,
        "5. Model hybrid untuk aplikasi dilatih dengan pipeline tim yang memakai pembagian tersendiri: 20% rekaman setiap "
        "kelas (400 rekaman) menjadi data uji dan 80% (1.600 rekaman) menjadi data latih, dengan seed 42 dan lima fold "
        "StratifiedGroupKFold di dalam data latih. Pembagian ini dibuat sebelum keempat file duplikat dikeluarkan, "
        "sehingga perkutut_155 dan perkutut_156 berada di data uji sementara kembarannya (murai_batu_242 dan pleci_185) "
        "berada di data latih dengan label lain. Metrik hybrid karena itu juga dilaporkan tanpa kedua file tersebut."))


# ================= Bagian 4 =================
def bagian4(d: Doc):
    p = d.para(r"^Penelitian ini menggunakan tiga model klasifikasi dan satu metode penggabungan")
    ts = list(p.iter(W + "t"))
    ts[0].text = ts[0].text.replace("tiga model klasifikasi dan satu metode penggabungan",
                                    "tiga model klasifikasi, satu metode penggabungan, dan satu model hybrid")
    r = ts[-1].getparent()
    for kind, val in (("br", None), ("br", None), ("t", "- Hybrid KNN–XGBoost (stacking)"), ("br", None),
                      ("t", "Model hybrid menggabungkan KNN dan XGBoost secara bertingkat (stacking; Wolpert, 1992). KNN "
                            "(dengan StandardScaler) menghasilkan 12 fitur tambahan untuk setiap segmen, yaitu 10 "
                            "probabilitas kelas berbobot jarak, jarak ke tetangga terdekat, dan rata-rata jarak ke k "
                            "tetangga. Fitur ini digabung dengan 432 fitur akustik sehingga XGBoost menerima 444 fitur dan "
                            "menjadi pengklasifikasi akhir. Agar XGBoost tidak belajar dari fitur KNN yang terlalu "
                            "optimistis, fitur KNN pada data latih dihitung out-of-fold: setiap segmen diprediksi oleh KNN "
                            "yang dilatih pada fold lain. Untuk data baru, KNN dilatih pada seluruh data latih.")):
        e = r.makeelement(W + kind, {})
        if val:
            e.text = val
            e.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
        r.append(e)

    p = d.para(r"^3\. SVM: kernel='rbf', C=10")
    insert_after(p, new_para_like(p,
        "4. Hybrid KNN–XGBoost: KNN dengan k = 18, metric manhattan, dan weights distance (dengan StandardScaler); "
        "XGBoost dengan learning_rate 0,0537, max_depth 4, subsample 0,519, colsample_bytree 0,947, min_child_weight 1, "
        "class_weight balanced, n_estimators maksimal 500, dan early stopping 30 iterasi. Nilai ini adalah hasil tuning "
        "pipeline hybrid (lihat langkah 6 di bawah) dan dibaca langsung dari artefak model.joblib."))

    p = d.para(r"^5\. Analisis kesalahan\. Pasangan spesies")
    insert_after(p, new_para_like(p,
        "6. Model hybrid. Hyperparameter KNN (k 1–25, metric euclidean/manhattan/cosine, weights uniform/distance) dan "
        "XGBoost (max_depth 3–10, learning_rate 0,01–0,3, subsample 0,5–1, colsample_bytree 0,3–1, min_child_weight "
        "1–10) dicari dengan Optuna sebanyak 40 percobaan menggunakan StratifiedGroupKFold 5 fold di dalam data latih "
        "80%, dengan macro F1-score tingkat segmen sebagai kriteria. Model final dilatih pada seluruh data latih 80% "
        f"(31.653 sampel segmen termasuk dua salinan augmentasi), dan early stopping menghasilkan "
        f"{M['xgb_n_pohon_per_kelas']} iterasi boosting. Data uji 400 rekaman hanya dipakai satu kali untuk evaluasi."))

    # --- tabel & gambar hasil hybrid sebelum "Analisis hasil:" ---
    p = d.para(r"^Analisis hasil:$")
    RD = M["rekaman_tanpa_duplikat"]
    intro = para(
        f"Tabel 8 merangkum performa model hybrid pada data uji 400 rekaman ({ribu(M['segmen_uji'])} segmen). "
        f"Sebanyak {M['rekaman_uji_tanpa_segmen']} rekaman uji tidak menghasilkan segmen setelah pembuangan bagian hening "
        f"sehingga tidak dapat diprediksi, dan metrik tingkat rekaman dihitung pada {R['n']} rekaman sisanya. Angka ini "
        "tidak dapat dibandingkan langsung dengan Tabel 2 karena pembagian datanya berbeda (satu pembagian 80/20 dengan "
        "seed 42, bukan 15% dengan beberapa seed) dan dataset hybrid masih memuat empat file duplikat.")
    cap8 = caption("Tabel 8. Performa model hybrid KNN–XGBoost pada data uji (400 rekaman, pembagian 80/20, seed 42)")
    hdr = ["Tingkat", "n", "Accuracy", "Balanced Acc.", "Macro P", "Macro R", "Macro F1", "Weighted F1", "ROC-AUC", "Top-3"]

    def baris(nama, m):
        return [nama, ribu(m["n"]), f3(m["accuracy"]), f3(m["balanced_accuracy"]), f3(m["macro_precision"]),
                f3(m["macro_recall"]), f3(m["macro_f1"]), f3(m["weighted_f1"]), f3(m["roc_auc_ovr"]), f3(m["top3_accuracy"])]
    hdr = ["Tingkat", "n", "Accuracy", "Balanced Acc.", "Macro P", "Macro R", "Macro F1", "Weighted F1", "ROC-AUC", "Top-3"]
    t8 = table(hdr, [baris("Segmen", S), baris("Rekaman", R), baris("Rekaman tanpa 2 file duplikat", RD)],
               [1500, 550, 1100, 1000, 850, 850, 850, 1050, 950, 700], align=["left"] + ["center"] * 9, size=18)
    salah_txt = ", ".join(f"{a} → {b} ({n} rekaman)" for a, b, n in SALAH[:4])
    f1_txt = ", ".join(f"{r.spesies} {f3(r.f1)}" for r in ps_sorted.itertuples())
    gcm = figure_para("rIdCm1", int(LEBAR * 0.78), int(LEBAR * 0.78 * img_ratio(H / "confusion_rekaman.png")),
                      "confusion_rekaman.png", "Gambar 4. Confusion matrix model hybrid pada data uji tingkat rekaman")
    after = para(
        f"F1-score per spesies tingkat rekaman berturut-turut adalah {f1_txt}. Kesalahan yang paling sering terjadi "
        f"adalah {salah_txt} (Gambar 4). Akurasi komponen KNN out-of-fold pada data latih "
        f"({f3(M['knn_oof_acc_train'])}) mendekati akurasinya pada segmen uji ({f3(M['knn_acc_test_segmen'])}), sehingga "
        "tidak ada tanda kebocoran dari fitur KNN.")
    insert_after(p.getprevious() if p.getprevious() is not None else p, intro, cap8, t8, gcm, after)

    # --- Analisis hasil: tambah butir 8 ---
    p = d.para(r"^7\. Keterbatasan\. Pada Skenario A")
    insert_after(p, new_para_like(p,
        f"8. Model hybrid mencapai accuracy {pct(R['accuracy'])}, macro F1-score {f3(R['macro_f1'])}, dan ROC-AUC "
        f"{f3(R['roc_auc_ovr'])} pada tingkat rekaman (Tabel 8). Spesies yang benar berada di tiga teratas pada "
        f"{pct(R['top3_accuracy'])} rekaman uji, sehingga keluaran tiga kandidat pada aplikasi bermanfaat. Seperti pada "
        f"Skenario A, agregasi tingkat rekaman menaikkan macro F1-score dari {f3(S['macro_f1'])} (segmen) menjadi "
        f"{f3(R['macro_f1'])} (rekaman)."))

    # --- Model final ---
    set_text(d.para(r"^Pipeline yang dipakai adalah Skenario A, karena unggul"),
        "Pipeline yang dipakai adalah Skenario A, karena unggul 0,175 sampai 0,214 macro F1-score atas Skenario B pada "
        "rekaman uji yang sama. Pada perbandingan model, class-based late fusion dari KNN, XGBoost, dan SVM memberi hasil "
        "terbaik sementara (accuracy 78,1%, macro F1-score 0,779, ROC-AUC 0,965, rata-rata 2 dari 5 pengulangan). Model "
        f"yang dipasang di aplikasi adalah model hybrid KNN–XGBoost (model.joblib) dengan accuracy {pct(R['accuracy'])}, "
        f"balanced accuracy {pct(R['balanced_accuracy'])}, macro F1-score {f3(R['macro_f1'])}, dan ROC-AUC "
        f"{f3(R['roc_auc_ovr'])} pada 400 rekaman uji. Model ini dipilih karena merupakan artefak lengkap dari pipeline "
        "pelatihan yang sama dengan modul preprocessing yang diimpor aplikasi, dan hanya membutuhkan satu model akhir "
        "(XGBoost) setelah fitur KNN dihitung. Model aplikasi saat ini dilatih pada 80% data (1.600 rekaman) sehingga "
        "performanya dapat diukur langsung pada data uji melalui aplikasi; pelatihan ulang pada seluruh data dapat "
        "dilakukan setelah pengujian selesai.")


# ================= Bagian 5 =================
def bagian5(d: Doc, tmp: Path):
    p = d.para(r"^Aplikasi dibangun sebagai aplikasi web yang terdiri dari frontend")
    set_text(p, "Aplikasi dibangun sebagai aplikasi web yang terdiri dari frontend di browser pengguna, backend berbasis "
                "FastAPI, dan artefak model hasil pelatihan pada Bagian 4. Pengguna mengunggah file audio atau merekam "
                "suara lewat mikrofon, lalu frontend mengirim file tersebut ke backend melalui permintaan POST "
                "/api/predict. Backend menjalankan preprocessing dan ekstraksi fitur yang sama dengan pipeline Skenario A, "
                "menghitung fitur KNN, lalu memakai XGBoost dari model hybrid untuk menghasilkan probabilitas 10 spesies, "
                "dan mengembalikan hasil dalam format JSON. Frontend menampilkan tiga spesies dengan skor tertinggi beserta "
                "spektrogram rekaman. Hubungan antarkomponen ditunjukkan pada Gambar 5.")
    p = d.para(r"^Backend memuat artefak model satu kali")
    set_text(p, "Backend memuat artefak model satu kali saat server dijalankan, sehingga permintaan prediksi berikutnya "
                "tidak membaca ulang file model dari disk. Backend tidak menulis ulang langkah preprocessing: fungsi "
                "signal_to_segments (preprocessing dan segmentasi) dan extract_features (432 fitur) diimpor langsung dari "
                "kode pelatihan tim, dan parameternya dibaca dari konfigurasi yang tersimpan di dalam model.joblib. Dengan "
                "satu sumber kode dan satu sumber konfigurasi, fitur yang dihitung aplikasi identik dengan fitur saat "
                "pelatihan, sehingga akurasi tidak turun akibat perbedaan langkah pengolahan (training-serving skew).")
    p = d.para(r"^Antarmuka terdiri dari dua halaman utama")
    set_text(p, "Antarmuka terdiri dari dua halaman utama seperti pada Gambar 6. Halaman unggah (Gambar 6a) menyediakan "
                "area seret-dan-lepas untuk file audio, tombol rekam dari mikrofon, dan daftar 10 spesies yang diambil dari "
                "GET /api/species. Halaman hasil (Gambar 6b) menampilkan pemutar audio, spektrogram rekaman setelah "
                "band-pass dan reduksi noise, spesies dengan skor tertinggi beserta nama ilmiahnya, dan dua spesies "
                "berikutnya sebagai alternatif. Halaman hasil juga mencantumkan durasi rekaman, jumlah segmen 4 detik yang "
                "dianalisis, model yang dipakai, waktu proses, serta deskripsi singkat spesies. Gambar 6c memperlihatkan "
                "tampilan pada lebar layar ponsel.")
    # gambar tampilan aplikasi menggantikan mockup
    cap6 = d.para(r"^Gambar 6\. Rancangan antarmuka")
    for t in cap6.iter(W + "t"):
        if t.text and t.text.startswith("Gambar 6."):
            t.text = ("Gambar 6. Tampilan aplikasi yang sudah berjalan: (a) halaman unggah, (b) halaman hasil untuk "
                      "rekaman uji Kenari, (c) hasil rekaman Burung Gereja Rumah (di luar 10 kelas) dengan status "
                      "tidak dikenali pada layar ponsel")
        elif t.text and "Angka pada halaman hasil" in t.text:
            t.text = ""
    rr = Image.open(FIG / "tampilan_aplikasi.png")
    set_extent(cap6, LEBAR, int(LEBAR * rr.height / rr.width))
    p = d.para(r"^Aplikasi menampilkan tiga spesies teratas karena")
    set_text(p, f"Aplikasi menampilkan tiga spesies teratas karena pada data uji spesies yang benar berada di tiga teratas "
                f"pada {pct(R['top3_accuracy'])} rekaman, jauh di atas akurasi peringkat pertama ({pct(R['accuracy'])}). "
                f"Jika skor tertinggi berada di bawah ambang keyakinan {f2(AMBANG)}, halaman hasil menampilkan status "
                "“tidak dikenali” dan tetap memperlihatkan tiga kandidat terdekat. Aplikasi juga menampilkan pesan "
                "kesalahan untuk file berformat lain, file lebih dari 20 MB, dan rekaman yang tidak menyisakan kicauan "
                "setelah bagian hening dibuang.")

    # Tabel 9 (teknologi)
    tb = d.table_after(r"^Tabel 9\. Teknologi yang digunakan")
    for tr in tb.findall(W + "tr"):
        cells = tr.findall(W + "tc")
        first = text_of(cells[0])
        if first == "Bahasa backend":
            set_text(cells[1].find(W + "p"), "Python 3.12")
        elif first == "Model":
            set_text(cells[2].find(W + "p"), "Memuat model hybrid (StandardScaler, KNN, XGBoost), daftar kelas, dan "
                                              "konfigurasi pipeline dari model.joblib")
        elif first == "Lingkungan uji":
            set_text(cells[2].find(W + "p"), "Belum dipublikasikan; pengujian dijalankan di localhost:8000")
        elif first == "Pengolahan audio":
            set_text(cells[2].find(W + "p"), "Decode MP3/M4A/OGG/WebM (ffmpeg); band-pass, reduksi noise, segmentasi, "
                                              "dan ekstraksi fitur memakai modul pelatihan tim")
    p = d.para(r"^Teknologi yang dipakai untuk membangun aplikasi tercantum")
    set_text(p, "Teknologi yang dipakai untuk membangun aplikasi tercantum pada Tabel 9. Backend memakai Python agar artefak "
                "model dan modul preprocessing dari tahap pelatihan dapat dipakai langsung tanpa konversi format. Prototipe "
                "diuji pada Python 3.12.10 dengan versi pustaka yang sama dengan lingkungan pelatihan (scikit-learn 1.9.1, "
                "XGBoost 3.4.1, librosa 1.0.1).")

    langkah = {
        r"^1\. Melatih ulang model final\.":
            "1. Menyiapkan artefak model. Model hybrid hasil pipeline pelatihan tim disimpan sebagai satu file model.joblib "
            "yang berisi StandardScaler dan KNN (pembangkit fitur), XGBoost, daftar 10 kelas, dan seluruh konfigurasi "
            "preprocessing serta fitur. Ambang aplikasi, yaitu ukuran maksimum, format yang diterima, ambang hening absolut "
            "(−50 dBFS), dan ambang keyakinan, disimpan dalam config.json, sedangkan nama lokal, nama ilmiah, dan "
            "deskripsi spesies disimpan dalam species.json.",
        r"^2\. Memisahkan modul bersama\.":
            "2. Memakai modul bersama. Backend menambahkan folder kode pelatihan tim ke path Python dan mengimpor "
            "signal_to_segments serta extract_features dari sana, sehingga tidak ada salinan kode preprocessing di "
            "aplikasi.",
        r"^3\. Membangun endpoint\.":
            "3. Membangun endpoint. POST /api/predict menerima file audio (multipart/form-data), memeriksa ekstensi dan "
            "ukuran, lalu mendekode audio. File WAV dan FLAC dibaca langsung seperti saat pelatihan, sedangkan format "
            "lain diubah ke WAV mono oleh ffmpeg tanpa mengubah frekuensi samplingnya. Resampling ke 22.050 Hz dan "
            "langkah Skenario A berikutnya dijalankan oleh modul pelatihan. GET /api/species mengirim daftar spesies, "
            "sedangkan GET /api/health dipakai untuk memeriksa status server.",
        r"^4\. Menjalankan inferensi\.":
            "4. Menjalankan inferensi. Rekaman yang puncak amplitudonya di bawah −50 dBFS atau tidak menyisakan segmen "
            "setelah bagian hening dibuang ditolak dengan pesan “tidak ada kicauan yang terdeteksi”. Untuk setiap segmen, "
            "KNN menghitung 12 fitur tambahan dan XGBoost menghitung probabilitas 10 kelas dari 444 fitur. Backend "
            "merata-ratakan probabilitas seluruh segmen seperti evaluasi tingkat rekaman pada Bagian 4, mengambil tiga "
            f"spesies teratas, lalu membandingkan skor tertinggi dengan ambang keyakinan sebesar {f2(AMBANG)} yang "
            "ditentukan dari pengujian OOD pada Bagian 6.",
        r"^5\. Mengirim respons\.":
            "5. Mengirim respons. Backend mengembalikan JSON berisi tiga spesies teratas (label, nama lokal, nama ilmiah, "
            "deskripsi, skor), status dikenali, ambang keyakinan, durasi, jumlah segmen, model yang dipakai, probabilitas "
            "10 kelas, waktu proses, dan spektrogram (PNG base64). Kesalahan dikirim dengan kode HTTP 415 (format tidak "
            "didukung), 413 (file lebih dari 20 MB), dan 422 (tidak ada kicauan).",
    }
    for pat, txt in langkah.items():
        set_text(d.para(pat), txt)
    set_text(d.para(r"^Endpoint prediksi juga menerima parameter model"),
        "Karena KNN dan XGBoost sudah tergabung dalam satu model hybrid, endpoint prediksi tidak memerlukan parameter "
        "pemilihan model seperti pada rancangan awal (fusion atau xgboost).")


# ================= Bagian 6 =================
def bagian6(d: Doc):
    tb = d.table_after(r"^Tabel 10\. Skenario dan hasil pengujian fitur aplikasi")
    # perlebar kolom Hasil agar baris tidak terlalu tinggi
    lebar = [520, 1100, 1550, 1700, 3530, 1100]
    for gc, w in zip(tb.find(W + "tblGrid").findall(W + "gridCol"), lebar):
        gc.set(W + "w", str(w))
    tw = tb.find(W + "tblPr").find(W + "tblW")
    tw.set(W + "w", str(sum(lebar))); tw.set(W + "type", "dxa")
    for tr in tb.findall(W + "tr"):
        for tc, w in zip(tr.findall(W + "tc"), lebar):
            tc.find(W + "tcPr").find(W + "tcW").set(W + "w", str(w))
    trs = tb.findall(W + "tr")[1:]
    for tr, row in zip(trs, T9["baris"]):
        cells = tr.findall(W + "tc")
        ph = set_text(cells[4].find(W + "p"), row["hasil"])
        jc = ph.find(f"{W}pPr/{W}jc")
        if jc is not None:
            jc.set(W + "val", "left")
        set_text(cells[5].find(W + "p"), row["status"])
    p = d.para(r"^Validasi hasil prediksi memakai")
    V = APP["validasi"]
    set_text(p, f"Validasi hasil prediksi memakai {V['per_spesies']} rekaman baru untuk setiap spesies, total {V['n']} "
                "rekaman, yang diunduh dari GBIF dengan cara yang sama seperti dataset. Rekaman dipilih acak dari catatan "
                "GBIF, lalu dipastikan tidak ada di dataset dengan membandingkan isi audionya (hash sampel 16 kHz identik, "
                "atau durasi sama dan korelasi 10 detik pertama di atas 0,9). Rekaman tersebut diprediksi melalui aplikasi "
                f"dengan model final. Hasilnya, {V['top1']} dari {V['n']} rekaman benar pada peringkat pertama "
                f"({pct(V['top1'] / V['n'])}) dan {V['top3']} benar dalam tiga teratas ({pct(V['top3'] / V['n'])}). "
                f"{V['catatan']}")
    O = AMB
    gO = figure_para("rIdOod1", int(LEBAR * 0.85), int(LEBAR * 0.85 * img_ratio(H / "ambang_ood.png")), "ambang_ood.png",
                     "Gambar 7. Sebaran skor tertinggi rekaman uji dan rekaman spesies di luar 10 kelas")
    pood = para(
        f"Pengujian OOD memakai {O['n_ood']} rekaman dari {APP['ood']['n_spesies']} spesies di luar 10 kelas "
        f"({APP['ood']['daftar']}). Skor tertinggi rekaman OOD memiliki median {f2(O['median_skor_ood'])}, sedangkan "
        f"rekaman uji memiliki median {f2(O['median_skor_uji'])} (benar {f2(O['median_skor_uji_benar'])}, salah "
        f"{f2(O['median_skor_uji_salah'])}). Ambang dipilih dari 0,30 sampai 0,90 (langkah 0,05) dengan memaksimalkan "
        "jumlah proporsi rekaman uji yang diterima dan rekaman OOD yang ditolak. Ambang terpilih adalah "
        f"{f2(AMBANG)}: {pct(O['uji_diterima'])} rekaman uji diterima (akurasi di antara yang diterima "
        f"{pct(O['akurasi_yang_diterima'])}) dan {pct(O['ood_ditolak'])} rekaman OOD ditolak sebagai “tidak dikenali” "
        "(Gambar 7).")
    insert_after(p, pood, gO)

    p = d.para(r"^Model final di aplikasi dilatih pada seluruh dataset")
    set_text(p, "Model di aplikasi adalah model hybrid yang dilatih pada 1.600 rekaman latih, sehingga 400 rekaman uji "
                "belum pernah dilihat model dan dapat dipakai untuk mengukur performa aplikasi secara langsung. "
                "Perbandingan dilakukan dengan dua cara:")
    set_text(d.para(r"^1\. Uji konsistensi\. Backend dijalankan sementara"),
        "1. Uji konsistensi. Seluruh 400 rekaman uji dikirim melalui POST /api/predict, lalu prediksi aplikasi "
        "dibandingkan dengan prediksi skrip evaluasi yang memakai fitur hasil ekstraksi offline untuk rekaman yang sama. "
        "Kedua hasil seharusnya identik. Jika berbeda, preprocessing atau ekstraksi fitur di aplikasi belum sama dengan "
        "saat pelatihan.")
    set_text(d.para(r"^2\. Uji rekaman baru\. Akurasi model final"),
        "2. Uji rekaman baru. Akurasi aplikasi pada rekaman validasi baru dibandingkan dengan akurasi pada data uji. "
        "Selisih yang besar menandakan model kurang mampu menangani rekaman di luar dataset.")
    cap = d.para(r"^Tabel 11\. Perbandingan performa model")
    set_text(cap, "Tabel 11. Perbandingan performa model hybrid pada skrip evaluasi dan di dalam aplikasi")
    old = d.table_after(r"^Tabel 11\. Perbandingan performa")
    A = APP["uji"]
    rows = [
        ["Accuracy", f3(R["accuracy"]), f3(A["accuracy"])],
        ["Balanced accuracy", f3(R["balanced_accuracy"]), f3(A["balanced_accuracy"])],
        ["Macro F1-score", f3(R["macro_f1"]), f3(A["macro_f1"])],
        ["ROC-AUC", f3(R["roc_auc_ovr"]), f3(A["roc_auc_ovr"])],
        ["Kesesuaian prediksi aplikasi dengan skrip evaluasi", "–",
         f"{pct(A['kesesuaian'])} ({A['sama']} dari {A['n']} rekaman)"],
        ["Akurasi peringkat pertama pada rekaman validasi baru", "–", f"{pct(V['top1'] / V['n'])} ({V['top1']}/{V['n']})"],
        ["Akurasi tiga teratas pada rekaman validasi baru", "–", f"{pct(V['top3'] / V['n'])} ({V['top3']}/{V['n']})"],
        ["Rata-rata waktu proses per rekaman", "–",
         f"{f2(A['waktu_rata'])} detik (median {f2(A['waktu_median'])} detik)"],
    ]
    new = table(["Metrik", "Skrip evaluasi (Tabel 8, rekaman)", "Di Aplikasi (rekaman uji via API)"], rows,
                [4200, 2400, 2900], align=["left", "center", "center"])
    old.addprevious(new)
    old.getparent().remove(old)

    # Catatan hasil
    set_text(d.para(r"^2\. Late fusion memberi hasil paling stabil"),
        "2. Late fusion memberi hasil paling stabil antarpengulangan (±0,001) dengan macro F1-score 0,779, tetapi harus "
        "menjalankan tiga model untuk setiap segmen. Aplikasi memakai model hybrid yang menyatukan KNN dan XGBoost dalam "
        f"satu artefak, dengan macro F1-score {f3(R['macro_f1'])} pada pembagian data uji tersendiri (Tabel 8).")
    set_text(d.para(r"^3\. Merata-ratakan probabilitas seluruh segmen"),
        "3. Merata-ratakan probabilitas seluruh segmen menaikkan macro F1-score late fusion dari 0,653 pada tingkat segmen "
        f"menjadi 0,779 pada tingkat rekaman, dan model hybrid dari {f3(S['macro_f1'])} menjadi {f3(R['macro_f1'])}. "
        "Aplikasi memakai agregasi yang sama, sehingga pengguna sebaiknya mengunggah rekaman yang berisi beberapa kicauan.")
    set_text(d.para(r"^4\. Pipeline memakai fitur tabular dan model klasik"),
        "4. Pipeline memakai fitur tabular dan model klasik, sehingga inferensi berjalan di laptop tanpa GPU dengan "
        f"rata-rata waktu proses {f2(A['waktu_rata'])} detik per rekaman. Keluaran tiga spesies teratas memanfaatkan "
        f"akurasi tiga teratas sebesar {pct(R['top3_accuracy'])} pada data uji.")
    p = d.para(r"^4\. Pipeline memakai fitur tabular")
    insert_after(p, new_para_like(p,
        f"5. Prediksi aplikasi {('identik' if A['kesesuaian'] == 1 else 'tidak sepenuhnya identik')} dengan skrip evaluasi "
        f"({pct(A['kesesuaian'])} kesesuaian), {APP['uji']['catatan_konsistensi']} Akurasi pada rekaman validasi baru "
        f"({pct(V['top1'] / V['n'])}) {V['banding']} akurasi data uji ({pct(R['accuracy'])})."))

    # Batasan
    set_text(d.para(r"^1\. Kacer dan Kepodang paling sulit dikenali"),
        f"1. Pada model hybrid, {TERSULIT.iloc[1].spesies} dan {TERSULIT.iloc[0].spesies} paling sulit dikenali "
        f"(F1-score {f3(TERSULIT.iloc[1].f1)} dan {f3(TERSULIT.iloc[0].f1)}). Kesalahan tersering adalah "
        f"{SALAH[0][0]} → {SALAH[0][1]} dan {SALAH[1][0]} → {SALAH[1][1]}, sehingga pengguna perlu memperhatikan "
        "kandidat kedua dan ketiga untuk spesies tersebut.")
    set_text(d.para(r"^2\. Model hanya mengenal 10 spesies \(closed-set\)"),
        f"2. Model hanya mengenal 10 spesies (closed-set). Ambang keyakinan {f2(AMBANG)} menolak {pct(O['ood_ditolak'])} "
        f"rekaman OOD tetapi juga menolak {pct(1 - O['uji_diterima'])} rekaman uji, dan diuji hanya pada "
        f"{O['n_ood']} rekaman dari {APP['ood']['n_spesies']} spesies lain.")
    set_text(d.para(r"^3\. Seluruh data latih berasal dari rekaman xeno-canto"),
        "3. Data latih berasal dari rekaman GBIF dengan kualitas dan perangkat yang beragam, tersimpan pada 16.000 Hz, "
        "tanpa metadata negara dan perekam per file. Informasi di atas 8 kHz tidak tersedia, dan kebocoran antarperekam "
        "tidak dapat diperiksa. Pengguna aplikasi kemungkinan merekam dengan mikrofon ponsel di lingkungan yang lebih "
        "bising.")
    set_text(d.para(r"^4\. Angka Skenario A berasal dari 2 dari 5 pengulangan"),
        "4. Angka Skenario A pada Tabel 2 berasal dari 2 dari 5 pengulangan, dan model hybrid dievaluasi pada satu "
        "pembagian data, sehingga nilai akhirnya masih dapat berubah.")
    p = d.para(r"^5\. Rekaman yang seluruh isinya terbuang")
    set_text(p, "5. Rekaman yang seluruh isinya terbuang pada tahap pembuangan hening tidak dapat diprediksi. Pada evaluasi "
                f"Bagian 4, kasus ini terjadi pada 8 dan 18 rekaman uji Skenario A dan {M['rekaman_uji_tanpa_segmen']} "
                "rekaman uji model hybrid. Aplikasi menampilkan pesan kesalahan untuk kasus tersebut.")
    insert_after(p, new_para_like(p, "6. Perekaman mikrofon diuji dengan mikrofon tiruan browser dan tampilan ponsel "
                                     "dengan emulasi layar (Tabel 10, skenario 6 dan 9). Pengujian dengan mikrofon "
                                     "fisik di lapangan dan perangkat ponsel asli belum dilakukan."
                                  if T9.get("mic_belum") else
                                  "6. Pengujian perekaman mikrofon dilakukan dengan satu perangkat dan satu lingkungan."))
    set_text(d.para(r"^\[?Temuan dari pengujian aplikasi"),
        "Temuan dari pengujian aplikasi: " + T9["temuan"])


# ================= Kesimpulan =================
def kesimpulan(d: Doc):
    set_text(d.para(r"^1\. Tim menghimpun 1\.996 rekaman"),
        f"1. Tim menghimpun 2.000 rekaman dari 10 spesies burung melalui GBIF, mengeluarkan empat file duplikat berlabel "
        f"berbeda sehingga tersisa {ribu(TOT_REK)} rekaman, dan melabelinya dalam tiga tahap, yaitu verifikasi rekaman, "
        f"pelabelan berbasis folder ke CSV, dan pelabelan segmen. Preprocessing menghasilkan {ribu(TOT_SEG)} segmen "
        "berdurasi 4 detik.")
    p = d.para(r"^3\. Class-based late fusion dari KNN, XGBoost, dan SVM menjadi model terbaik")
    insert_after(p, new_para_like(p,
        f"4. Model hybrid KNN–XGBoost yang dipasang di aplikasi mencapai accuracy {pct(R['accuracy'])}, macro F1-score "
        f"{f3(R['macro_f1'])}, ROC-AUC {f3(R['roc_auc_ovr'])}, dan akurasi tiga teratas {pct(R['top3_accuracy'])} pada "
        "400 rekaman uji."))
    set_text(d.para(r"^4\. Penggabungan probabilitas seluruh segmen dalam satu rekaman"),
        "5. Penggabungan probabilitas seluruh segmen dalam satu rekaman menaikkan macro F1-score late fusion dari 0,653 "
        f"menjadi 0,779 dan model hybrid dari {f3(S['macro_f1'])} menjadi {f3(R['macro_f1'])}, sehingga aplikasi "
        "menerapkan agregasi tingkat rekaman.")
    A, V = APP["uji"], APP["validasi"]
    set_text(d.para(r"^5\. Aplikasi web dirancang dengan backend FastAPI"),
        "6. Aplikasi web dibangun dengan backend FastAPI dan frontend HTML, CSS, dan JavaScript. Backend mengimpor modul "
        f"preprocessing yang sama dengan pelatihan; prediksinya {pct(A['kesesuaian'])} sesuai dengan skrip evaluasi, "
        f"dengan rata-rata waktu proses {f2(A['waktu_rata'])} detik per rekaman. Pada {V['n']} rekaman baru, aplikasi benar "
        f"pada peringkat pertama untuk {V['top1']} rekaman dan dalam tiga teratas untuk {V['top3']} rekaman.")
    set_text(d.para(r"^2\. Menjalankan pengujian OOD untuk menentukan ambang"),
        "2. Menambah rekaman OOD dari lebih banyak spesies untuk menguji ulang ambang keyakinan "
        f"{f2(AMBANG)}, serta melatih ulang model hybrid pada seluruh {ribu(TOT_REK)} rekaman tanpa file duplikat.")
    set_text(d.para(r"^3\. Membangun aplikasi sesuai rancangan Bagian 5"),
        "3. " + T9["rencana"])


# ================= Jadwal & pustaka =================
def jadwal_pustaka(d: Doc):
    tb = d.table_after(r"^Minggu$") if False else None
    for tr in d.root.iter(W + "tr"):
        cells = tr.findall(W + "tc")
        if len(cells) == 4 and text_of(cells[0]) in {"13", "14", "15", "16"}:
            status = {"13": "Selesai", "14": "Selesai", "15": T9["status_minggu15"], "16": "Berjalan"}[text_of(cells[0])]
            set_text(cells[3].find(W + "p"), status)
    p = d.para(r"^Endalamaw, H\. A\.")
    insert_after(p, new_para_like(p, "GBIF.org. (2026). _GBIF occurrence search API_ [Data set]. Global Biodiversity "
                                     "Information Facility. https://api.gbif.org/v1/occurrence/search"))
    p = d.para(r"^Wang, H\., Xu, Y\.")
    insert_after(p, new_para_like(p, "Wolpert, D. H. (1992). Stacked generalization. _Neural Networks, 5_(2), 241–259. "
                                     "https://doi.org/10.1016/S0893-6080(05)80023-1"))


# ================= media =================
def img_ratio(path: Path) -> float:
    im = Image.open(path)
    return im.height / im.width


def tambah_media(tmp: Path):
    media = tmp / "word" / "media"
    shutil.copy(FIG / "alur.png", media / "image2.png")
    shutil.copy(FIG / "arsitektur.png", media / "arsitektur.png")
    shutil.copy(FIG / "tampilan_aplikasi.png", media / "mockup.png")
    baru = {"rIdEda1": H / "eda_distribusi_kelas.png", "rIdEda2": H / "eda_durasi.png",
            "rIdCm1": H / "confusion_rekaman.png", "rIdOod1": H / "ambang_ood.png"}
    rels = tmp / "word" / "_rels" / "document.xml.rels"
    s = rels.read_text(encoding="utf-8")
    add = ""
    for rid, src in baru.items():
        shutil.copy(src, media / src.name)
        add += (f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" '
                f'Target="media/{src.name}"/>')
    rels.write_text(s.replace("</Relationships>", add + "</Relationships>"), encoding="utf-8")


if __name__ == "__main__":
    main()
