// Frontend Pengenal Suara Burung: unggah/rekam audio, kirim ke /api/predict, tampilkan hasil.
const $ = (id) => document.getElementById(id);
let berkas = null;      // File atau Blob yang akan dianalisis
let namaBerkas = "";
let perekam = null;

function tampilkanError(pesan) {
  $("err").textContent = pesan;
  $("err").hidden = !pesan;
}

function pilihBerkas(f, nama) {
  berkas = f;
  namaBerkas = nama || f.name;
  $("drop").classList.add("ada");
  $("drop-judul").textContent = namaBerkas;
  $("drop-sub").textContent = `${(f.size / 1024 / 1024).toFixed(2)} MB · klik untuk mengganti`;
  $("btn-analisis").disabled = false;
  tampilkanError("");
}

// Daftar spesies dari GET /api/species
fetch("/api/species").then((r) => r.json()).then((daftar) => {
  $("n-spesies").textContent = daftar.length;
  $("chips").innerHTML = daftar.map((s) => `<span class="chip" title="${s.nama_ilmiah}">${s.nama_lokal}</span>`).join("");
}).catch(() => tampilkanError("Gagal memuat daftar spesies dari server."));

// Pilih file dan seret-lepas
$("file").addEventListener("change", (e) => e.target.files[0] && pilihBerkas(e.target.files[0]));
["dragenter", "dragover"].forEach((ev) => $("drop").addEventListener(ev, (e) => { e.preventDefault(); $("drop").classList.add("over"); }));
["dragleave", "drop"].forEach((ev) => $("drop").addEventListener(ev, (e) => { e.preventDefault(); $("drop").classList.remove("over"); }));
$("drop").addEventListener("drop", (e) => e.dataTransfer.files[0] && pilihBerkas(e.dataTransfer.files[0]));

// Rekam dari mikrofon (MediaRecorder API)
$("btn-rekam").addEventListener("click", async () => {
  if (perekam && perekam.state === "recording") { perekam.stop(); return; }
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    const potongan = [];
    perekam = new MediaRecorder(stream);
    const mulai = Date.now();
    const jam = setInterval(() => {
      $("btn-rekam").textContent = `■ Berhenti merekam (${Math.round((Date.now() - mulai) / 1000)} dtk)`;
    }, 500);
    perekam.ondataavailable = (e) => potongan.push(e.data);
    perekam.onstop = () => {
      clearInterval(jam);
      stream.getTracks().forEach((t) => t.stop());
      const tipe = perekam.mimeType || "audio/webm";
      const ext = tipe.includes("ogg") ? ".ogg" : tipe.includes("mp4") ? ".m4a" : ".webm";
      const blob = new Blob(potongan, { type: tipe });
      pilihBerkas(blob, `rekaman_mikrofon${ext}`);
      $("btn-rekam").classList.remove("aktif");
      $("btn-rekam").innerHTML = "&#9679; Rekam ulang dari mikrofon";
    };
    perekam.start();
    $("btn-rekam").classList.add("aktif");
  } catch (err) {
    tampilkanError("Mikrofon tidak dapat diakses: " + err.message);
  }
});

// Kirim ke backend
$("btn-analisis").addEventListener("click", async () => {
  if (!berkas) return;
  // Validasi format dan ukuran dilakukan di backend agar aturan yang sama berlaku
  // untuk semua klien; pesan kesalahan backend ditampilkan apa adanya.
  const form = new FormData();
  form.append("file", berkas, namaBerkas);
  $("loading").hidden = false;
  tampilkanError("");
  try {
    const r = await fetch("/api/predict", { method: "POST", body: form });
    const data = await r.json();
    if (!r.ok) throw new Error(data.detail || `Galat ${r.status}`);
    tampilkanHasil(data);
  } catch (err) {
    tampilkanError(err.message);
  } finally {
    $("loading").hidden = true;
  }
});

const persen = (x) => `${Math.round(x * 100)}%`;

function tampilkanHasil(d) {
  const [a, ...lain] = d.top3;
  $("player").src = URL.createObjectURL(berkas);
  $("spec").src = "data:image/png;base64," + d.spektrogram_png;
  $("top").classList.toggle("tidak", !d.dikenali);
  $("top-status").textContent = d.dikenali
    ? "Prediksi teratas"
    : `Tidak dikenali — keyakinan di bawah ambang ${persen(d.ambang_keyakinan)}; kandidat terdekat:`;
  $("top-nama").textContent = a.nama_lokal;
  $("top-ilmiah").textContent = a.nama_ilmiah;
  $("top-pct").textContent = persen(a.skor);
  $("top-bar").style.width = persen(a.skor);
  $("alternatif").innerHTML = lain.map((s, i) => `
    <div class="row"><span class="nm">${i + 2}. ${s.nama_lokal}</span>
    <span class="b"><i style="width:${persen(s.skor)}"></i></span><span class="v">${persen(s.skor)}</span></div>`).join("");
  $("m-durasi").textContent = `${d.durasi_s.toLocaleString("id-ID")} detik`;
  $("m-segmen").textContent = d.jumlah_segmen;
  $("m-model").textContent = "Hybrid";
  $("m-waktu").textContent = `${d.waktu_proses_s.toLocaleString("id-ID")} dtk`;
  $("desc").innerHTML = `<b>${a.nama_lokal}</b> (${a.nama_ilmiah}): ${a.deskripsi}`;
  $("hal-unggah").hidden = true;
  $("hal-hasil").hidden = false;
  history.pushState({ hasil: true }, "", "#hasil");
  window.scrollTo(0, 0);
}

function kembali() {
  $("hal-hasil").hidden = true;
  $("hal-unggah").hidden = false;
}
$("btn-lagi").addEventListener("click", () => { history.back(); });
window.addEventListener("popstate", kembali);
