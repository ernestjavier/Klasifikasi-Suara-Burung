import os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
os.chdir(os.path.dirname(os.path.abspath(__file__)))
F="DejaVu Serif"
fig,ax=plt.subplots(figsize=(12,6.4)); ax.set_xlim(0,12); ax.set_ylim(0,6.4); ax.axis("off")
def box(x,y,w,h,fc,title,lines,ts=11.5,ls=9.6):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.02,rounding_size=0.12",fc=fc,ec="#404040",lw=1.2))
    ax.text(x+w/2,y+h-0.28,title,ha="center",va="top",fontsize=ts,weight="bold",family=F)
    ax.text(x+0.18,y+h-0.75,"\n".join(lines),ha="left",va="top",fontsize=ls,family=F,linespacing=1.45)
def arr(a,b,t=None,dy=0.14,c="#303030"):
    ax.add_patch(FancyArrowPatch(a,b,arrowstyle="-|>",mutation_scale=15,lw=1.4,color=c))
    if t: ax.text((a[0]+b[0])/2,(a[1]+b[1])/2+dy,t,ha="center",va="bottom",fontsize=8.8,family=F)
# Pengguna
box(0.15,4.55,2.1,1.6,"#F2F2F2","Pengguna",["Browser (laptop","atau ponsel)"])
# Frontend
box(0.15,0.35,3.3,3.75,"#DAEEF3","Frontend",["HTML, CSS, JavaScript","","• Unggah file audio","• Rekam lewat mikrofon","  (MediaRecorder API)","• Kirim ke API (Fetch)","• Tampilkan 3 spesies","  teratas, keyakinan,","  dan spektrogram"])
# Backend
box(4.25,0.35,4.45,5.8,"#E2EFDA","Backend (Python, FastAPI)",[
 "1. Validasi file (format, ukuran)","2. Decode ke WAV mono (ffmpeg)",
 "3. Preprocessing Skenario A: resample","    22.050 Hz, band-pass, reduksi noise,","    buang hening, segmen 4 detik",
 "4. Ekstraksi 432 fitur per segmen","5. KNN → 12 fitur tambahan","6. XGBoost (444 fitur) → probabilitas",
 "7. Rata-rata probabilitas segmen","8. 3 spesies teratas + cek ambang","9. Kirim respons JSON"],ls=9.5)
# Model artefak
box(9.45,2.75,2.4,3.4,"#FFF2CC","Artefak Model",["model.joblib:","• KNN (k = 18) +","  StandardScaler","• XGBoost","• daftar kelas &","  config pipeline","config.json"],ls=9.4)
box(9.45,0.35,2.4,1.95,"#FCE4D6","Data Spesies",["species.json:","nama lokal,","nama ilmiah,","deskripsi singkat"],ls=9.4)
arr((1.2,4.55),(1.2,4.12))
arr((3.45,2.95),(4.25,2.95),"unggah audio",dy=0.1)
arr((4.25,2.45),(3.45,2.45),"JSON hasil",dy=-0.42)
arr((9.45,4.45),(8.7,4.45),"dimuat",dy=0.1)
arr((9.45,1.3),(8.7,1.3),"dibaca",dy=0.1)
ax.add_patch(FancyBboxPatch((4.5,0.6),3.95,1.55,boxstyle="round,pad=0.02,rounding_size=0.08",fc="white",ec="#6a6a6a",lw=0.9,ls="--"))
ax.text(4.68,2.0,"Endpoint API:",ha="left",va="top",fontsize=9.4,weight="bold",family=F)
ax.text(4.68,1.66,"GET  /            halaman utama\nGET  /api/health  status server\nGET  /api/species daftar spesies\nPOST /api/predict prediksi audio",ha="left",va="top",fontsize=8.9,family="DejaVu Sans Mono",linespacing=1.45)
plt.savefig("arsitektur.png",dpi=200,bbox_inches="tight",facecolor="white")
