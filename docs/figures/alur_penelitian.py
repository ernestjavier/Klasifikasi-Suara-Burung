import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
steps=["Pengambilan data\n(GBIF, media suara)","Verifikasi &\ndeduplikasi","Pelabelan rekaman\n(folder → CSV)","Pembagian data\nper rekaman",
       "Preprocessing\nsinyal","Segmentasi 4 detik\n& pelabelan segmen","Augmentasi\n(data latih saja)","Ekstraksi 432 fitur\n(MFCC, spektral, temporal)",
       "Pelatihan &\ntuning (Group K-Fold)","Evaluasi pada\ndata uji hold-out","Pengujian file baru\n& data OOD","Integrasi ke\naplikasi"]
groups=[0,0,0,1,1,1,1,2,2,2,3,3]
import os; os.chdir(os.path.dirname(os.path.abspath(__file__)))
cols=["#DAEEF3","#E2EFDA","#FFF2CC","#FCE4D6"]
names=["Pengumpulan & Pelabelan","Persiapan Data","Pemodelan","Pengujian & Implementasi"]
W,H,gx,gy=2.3,0.95,0.55,0.75
fig,ax=plt.subplots(figsize=(11.5,5.6)); ax.set_xlim(-0.2,4*W+3*gx+0.2); ax.set_ylim(-0.9,3*H+2*gy+0.3); ax.axis("off")
pos=[]
for i,s in enumerate(steps):
    r,c=divmod(i,4)
    if r%2==1: c=3-c
    x=c*(W+gx); y=(2-r)*(H+gy)
    pos.append((x,y))
    ax.add_patch(FancyBboxPatch((x,y),W,H,boxstyle="round,pad=0.02,rounding_size=0.12",fc=cols[groups[i]],ec="#404040",lw=1.1))
    ax.text(x+W/2,y+H/2,f"{i+1}. "+s,ha="center",va="center",fontsize=10.5,family="DejaVu Serif")
for i in range(len(steps)-1):
    (x1,y1),(x2,y2)=pos[i],pos[i+1]
    if abs(y1-y2)<1e-6:
        a,b=((x1+W,y1+H/2),(x2,y2+H/2)) if x2>x1 else ((x1,y1+H/2),(x2+W,y2+H/2))
    else:
        a,b=(x1+W/2,y1),(x2+W/2,y2+H)
    ax.add_patch(FancyArrowPatch(a,b,arrowstyle="-|>",mutation_scale=14,lw=1.3,color="#303030"))
for k,(n,c) in enumerate(zip(names,cols)):
    x=k*(W+gx)
    ax.add_patch(FancyBboxPatch((x+0.05,-0.75),0.35,0.3,boxstyle="round,pad=0.01",fc=c,ec="#404040",lw=0.8))
    ax.text(x+0.5,-0.6,n,va="center",fontsize=9.5,family="DejaVu Serif")
plt.savefig("alur.png",dpi=200,bbox_inches="tight",facecolor="white")
