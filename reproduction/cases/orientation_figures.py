import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np

from ..paths import BUILD, FIGURES

here = BUILD / 'orientation'
out = FIGURES
out.mkdir(parents=True, exist_ok=True)

data=json.loads((here/"metrics.json").read_text())
rows=data["rows"]
plt.rcParams.update({"font.size":11,"font.family":"DejaVu Sans","text.color":"#172435",
                     "axes.labelcolor":"#22384c","mathtext.fontset":"dejavusans"})

cases={}
for row in rows:
    with np.load(here/f"{row['name']}.npz") as d:
        cases[row["name"]]={key:d[key] for key in d}

selected=np.random.default_rng(111).choice(2048,1400,replace=False)
fig=plt.figure(figsize=(9.4,8.15),facecolor="white")
fig.text(.05,.943,"Orientation in each model’s best latent pair",fontsize=19,fontweight="bold")
fig.text(.05,.892,"Gaussian-only · α = 0 · Seed 0 · Major/minor radius ≥ 1.5",
         fontsize=11,color="#40546b")
gs=fig.add_gridspec(2,3,width_ratios=[1,1,.055],left=.10,right=.90,top=.811,bottom=.085,hspace=.36,wspace=.44)
for index,row in enumerate(rows):
    case=cases[row["name"]]
    pair=case["pair"]
    plotted=case["samples"][selected][:,pair]
    facts=case["factors"][selected]
    direction=np.rad2deg((facts[:,4]+(facts[:,0]>0)*np.pi/2)%np.pi)
    ax=fig.add_subplot(gs[index//2,index%2])
    ax.scatter(*plotted.T,c=direction,cmap="twilight_shifted",norm=Normalize(0,180),s=13,alpha=.78,linewidths=0)
    subtitle=f"Pair MAE {row['subsets']['2']['test_mae']:.1f}°  ·  Full-code MAE {row['subsets']['5']['test_mae']:.1f}°"
    ax.set_title(f"β = {row['beta']}, γ = {row['gamma']}",loc="left",fontsize=12.5,fontweight="bold",pad=24)
    ax.text(0,1.028,subtitle,ha="left",va="bottom",transform=ax.transAxes,fontsize=9.5,color="#40546b")
    ax.set_xlabel(f"$z_{pair[0]}$")
    ax.set_ylabel(f"$z_{pair[1]}$")
    ax.set_axisbelow(True)
    ax.grid(color="#e4eaf0",linewidth=.7)
    ax.spines[["top","right"]].set_visible(False)
bar=fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(0,180),cmap="twilight_shifted"),cax=fig.add_subplot(gs[:,2]),
                 ticks=[0,45,90,135,180])
bar.ax.set_yticklabels([f"{x}°" for x in (0,45,90,135,180)])
bar.set_label("Ground-truth major-axis angle")
bar.outline.set_visible(False)
fig.savefig(out/"orientation-best-pairs-by-weight.png",dpi=172,facecolor="white")
plt.close(fig)

def angle(p):
    foreground=p>=.5
    y,x=np.indices(p.shape,dtype=np.float32)
    n=max(1,foreground.sum())
    x=x-(foreground*x).sum()/n
    y=y-(foreground*y).sum()/n
    vx=(foreground*x*x).sum()
    vy=(foreground*y*y).sum()
    cov=(foreground*x*y).sum()
    gap=np.hypot(vx-vy,2*cov)
    return f"{.5*np.rad2deg(np.arctan2(2*cov,vx-vy))%180:.0f}°" if gap/max(vx+vy,1e-10)>=.15 else "–"

fig=plt.figure(figsize=(11.75,7.8),facecolor="white")
fig.text(.04,.945,"Transferring orientation between matched ellipses",fontsize=21,fontweight="bold")
fig.text(.04,.895,"Gaussian-only · α = 0 · Seed 0 · Axis ratio = 1.8 and center fixed",
         fontsize=11,color="#40546b")
gs=fig.add_gridspec(4,7,left=.04,right=.98,top=.81,bottom=.06,width_ratios=[1.22,*([1]*6)],wspace=.13,hspace=.30)
captions=["Receiver input","Donor input","Receiver decoded","Swap best pair","Swap other three","Donor decoded"]
for i,row in enumerate(rows):
    case=cases[row["name"]]
    pair=case["pair"]
    lab=fig.add_subplot(gs[i,0])
    lab.text(0,.60,f"β = {row['beta']}, γ = {row['gamma']}",va="center",fontsize=11.5,fontweight="bold")
    lab.text(0,.31,f"Pair $z_{pair[0]},z_{pair[1]}$",va="center",fontsize=10,color="#40546b")
    lab.axis("off")
    for j,(pixels,caption) in enumerate(zip(np.concatenate([case["example_inputs"],case["example_frames"]]),captions,strict=True)):
        ax=fig.add_subplot(gs[i,j+1])
        ax.imshow(pixels,cmap="gray",vmin=0,vmax=1,interpolation="nearest")
        if i==0: ax.set_title(caption,fontsize=10,pad=6)
        ax.text(.5,-.035,angle(pixels),ha="center",va="top",transform=ax.transAxes,fontsize=9.5,color="#40546b")
        ax.axis("off")
fig.savefig(out/"orientation-transfer-by-weight.png",dpi=172,facecolor="white")
plt.close(fig)
