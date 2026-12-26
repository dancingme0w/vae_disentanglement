from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np
from scipy.special import expit

from ..numpy_model import decode, encode, load_model, render
from ..geometry import decode_images, jacobians, projection, shapes, targets
from ..rbf import rb
from ..paths import BUILD, FIGURES, axis_run

BUILD.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

out=FIGURES/"gamma0-vs-horseshoe-factor-coloring.png"
fit_images,fit_factors=render(2027,2048)
test_images,test_factors=render(2026,2048)
labels=targets(test_factors)
fit_labels=targets(fit_factors)
rng=np.random.default_rng(6405)
fit_noise=rng.standard_normal((len(fit_images),5),dtype=np.float32)
test_noise=rng.standard_normal((len(test_images),5),dtype=np.float32)
fit_indices=rng.choice(len(fit_images),128,replace=False)
indices=np.random.default_rng(6410).choice(len(test_images),size=1500,replace=False)
conditions=[(25,0,"Orthogonal", "γ = 25 · seed 0"),(25,1,"Horseshoe","γ = 25 · seed 1"),(0,0,"No extra TC","γ = 0 · seed 0")]
views=[]
for gamma,seed,title,subtitle in conditions:
    model=load_model(axis_run(0,1,gamma,seed),0,1,gamma,seed)
    loc,lv=encode(fit_images,model)
    fit=loc+np.exp(.5*lv)*fit_noise
    loc,lv=encode(test_images,model)
    test=loc+np.exp(.5*lv)*test_noise
    center,scale=fit.mean(0),fit.std(0)
    sf,st=(fit-center)/scale,(test-center)/scale
    if gamma==0:
        jac=jacobians(fit[fit_indices],model,scale,.06)
        plane,_,_=projection(jac,jac,[0,1],2)
        fit_view=sf@plane
        u=np.linalg.lstsq(fit_view-fit_view.mean(0),fit_labels[:,0]-fit_labels[:,0].mean(),rcond=None)[0]
        u=u/np.linalg.norm(u)
        v=np.array([-u[1],u[0]])
        if np.cov(fit_view@v,fit_labels[:,1])[0,1]<0: v=-v
        orient=np.column_stack((u,v))
        fit_view,test_view=fit_view@orient,st@plane@orient
        captions=("Decoder plane axis 1","Decoder plane axis 2")
    elif seed==1:
        fit_view,test_view=sf[:,[2,3]],st[:,[2,3]]
        captions=("$z_2$","$z_3$")
    else:
        desired=fit_labels[:,:2]
        desired=(desired-desired.mean(0))/desired.std(0)
        u,_,v=np.linalg.svd((fit-center).T@desired,full_matrices=False)
        plane=u@v
        fit_view,test_view=(fit-center)@plane,(test-center)@plane
        captions=("Aligned X position","Aligned aspect ratio")
    view=(test_view-fit_view.mean(0))/fit_view.std(0)
    views.append((view,captions,title,subtitle))

plt.rcParams.update({"font.size":11,"font.family":"DejaVu Sans","text.color":"#172435",
                     "axes.labelcolor":"#26374a","mathtext.fontset":"dejavusans"})
fig=plt.figure(figsize=(13.2,8.1),facecolor="white")
fig.text(.045,.94,"How the same factors appear in three latent planes",fontsize=21,fontweight="bold")
fig.text(.045,.888,"Same 1,500 held-out images in each panel, one posterior draw per image",fontsize=11.5,color="#40546b")
gs=fig.add_gridspec(3,4,width_ratios=[1,1,1,.065],height_ratios=[.24,1,1],
                    left=.072,right=.92,bottom=.075,top=.858,wspace=.27,hspace=.22)
for j,(projection,captions,title,subtitle) in enumerate(views):
    head=fig.add_subplot(gs[0,j])
    head.text(.5,.70,title,ha="center",va="center",fontsize=14,fontweight="bold")
    head.text(.5,.18,subtitle,ha="center",va="center",fontsize=10,color="#40546b")
    head.axis("off")
    for i,target in enumerate((labels[:,0]*6.4,labels[:,1])):
        ax=fig.add_subplot(gs[i+1,j])
        limit=[15,.65][i]
        plane=projection[indices]
        cloud=ax.scatter(*plane.T,c=target[indices],vmin=-limit,vmax=limit,cmap="RdBu_r",
                         s=13,linewidths=0,alpha=.68)
        ax.set_xlim(-3.0,3.0)
        ax.set_ylim(-3.0,3.0)
        ax.set_xticks([-2,0,2])
        ax.set_yticks([-2,0,2])
        ax.set_aspect("equal",adjustable="box")
        ax.set_axisbelow(True)
        ax.grid(color="#e4eaf0",linewidth=.65)
        ax.set_ylabel(captions[1],fontsize=10)
        if i==1: ax.set_xlabel(captions[0],fontsize=10)
        ax.spines[["top","right"]].set_visible(False)
        if j==2:
            cax=fig.add_subplot(gs[i+1,3])
            scalar=plt.cm.ScalarMappable(cmap="RdBu_r",norm=Normalize(-limit,limit))
            bar=fig.colorbar(scalar,cax=cax,extend="both")
            bar.set_label(["Ground-truth X offset (px)","Ground-truth log width / height"][i],fontsize=10)
            bar.outline.set_visible(False)
            bar.ax.tick_params(length=3,labelsize=9)
fig.savefig(out,dpi=170,facecolor="white")
print(out)
