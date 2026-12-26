import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import expit

from ..angles import (
    ANGLE_RANGE, X, Y, angular_mae, batched_decode, draw_clear,
    factors, fit_predict, geometry, phase, posterior_draw, render, target,
)
from ..numpy_model import encode, load_model
from ..paths import BUILD, FIGURES, ORIENTATION_RUNS

BUILD.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

from ..rbf import rb

root = ORIENTATION_RUNS

conditions=[(0,1,0),(0,1,10),(0,11,0),(0,11,10),(10,11,10)]
fit,test=draw_clear(6300,2048),draw_clear(6302,2048)
inputs_fit,inputs_test=render(fit),render(test)
branch_fit,branch_test=fit[:,0]>0,test[:,0]>0
degrees_fit,degrees_test=np.rad2deg(fit[:,4]),np.rad2deg(test[:,4])
rng=np.random.default_rng(6570)
noise_fit=rng.standard_normal((len(fit),5),dtype=np.float32)
noise_test=rng.standard_normal((len(test),5),dtype=np.float32)
n_centers=16
steps=np.linspace(2,88,15,dtype=np.float32)
centers=np.random.default_rng(6571).uniform(-1,1,(n_centers,2)).astype(np.float32)
controlled=np.zeros((2,n_centers,len(steps),5),dtype=np.float32)
controlled[0,:,:,0]=-np.log(1.8)/.2
controlled[1,:,:,0]=np.log(1.8)/.2
controlled[:,:,:,2:4]=centers[None,:,None,:]
controlled[:,:,:,4]=np.deg2rad(steps)[None,None,:]
sweep_images=render(controlled.reshape(-1,5))
sweep_noise=np.broadcast_to(rng.standard_normal((2,n_centers,1,5),dtype=np.float32),controlled.shape).reshape(-1,5)

def probe(f,t,y):
    center,scale=f.mean(0),f.std(0)
    return rb((f-center)/scale,(t-center)/scale,y)

def as_local_angle(estimate,known_branch):
    base=estimate-90*known_branch
    return (base-45+90)%180-90+45

lines={}
rows=[]
for a,b,g in conditions:
    label=f"a{a}-b{b}-g{g}"
    path=root/label
    w=load_model(path,a,b,g,0)
    fixture=render(factors(np.random.default_rng(2026),128)[:12])
    with np.load(path/"evaluation/visuals.npz") as saved:
        np.testing.assert_array_equal(saved["originals"],fixture[:,0])
        assert np.max(np.abs(batched_decode(encode(fixture,w)[0],w)-saved["reconstructions"]))<5e-5
    zf=posterior_draw(inputs_fit,w,noise_fit)
    zt=posterior_draw(inputs_test,w,noise_test)
    branch_score=probe(zf,zt,branch_fit[:,None].astype(np.float32))[:,0]
    branch_pred=branch_score>=.5
    predicted_theta=probe(zf,zt,degrees_fit[:,None])[:,0]
    theta_with_branch=probe(np.column_stack([zf,branch_fit]),np.column_stack([zt,branch_test]),degrees_fit[:,None])[:,0]
    def angle_score(pred):
        return {
            "mae":float(np.mean(np.abs(degrees_test-pred))),
            "r2":float(1-np.mean((degrees_test-pred)**2)/np.var(degrees_test)),
        }
    metrics={
        "name":label,
        "branch_accuracy":float(np.mean(branch_pred==branch_test)),
        "renderer_angle":angle_score(predicted_theta),
        "renderer_angle_with_true_branch":angle_score(theta_with_branch),
        "branch_only_reference_mae":float(np.mean(np.abs(degrees_test-np.where(
            branch_test,np.median(degrees_fit[branch_fit]),np.median(degrees_fit[~branch_fit]))))),
    }
    sweep_codes=posterior_draw(sweep_images,w,sweep_noise)
    sweep_prob=batched_decode(sweep_codes,w)
    physical,clear=geometry(sweep_prob)
    physical=np.rad2deg(physical.reshape(2,n_centers,len(steps)))
    clear=clear.reshape(2,n_centers,len(steps))
    local=as_local_angle(physical,np.arange(2)[:,None,None])
    slope=np.sum((local-local.mean(axis=-1,keepdims=True))*(steps-steps.mean()),axis=-1)/np.sum((steps-steps.mean())**2)
    metrics["median_sweep_slope_by_branch"]=np.median(slope,axis=1).tolist()
    metrics["usable_sweep_outputs_by_branch"]=clear.sum(axis=(1,2)).tolist()
    lines[label]=np.where(clear,local,np.nan)
    rows.append(metrics)
    print(json.dumps(metrics),flush=True)

fig,axes=plt.subplots(1,2,figsize=(10.7,5.25),sharex=True,sharey=True)
fig.subplots_adjust(left=.085,right=.975,top=.74,bottom=.22,wspace=.15)
fig.text(.04,.936,"Does each shape branch retain its rotation?",fontsize=20,fontweight="bold")
fig.text(.04,.882,"Gaussian-only · Seed 0 · Axis ratio 1.8 · Same 16 centers and posterior draws per condition",
         fontsize=10.5,color="#40546b")
display=[
    ("a0-b1-g10","α = 0, β = 1, γ = 10","#346d9c"),
    ("a0-b11-g10","α = 0, β = 11, γ = 10","#c95747"),
    ("a10-b11-g10","α = 10, β = 11, γ = 10","#3c8564"),
]
for i,ax in enumerate(axes):
    ax.plot(steps,steps,"--",color="#9aa6b0",linewidth=1.1,label="Perfect angle tracking")
    for key,name,color in display:
        curves=lines[key][i]
        center=np.nanmedian(curves,axis=0)
        lo,hi=np.nanquantile(curves,[.25,.75],axis=0)
        ax.plot(steps,center,marker="o",ms=3,color=color,lw=2,label=name)
        ax.fill_between(steps,lo,hi,color=color,alpha=.16)
    ax.set_title(["Local X radius is longer","Local Y radius is longer"][i],loc="left",fontsize=12,fontweight="bold")
    ax.set_xlabel("Input renderer angle (°)")
    ax.set(xlim=(0,90),ylim=(-4,94),xticks=[0,15,30,45,60,75,90],yticks=[0,15,30,45,60,75,90])
    ax.set_axisbelow(True)
    ax.grid(color="#e4eaf0",lw=.7)
    ax.spines[["top","right"]].set_visible(False)
axes[0].set_ylabel("Decoded angle within shape branch (°)")
handles,labels=axes[0].get_legend_handles_labels()
fig.legend(handles,labels,loc="lower center",bbox_to_anchor=(.5,.022),ncol=2,frameon=False,fontsize=10)
fig.text(.97,.12,"Median and interquartile range",fontsize=8.5,ha="right",color="#40546b")
out=FIGURES/"orientation-within-shape-branch.png"
fig.savefig(out,dpi=172,facecolor="white")
plt.close(fig)
(BUILD/"orientation_branches.json").write_text(json.dumps(rows,indent=2)+"\n")
print(out,flush=True)
