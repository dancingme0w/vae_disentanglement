import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import expit

from ..numpy_model import decode, encode, load_model, render
from ..paths import BUILD, FIGURES, axis_run

BUILD.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)
out = FIGURES

WALKS = ("native", "aligned")
gammas = (0, 25)
names = ("Y scale", "X scale", "Y position", "X position")
percentiles = np.linspace(.05, .95, 9)
display_columns = (0, 2, 4, 6, 8)
rng = np.random.default_rng(6401)
fit_x, fit_target = render(2027, 4096)
check_x, _ = render(2026, 12)
test_x, _ = render(6402, 16)
y, x = np.indices((64,64), dtype=np.float32)
anchor_ground_truth = np.array([.4, -.25, 0, 0], dtype=np.float32)
ry, rx = 10*np.exp(.2*anchor_ground_truth[:2])
anchor_image = ((((y-32)/ry)**2+((x-32)/rx)**2)<=1).astype(np.float32)[None,None]
anchors = np.concatenate([anchor_image,test_x],axis=0)
fit_eps = rng.standard_normal((len(fit_x),5),dtype=np.float32)
anchor_eps = rng.standard_normal((len(anchors),5),dtype=np.float32)

def decode_latents(z, weights):
    return np.concatenate([expit(decode(z[i:i+32],weights)) for i in range(0,len(z),32)])

def aligned_fit(draw, target):
    center = draw.mean(axis=0)
    centered_targets = (target-target.mean(axis=0))/target.std(axis=0)
    left, _, right = np.linalg.svd((draw-center).T@centered_targets,full_matrices=True)
    return center, np.column_stack([left[:,:target.shape[1]]@right,left[:,target.shape[1]:]])

def latent_walks(fit, base, width):
    controls = np.quantile(fit[:,:width],percentiles,axis=0).T
    walks = np.broadcast_to(base[:,None,None,:],(len(base),width,len(percentiles),base.shape[1])).copy()
    for i in range(width):
        walks[:,i,:,i]=controls[i]
    return walks

def measured(images):
    mask=images>=.5
    area=mask.sum(axis=(-2,-1))
    safe=np.maximum(area,1)
    cy=(mask*y).sum(axis=(-2,-1))/safe
    cx=(mask*x).sum(axis=(-2,-1))/safe
    vy=(mask*(y-cy[...,None,None])**2).sum(axis=(-2,-1))/safe
    vx=(mask*(x-cx[...,None,None])**2).sum(axis=(-2,-1))/safe
    scale_y=np.log(np.maximum(vy,1e-8)/25)/.4
    scale_x=np.log(np.maximum(vx,1e-8)/25)/.4
    factors=np.stack([scale_y,scale_x,(cy-32)/6.4,(cx-32)/6.4],axis=-1)
    return np.where((area>=6)[...,None],factors,np.nan)

cases={}
results={}
for gamma in gammas:
    checkpoint = axis_run(0,1,gamma,0)
    weights=load_model(checkpoint,0,1,gamma,0)
    verify,_=encode(check_x,weights)
    with np.load(checkpoint/"evaluation/visuals.npz") as existing:
        assert np.array_equal(check_x[:,0],existing["source"])
        decoder_error=float(np.max(np.abs(decode_latents(verify,weights)-existing["reconstruction"])))
        assert decoder_error<5e-5, decoder_error
    fmu,flv=encode(fit_x,weights)
    amu,alv=encode(anchors,weights)
    fit=fmu+np.exp(.5*flv)*fit_eps
    anchor=amu+np.exp(.5*alv)*anchor_eps
    center,rotation=aligned_fit(fit,fit_target)
    native=latent_walks(fit,anchor,5)
    aligned=latent_walks((fit-center)@rotation,(anchor-center)@rotation,4)@rotation.T+center
    metrics=json.loads((checkpoint/"evaluation"/"metrics.json").read_text())
    frames={}
    report={"decoder_fixture_error":decoder_error,"recon_nll":metrics["reconstruction_nll"],"tc":metrics["tc"]}
    for tag,codes in zip(WALKS,(native,aligned),strict=True):
        images=decode_latents(codes.reshape(-1,5).astype(np.float32),weights).reshape(*codes.shape[:-1],64,64)
        frames[tag]=images[0]
        geometry=measured(images)
        ranges=np.nanmax(geometry,axis=2)-np.nanmin(geometry,axis=2)
        report[tag]={"anchor_ranges":ranges[0].tolist(),"median_ranges":np.nanmedian(ranges[1:],axis=0).tolist(),
                     "anchor_measurements":geometry[0].tolist()}
    cases[gamma]=frames
    results[gamma]=report
    for tag in WALKS:
        print(f"γ={gamma} {tag} anchor excursions")
        print(np.round(np.array(report[tag]["anchor_ranges"]),2))
        print("median excursions over 16 held-out anchors")
        print(np.round(np.array(report[tag]["median_ranges"]),2))
(BUILD/"axis_walks.json").write_text(json.dumps(results,indent=2)+"\n")

plt.rcParams.update({"font.size":11,"font.family":"DejaVu Sans","text.color":"#172435",
                     "mathtext.fontset":"dejavusans"})
for tag,row_labels,title,output in [
    ("native", tuple(f"$z_{i}$" for i in range(5)), "Native-coordinate walks on axis-aligned ellipses",
     "gamma0-vs-gamma25-native-walks.png"),
    ("aligned", names, "Factor-aligned walks on axis-aligned ellipses",
     "gamma0-vs-gamma25-factor-walks.png"),
]:
    fig=plt.figure(figsize=(13,7.1 if tag=="native" else 6.1))
    fig.text(.032,.945,title,fontsize=21,fontweight="bold")
    fig.text(.032,.888,"α = 0, β = 1, seed 0  ·  Same input in both models  ·  5th–95th percentile per walk",
             fontsize=11.5,color="#40546b")
    widths=[1.3,*([1]*5),.38,*([1]*5)]
    gs=fig.add_gridspec(len(row_labels)+1,12,width_ratios=widths,height_ratios=[.32,*([1]*len(row_labels))],
                        left=.032,right=.977,top=.85,bottom=.065,wspace=.12,hspace=.16)
    for j,gamma in enumerate(gammas):
        first=1 if j==0 else 7
        heading=fig.add_subplot(gs[0,first:first+5])
        heading.text(.5,.5,f"γ = {gamma}",ha="center",va="center",fontsize=14,fontweight="bold")
        heading.axis("off")
    for i,name in enumerate(row_labels):
        label=fig.add_subplot(gs[i+1,0])
        label.text(0,.5,name,ha="left",va="center",fontsize=13,fontweight="bold")
        label.axis("off")
        for group,gamma in enumerate(gammas):
            first=1 if group==0 else 7
            for j,k in enumerate(display_columns):
                ax=fig.add_subplot(gs[i+1,first+j])
                ax.imshow(cases[gamma][tag][i,k],cmap="gray",vmin=0,vmax=1,interpolation="nearest")
                ax.axis("off")
    fig.savefig(out/output,dpi=168,facecolor="white")
    plt.close(fig)
