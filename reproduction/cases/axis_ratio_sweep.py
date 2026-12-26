from itertools import product
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import expit
from ..numpy_model import decode, encode, load_model, render
from ..paths import BUILD, FIGURES, axis_run

BUILD.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)
OUT = BUILD

LEVELS=np.linspace(-.6,.6,9,dtype=np.float32)
CENTERS=np.array(tuple(product((19.2,25.6,32,38.4,44.8),repeat=2)),dtype=np.float32)
EPS=np.random.default_rng(2462).standard_normal((8,len(CENTERS),1,5),dtype=np.float32)
GRID_Y,GRID_X=np.indices((64,64),dtype=np.float32)
u=GRID_Y-CENTERS[:,0,None,None,None]
v=GRID_X-CENTERS[:,1,None,None,None]
ry=10*np.exp(-LEVELS[None,:,None,None]/2)
rx=10*np.exp(LEVELS[None,:,None,None]/2)
SOURCE=(((u/ry)**2+(v/rx)**2)<=1).astype(np.float32)

def image_probabilities(code, weights):
    return np.concatenate([expit(decode(code[i:i+48], weights)) for i in range(0, len(code), 48)])

def measured_ratio(prob):
    mask=(prob>=.5).astype(np.float64)
    area=mask.sum(axis=(-2,-1))
    mass=np.where(area>0,area,np.nan)
    cx=(mask*GRID_X).sum(axis=(-2,-1))/mass
    cy=(mask*GRID_Y).sum(axis=(-2,-1))/mass
    vx=(mask*(GRID_X-cx[...,None,None])**2).sum(axis=(-2,-1))/mass
    vy=(mask*(GRID_Y-cy[...,None,None])**2).sum(axis=(-2,-1))/mass
    with np.errstate(invalid='ignore',divide='ignore'):
        return np.where((vx>0)&(vy>0),.5*np.log(vx/vy),np.nan)

def slope(data):
    y=np.nanmean(data.reshape(-1,len(LEVELS)),axis=0)
    return float(np.polyfit(LEVELS,y,1)[0])

print('source',slope(measured_ratio(SOURCE)),flush=True)
for beta,label in ((1,'control'),(51,'heavy')):
    path=axis_run(0,beta,0,0)
    p=load_model(path,0,beta,0,0)
    fixture,_=render(2026,12)
    with np.load(path/'evaluation'/'visuals.npz') as saved:
        assert np.array_equal(fixture[:,0],saved['source'])
        fixture_mu,_=encode(fixture,p)
        diff=float(np.max(np.abs(image_probabilities(fixture_mu,p)-saved['reconstruction'])))
        assert diff<.00005, (beta,diff)
    sz=SOURCE.shape
    mu,lv=encode(SOURCE.reshape(-1,1,64,64),p)
    mean=image_probabilities(mu,p).reshape(sz)
    codes=mu.reshape(len(CENTERS),len(LEVELS),5)
    sigma=np.exp(.5*lv).reshape(len(CENTERS),len(LEVELS),5)
    draws=(codes+EPS*sigma).reshape(-1,5)
    sampled=image_probabilities(draws,p).reshape(len(EPS),*sz)
    pairs=np.stack([codes[:,0],codes[:,-1]],axis=1)
    swaps={}
    for kind,indices in {'near_prior':[1,3],'active':[0,2,4]}.items():
        swapped=pairs.copy()
        swapped[...,indices]=pairs[:,::-1,indices]
        swaps[kind]=measured_ratio(image_probabilities(swapped.reshape(-1,5),p).reshape(len(CENTERS),2,64,64))
    mean_r=measured_ratio(mean)
    sampled_r=measured_ratio(sampled)
    print('beta',beta,'slope deterministic/stochastic',slope(mean_r),slope(sampled_r),
          'endpoints',np.nanmean(mean_r,axis=0)[[0,-1]].tolist(),
          np.nanmean(sampled_r,axis=(0,1))[[0,-1]].tolist(),
          'valid fractions',float(np.isfinite(mean_r).mean()),float(np.isfinite(sampled_r).mean()),
          'swap delta near-prior/active',[(k,float(np.nanmean((dr-mean_r[:,[0,-1]])*np.array([1,-1])))) for k,dr in swaps.items()],flush=True)
    np.savez_compressed(OUT/f'{label}.npz',levels=LEVELS,centers=CENTERS,source=SOURCE[12],
        input_ratio=measured_ratio(SOURCE),mean_ratios=mean_r,sample_ratios=sampled_r,
        near_prior_swap=swaps['near_prior'],active_swap=swaps['active'],mean_example=mean[12],
        sample_example=sampled[0,12],means_latent=codes)

with np.load(OUT/"control.npz") as control, np.load(OUT/"heavy.npz") as heavy:
    rows = [
        ("Input", control["source"]),
        ("β = 1 · mean decode", control["mean_example"]),
        ("β = 51 · mean decode", heavy["mean_example"]),
        ("β = 51 · sample decode", heavy["sample_example"]),
    ]
    fig = plt.figure(figsize=(12, 6))
    fig.text(.04,.94,"Varying aspect ratio at fixed area and center",fontsize=19,fontweight="bold")
    grid = fig.add_gridspec(4,10,width_ratios=[2.5,*([1]*9)],
                           left=.04,right=.98,top=.86,bottom=.06,hspace=.18,wspace=.1)
    for i,(name,images) in enumerate(rows):
        label=fig.add_subplot(grid[i,0])
        label.text(0,.5,name,va="center",fontsize=11,fontweight="bold")
        label.axis("off")
        for j,image in enumerate(images):
            ax=fig.add_subplot(grid[i,j+1])
            ax.imshow(image,cmap="gray",vmin=0,vmax=1,interpolation="nearest")
            if i==0:
                ax.set_title(f"{np.exp(LEVELS[j]):.2f}",fontsize=9)
            ax.axis("off")
    fig.savefig(FIGURES/"beta51-ratio-sweep-recon.png",dpi=164,facecolor="white")
    plt.close(fig)
