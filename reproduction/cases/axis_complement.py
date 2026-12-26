import json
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

checkpoint=axis_run(0,1,0,0)
weights=load_model(checkpoint,0,1,0,0)
fixture,_=render(2026,12)
with np.load(checkpoint/"evaluation/visuals.npz") as saved:
    np.testing.assert_array_equal(fixture[:,0],saved["source"])
    assert np.max(np.abs(decode_images(encode(fixture,weights)[0],weights)-saved["reconstruction"]))<5e-5

fit_images,fit_factors=render(2027,2048)
test_images,test_factors=render(2026,2048)
rng=np.random.default_rng(6405)
fit_noise=rng.standard_normal((len(fit_images),5),dtype=np.float32)
test_noise=rng.standard_normal((len(test_images),5),dtype=np.float32)
jac_fit_indices=rng.choice(len(fit_images),128,replace=False)
fit_targets,test_targets=targets(fit_factors),targets(test_factors)
fit_mu,fit_logvar=encode(fit_images,weights)
test_mu,test_logvar=encode(test_images,weights)
fit=fit_mu+np.exp(.5*fit_logvar)*fit_noise
test=test_mu+np.exp(.5*test_logvar)*test_noise
center,scale=fit.mean(0),fit.std(0)
sf,st=(fit-center)/scale,(test-center)/scale

jac=jacobians(fit[jac_fit_indices],weights,scale,.06)
p2,_,_=projection(jac,jac,[0,1],2)
_,_,right=np.linalg.svd(p2.T,full_matrices=True)
complement=right[2:].T
left,_,right=np.linalg.svd((sf@complement).T @ ((fit_targets[:,2:]-fit_targets[:,2:].mean(0))/fit_targets[:,2:].std(0)),full_matrices=True)
chart=complement@np.column_stack([left[:,:2]@right,left[:,2:]])
fit_chart,test_chart=sf@chart,st@chart

def score(fit_code,test_code):
    center=fit_code.mean(0)
    sigma=fit_code.std(0)
    f=(fit_code-center)/sigma
    t=(test_code-center)/sigma
    a=np.column_stack((np.ones(len(f)),f))
    b=np.column_stack((np.ones(len(t)),t))
    linear=b@np.linalg.lstsq(a,fit_targets,rcond=None)[0]
    nonlinear=rb(f,t,fit_targets)
    return {key:(1-np.mean((pred-test_targets)**2,axis=0)/test_targets.var(0)).tolist()
            for key,pred in [("linear",linear),("rbf",nonlinear)]}

apparent_correlations=np.corrcoef(test_chart.T)
def mutual_information(a,b,seed):
    def bins(x):
        return np.searchsorted(np.quantile(x,np.arange(1,16)/16),x)
    def compute(x,y):
        joint=np.bincount(16*x+y,minlength=16**2).reshape(16,16)/len(x)
        independent=joint.sum(1)[:,None]*joint.sum(0)
        nonzero=joint>0
        return float(np.sum(joint[nonzero]*np.log(joint[nonzero]/independent[nonzero])))
    x,y=bins(a),bins(b)
    rng=np.random.default_rng(seed)
    baseline=float(np.mean([compute(x,rng.permutation(y)) for _ in range(24)]))
    return compute(x,y)-baseline

all_scores={
    "full":score(sf,st),"remaining_3d":score(fit_chart,test_chart),
    "aligned_2d":score(fit_chart[:,:2],test_chart[:,:2]),
    "y_axis":score(fit_chart[:,[0]],test_chart[:,[0]]),
    "area_axis":score(fit_chart[:,[1]],test_chart[:,[1]]),
    "leftover_axis":score(fit_chart[:,[2]],test_chart[:,[2]]),
}
for i in range(5):
    all_scores[f"native_z{i}"]=score(sf[:,[i]],st[:,[i]])
print("order: X position, log aspect, Y position, log area",flush=True)
for key,value in all_scores.items():
    print(key, {k:np.round(v,4).tolist() for k,v in value.items()},flush=True)
print("remaining Pearson\n",np.round(apparent_correlations,3),flush=True)
mi=mutual_information(test_chart[:,0],test_chart[:,1],6408)
print("Y/area empirical binned MI above shuffle baseline:",mi,flush=True)

# Constrain the walks to the three-dimensional complement, leaving the original
# two-dimensional projection fixed throughout each walk.
candidate=np.argsort(np.sum((test_factors[:,[0,1,2,3]])**2,axis=1))[:24]
original=st[candidate]
base=original@chart
steps=np.quantile(fit_chart,np.linspace(.05,.95,9),axis=0).T
full_walks=[]
for j in range(3):
    controls=(steps[j][None,:]-base[:,j,None])[...,None]
    code=original[:,None,:]+controls*chart[:,j]
    np.testing.assert_allclose(code@p2,np.broadcast_to((original@p2)[:,None,:],(len(original),len(steps[j]),2)),atol=2e-6)
    probs=decode_images((code*scale+center).astype(np.float32).reshape(-1,5),weights)
    full_walks.append(shapes(probs).reshape(len(original),len(steps[j]),4))
walk_ranges=np.median(np.ptp(np.stack(full_walks),axis=2),axis=1)
print("decoder factor ranges in complement walks\n",np.round(walk_ranges,4),flush=True)
results={"score":all_scores,"pearson":apparent_correlations.tolist(),"mi_nats_above_shuffle":mi,
         "median_walk_ranges":walk_ranges.tolist(),"n_test":len(test),"n_walks":len(original)}
(BUILD/"axis_complement.json").write_text(json.dumps(results,indent=2)+"\n")

plot_idx=np.random.default_rng(6410).choice(len(test),size=1500,replace=False)
standard=(test_chart-fit_chart.mean(0))/fit_chart.std(0)
fig=plt.figure(figsize=(10.3,5.55),facecolor="white")
fig.text(.045,.943,"Y position and area in the remaining latent subspace",fontsize=18,fontweight="bold")
fig.text(.045,.882,"γ = 0 · seed 0  ·  Projection onto two directions orthogonal to the X-position / aspect-ratio plane",
         fontsize=10.4,color="#40546b")
grid=fig.add_gridspec(1,5,width_ratios=[1,.060,.19,1,.060],left=.075,right=.942,bottom=.13,top=.79,wspace=.21)
for i,(c,title,vmax) in enumerate([
    (test_targets[:,2]*6.4,"Ground-truth Y offset (px)",15),
    (test_targets[:,3],"Ground-truth log area",.65),
]):
    ax=fig.add_subplot(grid[0,3*i])
    cloud=ax.scatter(*standard[plot_idx,:2].T,c=c[plot_idx],s=17,alpha=.68,linewidths=0,
                     cmap="RdBu_r",norm=Normalize(-vmax,vmax))
    ax.set_title(title,fontsize=12,loc="left",fontweight="bold",pad=8)
    ax.set_xlabel("Fitted Y-position direction")
    if i==0: ax.set_ylabel("Fitted area direction")
    ax.spines[["top","right"]].set_visible(False)
    ax.grid(color="#e5eaf0",linewidth=.7)
    ax.set_axisbelow(True)
    bar=fig.colorbar(cloud,cax=fig.add_subplot(grid[0,3*i+1]),extend="both")
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=3,labelsize=9)
out=FIGURES/"default-y-position-area-coloring.png"
fig.savefig(out,dpi=172,facecolor="white")
print(out,flush=True)
