import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import expit

from ..numpy_model import decode, encode, load_model, render
from ..geometry import decode_images, jacobians, projection, shapes, targets
from ..rbf import rb
from ..paths import BUILD, FIGURES, axis_run

BUILD.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

root=axis_run(0,1,0,0)
weights=load_model(root,0,1,0,0)
fixture,_=render(2026,12)
with np.load(root/"evaluation/visuals.npz") as existing:
    np.testing.assert_array_equal(fixture[:,0],existing["source"])
    assert np.max(np.abs(decode_images(encode(fixture,weights)[0],weights)-existing["reconstruction"]))<5e-5

fit_images,fit_factors=render(2027,2048)
test_images,test_factors=render(2026,2048)
fit_targets,test_targets=targets(fit_factors),targets(test_factors)
rng=np.random.default_rng(6405)
fit_noise=rng.standard_normal((len(fit_images),5),dtype=np.float32)
test_noise=rng.standard_normal((len(test_images),5),dtype=np.float32)
fit_indices=rng.choice(len(fit_images),128,replace=False)
fit_mu,fit_logvar=encode(fit_images,weights)
test_mu,test_logvar=encode(test_images,weights)
fit=fit_mu+np.exp(.5*fit_logvar)*fit_noise
test=test_mu+np.exp(.5*test_logvar)*test_noise
center,scale=fit.mean(0),fit.std(0)
sf,st=(fit-center)/scale,(test-center)/scale

jac=jacobians(fit[fit_indices],weights,scale,.06)
p2,_,_=projection(jac,jac,[0,1],2)
_,_,right=np.linalg.svd(p2.T,full_matrices=True)
complement=right[2:].T
left,_,right=np.linalg.svd((sf@complement).T@((fit_targets[:,2:]-fit_targets[:,2:].mean(0))/fit_targets[:,2:].std(0)),full_matrices=True)
chart=complement@np.column_stack([left[:,:2]@right,left[:,2:]])
basis=np.column_stack([p2,chart])
np.testing.assert_allclose(basis.T@basis,np.eye(5),atol=1e-6)
extra=basis[:,4]
raw_weights=extra/scale
projected_mu=(test_mu-center)@raw_weights
projected_var=np.exp(test_logvar)@(raw_weights**2)
prior_mu=-center@raw_weights
prior_var=np.sum(raw_weights**2)
projected_kl=.5*((projected_var+(projected_mu-prior_mu)**2)/prior_var-1+np.log(prior_var/projected_var))

aligned_fit,aligned_test=sf@basis,st@basis
def probe(cols):
    fit_part,test_part=aligned_fit[:,cols],aligned_test[:,cols]
    center,scale=fit_part.mean(0),fit_part.std(0)
    predicted=rb((fit_part-center)/scale,(test_part-center)/scale,fit_targets)
    return (1-np.mean((predicted-test_targets)**2,axis=0)/test_targets.var(0)).tolist()

probe_scores={label:probe(cols) for label,cols in [
    ("all",[0,1,2,3,4]),("other_four",[0,1,2,3]),("fifth_only",[4]),
]}

# Pick representative images in ground-truth space before inspecting the walks.
example_targets=np.array([
    [0.,-.2,-.85,-.4],
    [.3,-.25,.65,.45],
    [-.55,.45,-.25,.5],
    [.8,.25,.3,-.55],
])
examples=np.argmin(np.sum((test_factors[None]-example_targets[:,None])**2,axis=2),axis=1)
central=np.argsort(np.sum(test_factors**2,axis=1))[:24]
anchors=np.r_[examples,central]
anchor=aligned_test[anchors]
steps=np.quantile(aligned_fit[:,4],np.linspace(.05,.95,9))
walks=np.broadcast_to(anchor[:,None,:],(len(anchor),len(steps),5)).copy()
walks[:,:,4]=steps
latent=(walks@basis.T*scale+center).reshape(-1,5).astype(np.float32)
np.testing.assert_allclose((((latent-center)/scale)@basis).reshape(walks.shape)[:,:,:4],walks[:,:,:4],atol=2e-6)
frames=decode_images(latent,weights).reshape(len(anchor),len(steps),64,64)
base=decode_images(test[anchors],weights)
geo=shapes(frames)
base_geo=shapes(base)
ranges=np.ptp(geo[len(examples):],axis=1)
delta=geo[:,-1]-geo[:,0]
metrics={
    "probe_targets":["X position","log aspect ratio","Y position","log area"],
    "readout_r2":probe_scores,
    "projected_kl_mean_nats":float(np.mean(projected_kl)),
    "conditional_sd_relative_to_prior":float(np.median(np.sqrt(projected_var/prior_var))),
    "sd_of_posterior_means_relative_to_prior":float(np.std(projected_mu)/np.sqrt(prior_var)),
    "median_decoder_walk_ranges":np.median(ranges,axis=0).tolist(),
    "representative_walk_endpoints":delta[:len(examples)].tolist(),
    "central_anchor_count":len(central),
}
(BUILD/"axis_fifth.json").write_text(json.dumps(metrics,indent=2)+"\n")
print(json.dumps(metrics,indent=2),flush=True)

plt.rcParams.update({"font.size":11,"font.family":"DejaVu Sans","text.color":"#172435",
                     "mathtext.fontset":"dejavusans"})
fig=plt.figure(figsize=(12.3,6.45),facecolor="white")
fig.text(.04,.94,"Walking the fifth fitted direction",fontsize=21,fontweight="bold")
fig.text(.04,.887,"Axis-aligned ellipses · α = 0, β = 1, γ = 0 · Seed 0 · Four fitted directions held fixed",
         fontsize=11.5,color="#40546b")
selected=(0,2,4,6,8)
labels=("Input","Reconstruction","5th","27th","50th","72nd","95th")
gs=fig.add_gridspec(4,8,width_ratios=[.64,1,1,1,1,1,1,1],left=.04,right=.975,bottom=.065,top=.80,wspace=.125,hspace=.19)
for i,index in enumerate(examples):
    label=fig.add_subplot(gs[i,0])
    label.text(0,.5,f"Input {i+1}",va="center",fontsize=11,fontweight="bold")
    label.axis("off")
    row=[test_images[index,0],base[i],*frames[i,list(selected)]]
    for j,image in enumerate(row):
        ax=fig.add_subplot(gs[i,j+1])
        ax.imshow(image,cmap="gray",vmin=0,vmax=1,interpolation="nearest")
        if i==0:
            ax.set_title(labels[j],fontsize=10,pad=7)
        ax.axis("off")
out=FIGURES/"default-fifth-direction-walk.png"
fig.savefig(out,dpi=172,facecolor="white")
print(out,flush=True)
