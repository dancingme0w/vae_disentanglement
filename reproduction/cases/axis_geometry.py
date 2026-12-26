import json
from pathlib import Path

import numpy as np
from scipy.special import expit

from ..numpy_model import decode, encode, load_model, render
from ..geometry import decode_images, jacobians, projection, shapes, targets
from ..rbf import rb
from ..paths import BUILD, FIGURES, axis_run

BUILD.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

conditions=((0,0),(25,0),(25,1))
fit_images,fit_factors=render(2027,2048)
test_images,test_factors=render(2026,2048)
fixture,_=render(2026,12)
rng=np.random.default_rng(6405)
fit_noise=rng.standard_normal((len(fit_images),5),dtype=np.float32)
test_noise=rng.standard_normal((len(test_images),5),dtype=np.float32)
fit_indices=rng.choice(len(fit_images),128,replace=False)
test_indices=rng.choice(len(test_images),128,replace=False)
y,x=np.indices((64,64),dtype=np.float32)

fit_targets,test_targets=targets(fit_factors),targets(test_factors)

def probe(fit,test,*,nonlinear):
    center,sd=fit.mean(0),fit.std(0)
    f,t=(fit-center)/sd,(test-center)/sd
    if nonlinear:
        pred=rb(f,t,fit_targets)
    else:
        a=np.column_stack((np.ones(len(f)),f))
        b=np.column_stack((np.ones(len(t)),t))
        pred=b@np.linalg.lstsq(a,fit_targets,rcond=None)[0]
    return (1-np.mean((test_targets-pred)**2,axis=0)/np.var(test_targets,axis=0)).tolist()

results={}
for gamma,seed in conditions:
    name=f"a0-b1-g{gamma}-seed{seed}"
    path=axis_run(0,1,gamma,seed)
    weights=load_model(path,0,1,gamma,seed)
    with np.load(path/"evaluation/visuals.npz") as saved:
        np.testing.assert_array_equal(fixture[:,0],saved["source"])
        discrepancy=float(np.max(np.abs(decode_images(encode(fixture,weights)[0],weights)-saved["reconstruction"])))
        assert discrepancy<5e-5
    fmu,flv=encode(fit_images,weights)
    tmu,tlv=encode(test_images,weights)
    fit=fmu+np.exp(.5*flv)*fit_noise
    test=tmu+np.exp(.5*tlv)*test_noise
    sm,sigma=fit.mean(0),fit.std(0)
    jac=jacobians(np.concatenate((fit[fit_indices],test[test_indices])),weights,sigma,.06)
    fit_jac,test_jac=np.split(jac,2)
    p2,p2_share,fit_spectrum=projection(fit_jac,test_jac,[0,1],2)
    p3,p3_share,_=projection(fit_jac,test_jac,[0,1],3)
    unit_share=[projection(fit_jac,test_jac,[i],1)[1] for i in range(4)]
    linear=probe(fit,test,nonlinear=False)
    full=probe(fit,test,nonlinear=True)
    plane_rbf=probe(((fit-sm)/sigma)@p2,((test-sm)/sigma)@p2,nonlinear=True)
    pair_rbf=probe(fit[:,[2,3]],test[:,[2,3]],nonlinear=True) if seed==1 else None
    row={
        "probe_targets":["X position","log aspect ratio","Y position","log area"],
        "linear":linear, "full_rbf":full, "plane_rbf":plane_rbf, "native_horseshoe_pair_rbf":pair_rbf,
        "local_gradient_coverage_rank2":p2_share,"local_gradient_coverage_rank3":p3_share,
        "local_gradient_rank1_per_factor":unit_share,"fit_gradient_energy_spectrum":fit_spectrum,
    }
    results[name]=row
    print(name,json.dumps(row),flush=True)
(BUILD/"axis_geometry.json").write_text(json.dumps(results,indent=2)+"\n")
