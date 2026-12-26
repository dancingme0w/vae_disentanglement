import json
from itertools import combinations
from pathlib import Path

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

root = ORIENTATION_RUNS
output = BUILD / 'orientation'
output.mkdir(exist_ok=True)

settings=((1,0),(1,10),(11,0),(11,10))
fit=draw_clear(6300,2048)
select=draw_clear(6301,512)
test=draw_clear(6302,2048)
evaluation=np.concatenate([select,test])
fit_images=render(fit)
eval_images=render(evaluation)
noise_rng=np.random.default_rng(6305)
fit_noise=noise_rng.standard_normal((len(fit),5),dtype=np.float32)
eval_noise=noise_rng.standard_normal((len(evaluation),5),dtype=np.float32)

pair_rng=np.random.default_rng(6303)
pair_source=draw_clear(6304,256)
pair_target=pair_source.copy()
pair_source[:,4]=pair_rng.uniform(0,float(ANGLE_RANGE)/3,len(pair_source))
pair_target[:,4]=pair_rng.uniform(2*float(ANGLE_RANGE)/3,float(ANGLE_RANGE),len(pair_source))
receiver=np.concatenate([pair_source,pair_target])
donor=np.concatenate([pair_target,pair_source])
receiver_images,donor_images=render(receiver),render(donor)
pair_noise=pair_rng.standard_normal((len(receiver),5),dtype=np.float32)
eligible=geometry(receiver_images[:,0])[1]&geometry(donor_images[:,0])[1]
angle_target=phase(donor)
example=np.array([[np.log(1.8)/.2,0,0,0,np.deg2rad(12)],
                  [np.log(1.8)/.2,0,0,0,np.deg2rad(73)]],dtype=np.float32)
example_images=render(example)
example_noise=np.repeat(np.random.default_rng(6530).standard_normal((1,5),dtype=np.float32),2,axis=0)

def angle_error(estimated,target):
    return np.rad2deg(np.abs((estimated-target+np.pi/2)%np.pi-np.pi/2))

def swap_codes(za,zb,cols):
    target=np.copy(za)
    target[:,cols]=zb[:,cols]
    return target

def decoded_metrics(prob):
    phase,good=geometry(prob)
    foreground=prob>=.5
    mass=foreground.sum(axis=(1,2))
    x=(X*foreground).sum(axis=(1,2))/np.maximum(mass,1)
    y=(Y*foreground).sum(axis=(1,2))/np.maximum(mass,1)
    return phase,good,mass,np.column_stack((x,y))

rows=[]
measurements={}
for beta,gamma in settings:
    name=f"a0-b{beta}-g{gamma}"
    case=root/name
    w=load_model(case,0,beta,gamma,0)
    fixture=render(factors(np.random.default_rng(2026),128)[:12])
    with np.load(case/"evaluation/visuals.npz") as saved:
        assert np.array_equal(fixture[:,0],saved["originals"])
        assert float(np.max(np.abs(batched_decode(encode(fixture,w)[0],w)-saved["reconstructions"])))<5e-5
    zfit=posterior_draw(fit_images,w,fit_noise)
    zeval=posterior_draw(eval_images,w,eval_noise)
    yfit=target(fit)
    best={}
    for width in range(1,6):
        choices=[]
        for cols in combinations(range(5),width):
            pred=fit_predict(zfit,zeval,yfit,list(cols),nonlinear=True)
            choices.append({"coords":list(cols),"validation_mae":angular_mae(pred[:len(select)],select),
                            "test_mae":angular_mae(pred[len(select):],test)})
        best[str(width)]=min(choices,key=lambda choice:choice["validation_mae"])
    pair=best["2"]["coords"]
    rest=[i for i in range(5) if i not in pair]
    rec=posterior_draw(receiver_images,w,pair_noise)
    don=posterior_draw(donor_images,w,pair_noise)
    codes={"receiver":rec,"pair_only":swap_codes(rec,don,pair),"complement_only":swap_codes(rec,don,rest),"donor":don}
    outputs={key:decoded_metrics(batched_decode(code,w)) for key,code in codes.items()}
    clear=eligible&np.logical_and.reduce([value[1] for value in outputs.values()])
    measurements[name]=(clear,outputs)
    example_codes=posterior_draw(example_images,w,example_noise)
    e_rec,e_don=example_codes[[0]],example_codes[[1]]
    example_arms=np.vstack([e_rec,swap_codes(e_rec,e_don,pair),swap_codes(e_rec,e_don,rest),e_don])
    example_frames=batched_decode(example_arms,w)
    row={"name":name,"beta":beta,"gamma":gamma,"subsets":best}
    rows.append(row)
    np.savez_compressed(output/f"{name}.npz",samples=zeval[len(select):],factors=test,example_inputs=example_images[:,0],
                        example_frames=example_frames,pair=pair)
    print(name,"sampled probe MAE by dimensionality",
          [(key,value["coords"],round(value["test_mae"],2)) for key,value in best.items()],flush=True)

matched=np.logical_and.reduce([item[0] for item in measurements.values()])
def describe(outputs,mask):
    result={}
    base=outputs["receiver"]
    for name,(phi,_,area,center) in outputs.items():
        result[name]={
            "angular_mae":float(np.mean(angle_error(phi[mask],angle_target[mask]))),
            "median_center_drift_px":float(np.median(np.linalg.norm(center[mask]-base[3][mask],axis=1))),
            "median_relative_area_change":float(np.median(np.abs(area[mask]-base[2][mask])/base[2][mask])),
        }
    return result

for row in rows:
    clear,outputs=measurements[row["name"]]
    row["clear_flip_directions"]=int(clear.sum())
    row["swaps_on_clear"]=describe(outputs,clear)
    row["swaps_on_common_clear"]=describe(outputs,matched)
    print(row["name"],"clear",row["clear_flip_directions"],"common",int(matched.sum()),
          row["swaps_on_common_clear"],flush=True)
report={"eligible_directions":int(eligible.sum()),"common_clear":int(matched.sum()),"rows":rows}
(output/"metrics.json").write_text(json.dumps(report,indent=2)+"\n")
