"""Re-evaluate the angular X-position code in the two gamma-50 cases."""

import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize

from ..numpy_model import encode, load_model, render
from ..paths import BUILD, BUNDLE, FIGURES, axis_run
from ..rbf import r2, rb


def polar(values, parameters):
    x, y = (values-parameters[:2]).T
    angle = (np.arctan2(x,-y)+parameters[2]+np.pi)%(2*np.pi)-np.pi
    return angle, np.hypot(x,y)


def cubic_score(fit, test, train_factor, test_factor):
    f = np.polynomial.polynomial.polyvander(fit, 3)
    t = np.polynomial.polynomial.polyvander(test, 3)
    return float(r2(test_factor, t @ np.linalg.lstsq(f, train_factor, rcond=None)[0]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refit", action="store_true", help="Refit the published polar origins")
    args = parser.parse_args()
    FIGURES.mkdir(parents=True, exist_ok=True)
    archived = json.loads((BUNDLE/"data/analysis/axis_polar_fits.json").read_text())
    fx, fy = render(2027, 4096)
    tx, ty = render(2026, 8192)
    fig, axes = plt.subplots(2, 3, figsize=(11, 7), layout="constrained")
    fig.suptitle("Polar position and shape codes at γ = 50", fontsize=18, fontweight="bold")
    indices = np.random.default_rng(4212).choice(len(tx), 2100, replace=False)
    rows = []
    for i, (alpha, seed, pair) in enumerate(((0, 1, [0, 3]), (10, 2, [2, 3]))):
        w = load_model(axis_run(alpha, 1, 50, seed), alpha, 1, 50, seed)
        f, _ = encode(fx, w)
        t, _ = encode(tx, w)
        a = np.column_stack((np.ones(len(f)), f))
        b = np.column_stack((np.ones(len(t)), t))
        whole_linear = float(r2(ty[:,3], b @ np.linalg.lstsq(a, fy[:,3], rcond=None)[0]))
        center, std = f[:3072].mean(0), f[:3072].std(0)
        pair_rbf = rb(((f-center)/std)[:,pair], ((t-center)/std)[:,pair], fy[:,[3]], n_train=3072)
        pair_score = float(r2(ty[:,3],pair_rbf[:,0]))
        center, std = f.mean(0), f.std(0)
        fv, tv = ((f-center)/std)[:,pair], ((t-center)/std)[:,pair]
        fr, tr = fy[:,1]-fy[:,0], ty[:,1]-ty[:,0]

        def loss(parameters):
            angle, radius = polar(fv, parameters)
            return -.5*(np.corrcoef(angle,fy[:,3])[0,1]**2 + np.corrcoef(radius,fr)[0,1]**2)

        origin = np.array(archived[f"a{alpha}-g50-s{seed}"]["fits"]["aspect"]["origin_and_angle"])
        if args.refit:
            starts = [origin, *(np.array([x,y,off]) for x,y in ((0.,0.),(0.,.5),(-.6,0.)) for off in (-1.5,0.,1.5))]
            candidates = [
                minimize(loss, start, method="Powell", bounds=((-1.5,1.5),(-1.5,1.5),(-np.pi,np.pi))).x
                for start in starts
            ]
            origin = min([*starts,*candidates],key=loss)
        fit_angle, fit_radius = polar(fv, origin)
        angle, radius = polar(tv, origin)
        rows.append({
            "alpha":alpha,"seed":seed,"pair":pair,"origin_and_offset":origin.tolist(),
            "full_linear_x_r2":whole_linear,"pair_rbf_x_r2":pair_score,
            "x_from_angle_r2":cubic_score(fit_angle,angle,fy[:,3],ty[:,3]),
            "aspect_from_radius_r2":cubic_score(fit_radius,radius,fr,tr),
            "x_scale_from_radius_r2":cubic_score(fit_radius,radius,fy[:,1],ty[:,1]),
        })
        colors = (ty[:,3]*6.4, .2*tr, ty[:,1])
        for j, (ax, values, title, limit) in enumerate(zip(
            axes[i], colors, ("X offset", "Log aspect ratio", "X scale"), (15,.65,2.3), strict=True,
        )):
            cloud = ax.scatter(*tv[indices].T,c=values[indices],s=8,alpha=.67,
                               cmap="RdBu_r",vmin=-limit,vmax=limit,linewidths=0)
            ax.scatter(*origin[:2],marker="+",color="#172435",linewidths=2,s=64)
            ax.set_title(title,fontsize=11)
            ax.set_xlabel(f"$z_{pair[0]}$")
            ax.set_ylabel(f"α = {alpha}, seed {seed}" if j==0 else f"$z_{pair[1]}$")
            fig.colorbar(cloud,ax=ax,shrink=.76)
    fig.savefig(FIGURES/"latent-g50-polar-comparison.png",dpi=164,facecolor="white")
    plt.close(fig)
    (BUILD/"axis_polar_comparison.json").write_text(json.dumps(rows,indent=2)+"\n")
    print(json.dumps(rows, indent=2), flush=True)


if __name__ == "__main__":
    main()
