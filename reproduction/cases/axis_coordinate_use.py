"""Prior replacement, factor readout, and near-prior coloring for axis-aligned cases."""

import json
from pathlib import Path
from shutil import copy2

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize

from ..grid import factor_targets
from ..numpy_model import decode, encode, load_model, render
from ..paths import BUILD, FIGURES, axis_run
from ..rbf import rb, r2


def linear_readout(fit, test, target, heldout):
    f = np.column_stack((np.ones(len(fit)), fit))
    t = np.column_stack((np.ones(len(test)), test))
    return r2(heldout, t @ np.linalg.lstsq(f, target, rcond=None)[0])


def nonlinear_readout(fit, test, target, heldout):
    center, scale = fit[:1536].mean(0), fit[:1536].std(0)
    return r2(heldout, rb((fit-center)/scale, (test-center)/scale, target))


def prior_ablation(weights, sample, images, rng):
    prior = rng.standard_normal(sample.shape, dtype=np.float32)

    def nll(z):
        costs = []
        for i in range(0, len(z), 32):
            batch = slice(i, i+32)
            logits = decode(z[batch], weights)
            costs.append((np.logaddexp(0, logits) - images[batch] * logits).sum(axis=(1, 2), dtype=np.float64))
        return np.concatenate(costs)

    baseline = nll(sample)
    changes = []
    for j in range(5):
        hybrid = sample.copy()
        hybrid[:, j] = prior[:, j]
        change = nll(hybrid) - baseline
        changes.append({"mean": float(change.mean()), "sem": float(change.std(ddof=1)/np.sqrt(len(change)))})
    return {"baseline": float(baseline.mean()), "changes": changes}


def coloring_panels(destination, panels, title):
    fig, axes = plt.subplots(1, len(panels), figsize=(4.1*len(panels), 4.3), layout="constrained", squeeze=False)
    fig.suptitle(title, fontsize=15, fontweight="bold")
    for ax, (z, pair, color, label, lim) in zip(axes[0], panels, strict=True):
        plot = ax.scatter(*z[:, pair].T, c=color, s=9, alpha=.65,
                          cmap="RdBu_r", norm=Normalize(-lim, lim), linewidths=0)
        ax.set_xlabel(f"$z_{pair[0]}$")
        ax.set_ylabel(f"$z_{pair[1]}$")
        ax.set_title(label, fontsize=10)
        ax.grid(alpha=.17)
        bar=fig.colorbar(plot, ax=ax, shrink=.78)
        bar.outline.set_visible(False)
    fig.savefig(destination, dpi=160, facecolor="white")
    plt.close(fig)


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    fit_x, fit_y = render(2027, 2048)
    test_x, test_y = render(2026, 2048)
    fit_gt, test_gt = factor_targets(fit_y), factor_targets(test_y)
    results = {}
    settings = [
        ((0, 1, 25, 0), "spare", "alpha0-linear-factor-walks.png"),
        ((0, 51, 0, 0), "aspect_ratio_loss", None),
        ((10, 1, 12.5, 0), "supervised_linear", "linear-factor-walks.png"),
        ((10, 51, 50, 1), "supervised_collapse", None),
    ]
    for config, name, figure in settings:
        path = axis_run(*config)
        weights = load_model(path, *config)
        fm, fv = encode(fit_x, weights)
        tm, tv = encode(test_x, weights)
        rng = np.random.default_rng(4122)
        f = fm + np.exp(.5*fv)*rng.standard_normal(fm.shape, dtype=np.float32)
        t = tm + np.exp(.5*tv)*rng.standard_normal(tm.shape, dtype=np.float32)
        sample_count = 1024 if name == "spare" else 128
        stats = {
            "per_coordinate_kl": np.mean(.5*(tm**2 + np.expm1(tv) - tv), axis=0).tolist(),
            "sample_linear_r2": linear_readout(f, t, fit_gt, test_gt).tolist(),
        }
        if name == "spare":
            stats["prior_replacement"] = prior_ablation(weights, t[:sample_count], test_x[:sample_count, 0], rng)
        if name in ("aspect_ratio_loss", "supervised_collapse"):
            stats["prior_replacement"] = prior_ablation(
                weights, tm[:sample_count], test_x[:sample_count, 0], np.random.default_rng(1462),
            )
        if name == "spare":
            stats["without_z0_linear_r2"] = linear_readout(f[:, 1:], t[:, 1:], fit_gt, test_gt).tolist()
        if name == "aspect_ratio_loss":
            fmu, tmu, flv, tlv = (value.astype(np.float64) for value in (fm, tm, fv, tv))
            stats["mean_aspect_ratio_rbf_r2"] = nonlinear_readout(fmu, tmu, fit_gt[:, [-1]], test_gt[:, [-1]]).tolist()
            repeats = []
            for seed in (283, 481):
                draws = np.random.default_rng(seed)
                fi = fmu+np.exp(.5*flv)*draws.standard_normal(fmu.shape)
                ti = tmu+np.exp(.5*tlv)*draws.standard_normal(tmu.shape)
                repeats.append(nonlinear_readout(fi, ti, fit_gt[:, [-1]], test_gt[:, [-1]]))
            stats["sample_aspect_ratio_rbf_r2"] = np.mean(repeats, axis=0).tolist()
            sl = slice(0, 1500)
            aspect = .2*test_gt[sl, -1]
            coloring_panels(FIGURES/"beta51-active-coloring.png",[
                (t[sl], [0,4], test_gt[sl, 3]*6.4, "X position (px)", 15),
                (t[sl], [0,4], test_gt[sl, 2]*6.4, "Y position (px)", 15),
                (t[sl], [2,4], .2*test_gt[sl, -2], "Log area", .65),
            ],"Position and area at β = 51, γ = 0")
            coloring_panels(FIGURES/"beta51-z1-z3-aspect-ratio.png",[
                (tm[sl], [1,3], aspect, "Posterior means", .65),
                (t[sl], [1,3], aspect, "Posterior draws", .65),
            ],"Aspect-ratio coloring in two near-prior coordinates")
        if figure:
            copy2(path / "evaluation" / "factor_walks.png", FIGURES / figure)
        results[name] = stats
        print(name, json.dumps(stats), flush=True)
    (BUILD/"axis_coordinate_use.json").write_text(json.dumps(results, indent=2)+"\n")


if __name__ == "__main__":
    main()
