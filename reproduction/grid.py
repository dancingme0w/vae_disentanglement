"""Export the axis-aligned sweep, its sampled probes, and the result heatmaps."""

import argparse
import csv
from collections import Counter
from datetime import datetime
from itertools import product
import json
from pathlib import Path
from statistics import mean

import numpy as np

from .numpy_model import encode, load_model, render
from .paths import AXIS_RUNS, BUILD, axis_key, axis_run
from .rbf import N_TRAIN, r2, rb
from .train import ALPHAS, AXIS_BETAS, AXIS_GAMMAS, SEEDS, STEPS

METRICS = ("reconstruction_nll", "tc", "mig", "mig_r")
FACTORS = ("y_scale", "x_scale", "y_position", "x_position", "log_area", "log_aspect_ratio")
KEYS = ("alpha", "beta", "gamma", "seed")


def load_probe_cache(path):
    if path is None:
        return {}
    with path.open(newline="") as file:
        return {
            tuple(float(row[key]) for key in KEYS): [float(row[key]) for key in FACTORS]
            for row in csv.DictReader(file) if all(row.get(factor) for factor in FACTORS)
        }


def factor_targets(factors):
    sy, sx, _, _ = factors.T
    return np.column_stack((factors, sy + sx, sx - sy)).astype(np.float64)


def sampled_probe(path, config, fit, test):
    weights = load_model(path, *config)
    fit_images, fit_labels = fit
    test_images, test_labels = test
    fit_location, fit_logvar = (value.astype(np.float64) for value in encode(fit_images, weights))
    test_location, test_logvar = (value.astype(np.float64) for value in encode(test_images, weights))
    scores = []
    for seed in (283, 481):
        rng = np.random.default_rng(seed)
        fit_codes = fit_location + rng.standard_normal(fit_location.shape) * np.exp(.5 * fit_logvar)
        test_codes = test_location + rng.standard_normal(test_location.shape) * np.exp(.5 * test_logvar)
        center = fit_codes[:N_TRAIN].mean(0)
        scale = np.maximum(fit_codes[:N_TRAIN].std(0), 1e-8)
        prediction = rb((fit_codes - center) / scale, (test_codes - center) / scale, factor_targets(fit_labels))
        scores.append(r2(factor_targets(test_labels), prediction))
    return np.mean(scores, axis=0).tolist()


def gather(root, cache):
    fit = render(2027, 2048)
    test = render(2026, 2048)
    rows = []
    for config in product(ALPHAS, AXIS_BETAS, AXIS_GAMMAS, SEEDS):
        row = dict(zip(KEYS, config, strict=True), run=axis_key(*config), status="pending")
        path = axis_run(*config, root=root)
        evaluation = path / "evaluation" / "metrics.json"
        training = path / "summary.json"
        if (evaluation.is_file() and (path / "latest.pt").is_file() and training.is_file()
                and json.loads(training.read_text())["steps"] == STEPS):
            metrics = json.loads(evaluation.read_text())
            scores = cache.get(config)
            if scores is None:
                scores = sampled_probe(path, config, fit, test)
                print(f"Scored {row['run']}", flush=True)
            row.update({key: metrics[key] for key in METRICS})
            row.update(zip(FACTORS, scores, strict=True))
            row["status"] = "evaluated"
        rows.append(row)
    return rows


def summarize(rows, date):
    ready = [row for row in rows if row["status"] == "evaluated"]
    coverage = Counter((row["alpha"], row["seed"]) for row in ready)
    order = ("mig", "mig_r", "y_scale", "log_aspect_ratio", "reconstruction_nll")
    return {
        "timestamp": date.isoformat(timespec="seconds"),
        "completed": len(ready),
        "total": len(rows),
        "groups": [
            {
                "alpha": alpha,
                "coverage": [coverage[alpha, seed] for seed in SEEDS],
                "means": {
                    key: mean(values) if (values := [row[key] for row in ready if row["alpha"] == alpha]) else None
                    for key in order
                },
            }
            for alpha in ALPHAS
        ],
    }


def render_heatmaps(rows, folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm, Normalize

    folder.mkdir(parents=True, exist_ok=True)
    lookup = {tuple(row[key] for key in KEYS): row for row in rows}
    plots = [
        ("mig", "MIG", "cividis", Normalize(0, .7), ".2f"),
        ("mig_r", "MIG-R", "cividis", Normalize(0, .7), ".2f"),
        ("reconstruction_nll", "Reconstruction NLL (nats / image)", "magma", Normalize(0, 260), ".0f"),
        ("tc", "Total correlation (nats)", "viridis", LogNorm(.1, 16), ".2f"),
        ("log_aspect_ratio", "Log aspect ratio on posterior samples", "viridis", Normalize(0, 1), ".2f"),
    ]
    for metric, title, palette, norm, precision in plots:
        cmap = plt.get_cmap(palette).with_extremes(bad="#e9edf2")
        fig, axes = plt.subplots(2, 3, figsize=(10.4, 6.2), sharex=True, sharey=True)
        fig.subplots_adjust(left=.125, right=.902, bottom=.115, top=.83, wspace=.17, hspace=.15)
        fig.suptitle(title, fontsize=18, fontweight="bold", y=.97)
        fig.supxlabel("γ · extra TC weight", fontsize=11, y=.025)
        fig.supylabel("β · full KL weight", fontsize=11, x=.017)
        for i, alpha in enumerate(ALPHAS):
            for j, seed in enumerate(SEEDS):
                ax = axes[i, j]
                grid = np.array([
                    [lookup[alpha, beta, gamma, seed].get(metric, np.nan) for gamma in AXIS_GAMMAS]
                    for beta in AXIS_BETAS
                ])
                heat = ax.imshow(grid, cmap=cmap, norm=norm, aspect="auto", interpolation="nearest")
                ax.set_xticks(range(5), [f"{gamma:g}" for gamma in AXIS_GAMMAS])
                ax.set_yticks(range(5), [f"{beta:g}" for beta in AXIS_BETAS])
                ax.set_xticks(np.arange(6)-.5, minor=True)
                ax.set_yticks(np.arange(6)-.5, minor=True)
                ax.tick_params(which="both", length=0)
                ax.grid(which="minor", color="white", linewidth=1)
                ax.spines[:].set_visible(False)
                if i == 0:
                    ax.set_title(f"Seed {seed}", fontsize=13, pad=8)
                if j == 0:
                    ax.text(-.30, .5, f"α = {alpha}", transform=ax.transAxes,
                            rotation=90, va="center", ha="center")
                for (y, x), value in np.ndenumerate(grid):
                    if np.isfinite(value):
                        lightness = np.dot(cmap(norm(value))[:3], [.2126, .7152, .0722])
                        label, color = format(value, precision), "#142333" if lightness > .56 else "white"
                    else:
                        label, color = "–", "#6c7a8a"
                    ax.text(x, y, label, va="center", ha="center", color=color, fontsize=9)
        bar = fig.colorbar(heat, cax=fig.add_axes((.928, .115, .018, .715)))
        if metric == "log_aspect_ratio":
            bar.set_label("RBF R²", fontsize=9)
        bar.outline.set_visible(False)
        fig.savefig(folder / f"{metric}.png", dpi=172, facecolor="white")
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=AXIS_RUNS)
    parser.add_argument("--reuse-rbf", type=Path, help="Carry forward measured probes for existing sweep cells")
    parser.add_argument("--output", type=Path, default=BUILD / "data")
    parser.add_argument("--figures", type=Path, default=BUILD / "figures")
    parser.add_argument("--stamp", type=datetime.fromisoformat)
    args = parser.parse_args()
    rows = gather(args.runs, load_probe_cache(args.reuse_rbf))
    summary = summarize(rows, args.stamp or datetime.now().astimezone())
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "axis-grid.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=(*KEYS, "run", "status", *METRICS, *FACTORS))
        writer.writeheader()
        writer.writerows(rows)
    (args.output / "axis-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    render_heatmaps(rows, args.figures)
    print(f"{summary['completed']}/{summary['total']} evaluated axis-aligned checkpoints.")


if __name__ == "__main__":
    main()
