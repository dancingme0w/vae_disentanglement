"""Axis-aligned metrics using the training code's held-out evaluation protocol."""

import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch

from ..mig import discrete_mig
from .experiment import AxisAlignedEllipses, LATENT_UNITS, manuscript_objective, orthogonal_fit
from .model import build_vae_from_config

FACTORS = ("Y-scale", "X-scale", "Y-position", "X-position")
EVAL_SEED = 2026


def reference_renderer(config):
    return AxisAlignedEllipses(**config["ccvae_renderer"])


@torch.inference_mode()
def evaluate_reference(directory, model, config, step):
    path = directory / "evaluation"
    archived = None
    if (path / "metrics.json").is_file():
        cached = json.loads((path / "metrics.json").read_text())
        previous = cached.get("step", 20_000)
        if previous == step:
            return cached
        archived = directory / f"evaluation-step-{previous}"
        if archived.exists():
            raise FileExistsError(archived)
    sampler = reference_renderer(config)
    manuscript = config.get("architecture") == "ccvae_manuscript"
    criterion = manuscript_objective
    fit_images, fit_factors = sampler.draw(np.random.default_rng(EVAL_SEED + 1), 4096)
    eval_images, eval_factors = sampler.draw(np.random.default_rng(EVAL_SEED), 8192)
    fit_codes, eval_codes = [torch.cat([model.representation(images) for images in split.split(128)]).numpy()
                            for split in (fit_images, eval_images)]
    fit_targets, targets = fit_factors.numpy(), eval_factors.numpy()
    center, rotation = orthogonal_fit(fit_codes, fit_targets)
    rotated = (eval_codes - center) @ rotation
    quantiles = np.quantile(fit_targets, np.arange(1, 20) / 20, axis=0)
    discrete = np.column_stack([np.searchsorted(edges, values) for edges, values in zip(quantiles.T, targets.T, strict=True)])
    mig, gaps = discrete_mig(eval_codes, discrete)
    migr, rotated_gaps = discrete_mig(rotated, discrete)
    torch.manual_seed(EVAL_SEED)
    measurements = []
    for images, factors in zip(eval_images[:4096].split(128), eval_factors[:4096].split(128), strict=True):
        measurements.append(criterion(images, model(images), factors[:, 0], config["ccvae_alpha"],
                                      config["ccvae_kl_weight"], config["tc_weight"], measure_tc=True))
    scores = {key: float(torch.stack([row[key] for row in measurements]).mean()) for key in measurements[0]}
    scores["step"] = step
    scores.update(mig=mig, mig_r=migr, mig_per_factor=dict(zip(FACTORS, gaps.tolist(), strict=True)),
                  mig_r_per_factor=dict(zip(FACTORS, rotated_gaps.tolist(), strict=True)),
                  supervised_axis_rmse=float(np.sqrt(np.mean((eval_codes[:, 0] - targets[:, 0])**2))))
    if manuscript:
        position_center, position_rotation = orthogonal_fit(fit_codes, fit_targets[:, 2:])
        pos_mig, pos_gaps = discrete_mig((eval_codes - position_center) @ position_rotation, discrete)
        scores.update(mig_r_position_fit=pos_mig,
                      mig_r_position_fit_per_factor=dict(zip(FACTORS, pos_gaps.tolist(), strict=True)))
    rendered = model.decoder(torch.from_numpy(eval_codes[:12])).sigmoid().numpy()[:, 0]
    anchor = np.tile(rotated[0], (4, 9, 1))
    fit_rotated = (fit_codes - center) @ rotation
    for axis, values in enumerate(np.quantile(fit_rotated[:, :4], np.linspace(.05, .95, 9), axis=0).T):
        anchor[axis, :, axis] = values
    walk_codes = (anchor.reshape(-1, LATENT_UNITS) @ rotation.T + center).astype(np.float32)
    walks = model.decoder(torch.from_numpy(walk_codes)).sigmoid().numpy().reshape(4, 9, 64, 64)
    with TemporaryDirectory(dir=directory, prefix=".ccvae-eval-") as temporary:
        staging = Path(temporary) / "evaluation"
        staging.mkdir()
        np.savez_compressed(staging / "visuals.npz", source=eval_images[:12, 0].numpy(), reconstruction=rendered,
                            walks=walks, factors=FACTORS)
        subprocess.run([sys.executable, "-B", "-m", "reproduction.plot_ccvae_reproduction", str(staging)],
                       check=True, env={**os.environ, "MPLBACKEND": "Agg"})
        (staging / "metrics.json").write_text(json.dumps(scores, indent=2, allow_nan=False) + "\n")
        if archived:
            path.rename(archived)
        try:
            staging.rename(path)
        except OSError:
            if archived:
                archived.rename(path)
            raise
    return scores


def evaluate_axis(directory: Path):
    torch.set_num_threads(2)
    saved = torch.load(directory / "latest.pt", map_location="cpu", weights_only=True)
    config = saved["config"]
    if config.get("ccvae_dataset") != "manuscript":
        raise ValueError(f"Expected an axis-aligned checkpoint at {directory}.")
    model = build_vae_from_config(config).eval()
    model.load_state_dict(saved["model"])
    return evaluate_reference(directory, model, config, saved["step"])
