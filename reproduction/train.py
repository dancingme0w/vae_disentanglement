"""Train the synthetic Gaussian CCVAE grids or reproduce a single condition."""

import argparse
from functools import partial
from itertools import product
import json
from pathlib import Path

from .paths import BUNDLE, axis_key, orientation_key

ALPHAS = (0, 10)
AXIS_BETAS = (1, 13.5, 26, 38.5, 51)
AXIS_GAMMAS = (0, 12.5, 25, 37.5, 50)
ANGLE_BETAS = (1, 11)
ANGLE_GAMMAS = (0, 10)
SEEDS = (0, 1, 2)
STEPS = 20_000


def train_one(suite, root, alpha, beta, gamma, seed, steps, device, resume, evaluate):
    from .training.engine import run
    from .training.experiment import (
        MANUSCRIPT_RENDERER,
        AxisAlignedEllipses,
        RotatedEllipses,
        manuscript_objective,
        rotation_objective,
    )
    import math

    rotated = suite == "orientation"
    key = orientation_key(alpha, beta, gamma) if rotated else axis_key(alpha, beta, gamma, seed)
    directory = root / key
    summary = directory / "summary.json"
    expected = {"ccvae_alpha": alpha, "ccvae_kl_weight": beta, "tc_weight": gamma, "seed": seed}
    if summary.is_file() and (directory / "latest.pt").is_file() and json.loads(summary.read_text())["steps"] == steps:
        saved = json.loads((directory / "config.json").read_text())
        if any(saved[field] != value for field, value in expected.items()):
            raise ValueError(f"Configuration mismatch in {directory}")
        if bool(saved.get("ccvae_fixed_x_scale")) != rotated:
            raise ValueError(f"Dataset mismatch in {directory}")
    else:
        args = argparse.Namespace(
            command="train", output=directory, device=device, steps=steps,
            resume=resume and (directory / "latest.pt").is_file(),
            ccvae_dataset="manuscript_rotated" if rotated else "manuscript",
            ccvae_renderer=MANUSCRIPT_RENDERER, ccvae_kl_estimator="single_posterior_draw",
            ccvae_label_sd=0.0, architecture="ccvae_manuscript",
            model="btcvae" if gamma else "vae", circle=[] if rotated else None,
            shape=None, multinoulli=None, latent_dim=5, data=None,
            batch_size=128, learning_rate=4e-4, threads=4, seed=seed,
            pilot=False, warmup=0 if rotated else 10, log_every=1_000, checkpoint_every=1_000,
            **{key: value for key, value in expected.items() if key != "seed"},
        )
        if rotated:
            args.ccvae_fixed_x_scale = True
            args.rotation_max_rad = math.pi / 2
            args.tc_reference_size = 128
            args.angle_max_deg, args.fix_x_scale, args.gaussian_only = 90, True, True
            renderer = RotatedEllipses(angle_limit=math.pi / 2, fixed_x_scale=True)
            objective = rotation_objective
        else:
            renderer = AxisAlignedEllipses(**MANUSCRIPT_RENDERER)
            objective = manuscript_objective
        run(args, training_data=renderer, batch_objective=partial(objective, alpha=alpha, beta=beta, gamma=gamma))
    if evaluate and not rotated:
        from .training.evaluate import evaluate_axis
        evaluate_axis(directory)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=("axis", "orientation"))
    parser.add_argument("--output", type=Path, help="Defaults to runs/<suite> in the bundle")
    parser.add_argument("--grid", action="store_true", help="Run all reported settings for this suite")
    parser.add_argument("--alpha", type=float, default=0)
    parser.add_argument("--beta", type=float, default=1)
    parser.add_argument("--gamma", type=float, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip-evaluation", action="store_true")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    if args.suite == "orientation" and args.seed != 0:
        parser.error("The orientation experiment uses seed 0")
    root = args.output or BUNDLE / "runs" / args.suite
    if args.grid:
        if args.suite == "axis":
            choices = product(ALPHAS, AXIS_BETAS, AXIS_GAMMAS, SEEDS)
        else:
            choices = product(ALPHAS, ANGLE_BETAS, ANGLE_GAMMAS, (0,))
    else:
        choices = [(args.alpha, args.beta, args.gamma, args.seed)]
    for alpha, beta, gamma, seed in choices:
        train_one(args.suite, root, alpha, beta, gamma, seed, args.steps, args.device,
                  args.resume, not args.skip_evaluation)


if __name__ == "__main__":
    main()
