"""Paths for the standalone training, analysis, and publishing workflows."""

import json
import os
from pathlib import Path

BUNDLE = Path(__file__).resolve().parent.parent
AXIS_RUNS = Path(os.environ.get("VAE_AXIS_RUNS", BUNDLE / "runs" / "axis"))
ORIENTATION_RUNS = Path(os.environ.get("VAE_ORIENTATION_RUNS", BUNDLE / "runs" / "orientation"))
BUILD = Path(os.environ.get("VAE_BUILD", BUNDLE / "build"))
FIGURES = BUILD / "figures"


def axis_key(alpha, beta, gamma, seed):
    return f"a{alpha:g}-b{beta:g}-g{gamma:g}-seed{seed}"


def orientation_key(alpha, beta, gamma):
    return f"a{alpha:g}-b{beta:g}-g{gamma:g}"


def axis_run(alpha, beta, gamma, seed, root=AXIS_RUNS):
    key = axis_key(alpha, beta, gamma, seed)
    path = root / key
    if (path / "latest.pt").is_file():
        return path
    manifest = root / "status.json"
    if manifest.exists():
        run = json.loads(manifest.read_text())["runs"].get(key)
        if run and run.get("directory"):
            return root.resolve().parent.parent / run["directory"]
    return path
