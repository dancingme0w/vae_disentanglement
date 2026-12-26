"""Render reconstructions and fitted factor walks for the Gaussian ellipse reference."""

from pathlib import Path
import sys

import numpy as np

from .plot_circle_comparison import paired_grid


def render(directory):
    with np.load(directory / "visuals.npz") as samples:
        source = samples["source"]
        blanks = [""] * len(source)
        paired_grid([("Input", source, blanks), ("Reconstruction", samples["reconstruction"], blanks)],
                    directory / "reconstructions.png", "Gaussian ellipse reconstructions")
        walks = samples["walks"]
        quantiles = [f"{q:.0%}" for q in np.linspace(.05, .95, walks.shape[1])]
        rows = [(name, frames, quantiles if i == 0 else [""] * len(quantiles))
                for i, (name, frames) in enumerate(zip(samples["factors"], walks, strict=True))]
        paired_grid(rows, directory / "factor_walks.png", "Walks along fitted orthogonal factor directions")


if __name__ == "__main__":
    render(Path(sys.argv[1]))
