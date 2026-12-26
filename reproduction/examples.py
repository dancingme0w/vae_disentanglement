"""Reproduce the checkpoint-level analysis figures and diagnostic exports."""

import argparse
from pathlib import Path
from shutil import copy2
import subprocess
import sys

from .paths import BUILD
from .publish import orientation_table

AXIS = (
    "axis_walks", "axis_geometry", "axis_coloring", "axis_complement", "axis_fifth",
    "axis_horseshoe", "axis_ratio_sweep", "axis_coordinate_use", "axis_polar_comparison",
)
ORIENTATION = (
    "orientation_compare", "orientation_figures", "orientation_reconstruction", "orientation_branches",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=("axis", "orientation", "all"))
    args = parser.parse_args()
    if args.suite in ("axis", "all"):
        for case in AXIS:
            subprocess.run([sys.executable, "-B", "-m", f"reproduction.cases.{case}"], check=True)
    if args.suite in ("orientation", "all"):
        for case in ORIENTATION:
            subprocess.run([sys.executable, "-B", "-m", f"reproduction.cases.{case}"], check=True)
        analysis = BUILD / "data" / "analysis"
        analysis.mkdir(parents=True, exist_ok=True)
        for filename in ("orientation_probes.json", "orientation_reconstruction.json", "orientation_branches.json"):
            copy2(BUILD / filename, analysis / filename)
        copy2(BUILD / "orientation" / "metrics.json", analysis / "orientation_swaps.json")
        orientation_table(analysis, BUILD / "data" / "orientation.csv")


if __name__ == "__main__":
    main()
