"""Publish a complete axis-aligned sweep to the documents and static site."""

import argparse
import json
from pathlib import Path
from shutil import copy2
import subprocess
import sys
from tempfile import TemporaryDirectory

from .paths import AXIS_RUNS, BUNDLE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=AXIS_RUNS)
    parser.add_argument("--bundle", type=Path, default=BUNDLE)
    args = parser.parse_args()
    bundle = args.bundle.resolve()
    with TemporaryDirectory(prefix=".finalize-", dir=bundle) as workspace:
        stage = Path(workspace)
        command = [
            sys.executable, "-B", "-m", "reproduction.grid", "--runs", str(args.runs),
            "--output", str(stage/"data"), "--figures", str(stage/"figures"),
        ]
        previous = bundle/"data/axis-grid.csv"
        if previous.is_file():
            command.extend(("--reuse-rbf", str(previous)))
        subprocess.run(command, check=True)
        summary = json.loads((stage/"data/axis-summary.json").read_text())
        if summary["completed"] != summary["total"]:
            raise SystemExit(f"Sweep pending at {summary['completed']}/{summary['total']}.")
        for filename in ("RESULTS.md", "FORMULATION.md"):
            copy2(bundle/filename, stage/filename)
        fresh_figures = list((stage/"figures").glob("*.png"))
        for figure in (bundle/"figures").glob("*.png"):
            staged = stage/"figures"/figure.name
            if not staged.exists():
                copy2(figure, staged)
        subprocess.run([
            sys.executable, "-B", "-m", "reproduction.publish", "--data", str(stage/"data"),
            "--output", str(stage/"site-data.js"), "--update-results", str(stage/"RESULTS.md"),
        ], check=True)
        subprocess.run([sys.executable, "-B", "-m", "reproduction.site", "--bundle", str(stage)], check=True)
        for relative in ("data/axis-grid.csv", "data/axis-summary.json", "RESULTS.md", "index.html",
                         "formulation.html", "site-data.js"):
            (stage/relative).replace(bundle/relative)
        for figure in fresh_figures:
            figure.replace(bundle/"figures"/figure.name)
    print(f"Published the complete {summary['total']}-checkpoint axis-aligned sweep.")


if __name__ == "__main__":
    main()
