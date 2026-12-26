"""Synchronize the website and the axis-aligned synopsis with exported scores."""

import argparse
import csv
import json
from pathlib import Path
import re

from .paths import BUNDLE, BUILD
from .train import AXIS_BETAS, AXIS_GAMMAS


def website_data(data: Path, target: Path):
    summary = json.loads((data / "axis-summary.json").read_text())
    with (data / "axis-grid.csv").open(newline="") as file:
        rows = [
            {key: (value if key in ("run", "status") else float(value) if value else None)
             for key, value in row.items()}
            for row in csv.DictReader(file)
        ]
    payload = {"rows": rows, "betas": AXIS_BETAS, "gammas": AXIS_GAMMAS}
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("window.ccvaeSweep = " + json.dumps(payload, separators=(",", ":"), allow_nan=False) + ";\n")
    return summary


def update_results(summary, results):
    text = results.read_text()
    means = []
    for group in summary["groups"]:
        m = group["means"]
        means.append(
            f"| {group['alpha']} | {sum(group['coverage'])} | "
            f"{m['mig']:.3f} | {m['mig_r']:.3f} | {m['y_scale']:.3f} | "
            f"{m['log_aspect_ratio']:.3f} | {m['reconstruction_nll']:.2f} |"
        )
    text, changed = re.subn(
        r"(?m)^\| 0 \| \d+ \| [^\n]+\n\| 10 \| \d+ \| [^\n]+$",
        lambda _: "\n".join(means),
        text,
    )
    if changed != 1:
        raise ValueError("Expected one axis-aligned supervision summary in RESULTS.md")
    results.write_text(text)


def orientation_table(analysis: Path, target: Path):
    probes = json.loads((analysis / "orientation_probes.json").read_text())
    recons = json.loads((analysis / "orientation_reconstruction.json").read_text())
    swap = json.loads((analysis / "orientation_swaps.json").read_text())
    branches = json.loads((analysis / "orientation_branches.json").read_text())
    swaps = {row["name"]: row for row in swap["rows"]}
    branch = {row["name"]: row for row in branches}
    rows = []
    for probe in probes["rows"]:
        name = probe["name"]
        match = swaps.get(name)
        reconstruction = recons[name]
        transfer = match["swaps_on_common_clear"] if match else {}
        theta = branch.get(name, {}).get("renderer_angle", {})
        rows.append({
            **{key: probe[key] for key in ("alpha", "beta", "gamma")},
            "seed": 0,
            "linear_mae_deg": probe["linear"],
            "rbf_mae_deg": probe["rbf"],
            "reconstruction_mae_deg": reconstruction["mae"],
            "clear_reconstructions": reconstruction["clear"],
            "reconstruction_count": reconstruction["total"],
            "best_native_pair": " ".join(f"z{k}" for k in match["subsets"]["2"]["coords"]) if match else None,
            "pair_probe_mae_deg": match["subsets"]["2"]["test_mae"] if match else None,
            "pair_swap_mae_deg": transfer.get("pair_only", {}).get("angular_mae"),
            "pair_center_drift_px": transfer.get("pair_only", {}).get("median_center_drift_px"),
            "full_donor_mae_deg": transfer.get("donor", {}).get("angular_mae"),
            "common_swap_directions": swap["common_clear"] if match else None,
            "within_branch_mae_deg": theta.get("mae"),
        })
    with target.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=BUNDLE / "data")
    parser.add_argument("--output", type=Path, default=BUILD / "site-data.js")
    parser.add_argument("--update-results", type=Path)
    parser.add_argument("--orientation", action="store_true", help="Also regenerate orientation.csv from data/analysis")
    args = parser.parse_args()
    summary = website_data(args.data, args.output)
    if args.orientation:
        orientation_table(args.data / "analysis", args.data / "orientation.csv")
    if args.update_results:
        update_results(summary, args.update_results)
    print(f"Published data for {summary['completed']}/{summary['total']} checkpoints.")


if __name__ == "__main__":
    main()
