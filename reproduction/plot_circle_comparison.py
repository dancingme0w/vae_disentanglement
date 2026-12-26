"""Render paired checkpoint walks and quantify rotation versus shape changes."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import affine_transform, rotate

SHAPES = ("Square", "Ellipse", "Heart")


def run_frames(axes, images, titles):
    for axis, frame, title in zip(axes, images, titles, strict=True):
        axis.imshow(frame, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        axis.set_axis_off()
        axis.set_title(title, fontsize=8, pad=2)


def paired_grid(rows, path, title):
    columns = len(rows[0][1])
    fig, axes = plt.subplots(len(rows), columns, figsize=(1.08 * columns + 2.1, 1.1 * len(rows) + 0.9),
                             squeeze=False)
    fig.patch.set_facecolor("#FAFAF8")
    fig.subplots_adjust(left=0.16, right=0.985, bottom=0.04, top=0.85, wspace=0.1, hspace=0.32)
    fig.suptitle(title, x=0.025, ha="left", fontsize=17, fontweight="bold", color="#182434")
    for row_axes, (label, frames, titles) in zip(axes, rows, strict=True):
        run_frames(row_axes, frames, titles)
        box = row_axes[0].get_position()
        fig.text(0.025, (box.ymin + box.ymax) / 2, label, va="center", fontsize=9, color="#182434")
    fig.savefig(path, dpi=145)
    plt.close(fig)


def plot_checkpoint_outputs(first, last, output):
    checkpoints = (first, last)
    step_labels = ("75k", "300k")
    recons = [np.load(path / "reconstructions.npz")["images"][:, :, 0] for path in checkpoints]
    np.testing.assert_array_equal(recons[0][0], recons[1][0])
    blanks = [""] * len(recons[0][0])
    paired_grid([(label, images, blanks) for label, images in
                 zip(("Input", *step_labels), (recons[0][0], recons[0][1], recons[1][1]), strict=True)],
                output / "reconstructions.png", "Matched reconstructions · B=256, TC weight 1")

    with np.load(first / "interventions.npz") as before, np.load(last / "interventions.npz") as after:
        np.testing.assert_array_equal(before["originals"], after["originals"])
        meta = json.loads((first / "interventions.json").read_text())
        for block, output_name, title in ((0, "circle_walks.png", "S¹ walks · other blocks held fixed"),
                                          (1, "multinoulli_walks.png", "Multinoulli walks · other blocks held fixed")):
            rows = []
            angles = meta["rows"][block]["labels"]
            for anchor, shape in enumerate(SHAPES):
                titles = ["Input", "Base", *angles]
                for label, data in zip(step_labels, (before, after), strict=True):
                    frames = [data["originals"][anchor], data[f"base_{block}"][anchor],
                              *data[f"walk_{block}"][anchor]]
                    rows.append((f"{shape} · {label}", frames, titles if not rows else [""] * len(titles)))
            paired_grid(rows, output / output_name, title)

    with np.load(first / "walks.npz") as before, np.load(last / "walks.npz") as after:
        meta = [json.loads((path / "walks.json").read_text()) for path in checkpoints]
        np.testing.assert_array_equal(before["original"], after["original"])
        np.testing.assert_equal(meta[0]["quantiles"], meta[1]["quantiles"])
        chosen = (0, 2, 4, 6, 8)
        quantile_titles = ["Base", *[f"{meta[0]['quantiles'][i]:.0%}" for i in chosen]]
        for anchor, shape in enumerate(SHAPES):
            rows = []
            for factor_index, factor in enumerate(meta[0]["factor_names"]):
                frames = []
                coords = []
                for info, data in zip(meta, (before, after), strict=True):
                    coords.append(info["runs"][0]["factors"][factor]["coordinate"])
                    frames.extend([data["reconstructions"][0, anchor],
                                   *data["walks"][0, anchor, factor_index, list(chosen)]])
                rows.append((f"{factor}\n75k z{coords[0]} / 300k z{coords[1]}", frames,
                             [f"{stage} {q}" for stage in step_labels for q in quantile_titles] if not rows
                             else [""] * len(frames)))
            paired_grid(rows, output / f"gaussian_walks_{shape.lower()}.png", f"Gaussian walks · {shape} anchor")


def geometry(mask):
    coordinates = np.argwhere(mask)
    if len(coordinates) < 6:
        return None
    center = coordinates.mean(axis=0)
    centered = coordinates - center
    covariance = (centered.T @ centered) / len(coordinates)
    eigenvalues, axes = np.linalg.eigh(covariance)
    radius = np.sqrt(eigenvalues.sum())
    anisotropy = (eigenvalues[1] - eigenvalues[0]) / eigenvalues.sum()
    angle = np.rad2deg(np.arctan2(axes[0, 1], axes[1, 1])) % 180
    return center, radius, anisotropy, angle


def centered(frame, geom, *, resize):
    size = 40
    if geom is None:
        return np.zeros((size, size), dtype=bool)
    center, radius, _, _ = geom
    scale = radius / 6 if resize else 1
    return affine_transform(frame, np.eye(2) * scale, offset=center - 19.5 * scale,
                            output_shape=(size, size), order=1) >= 0.5


def mask_similarity(masks, references):
    left = masks.reshape(len(masks), -1).astype(np.float32)
    right = references.reshape(len(references), -1).astype(np.float32)
    overlap = left @ right.T
    union = left.sum(axis=1)[:, None] + right.sum(axis=1) - overlap
    return np.divide(overlap, union, out=np.zeros_like(overlap), where=union > 0)


def shape_metrics(info):
    frames = info["frames"]
    template_images = info["templates"]
    template_labels = info["template_shapes"]
    template_masks = np.asarray([centered(frame, geometry(frame >= .5), resize=True) for frame in template_images])
    inputs = np.asarray([centered(frame, geometry(frame >= .5), resize=True) for frame in info["inputs"]])
    input_guesses = template_labels[mask_similarity(inputs, template_masks).argmax(axis=1)]
    flat_frames = frames.reshape(-1, 64, 64)
    geometries = [geometry(frame >= .5) for frame in flat_frames]
    normed = [centered(frame, geom, resize=True) for frame, geom in zip(flat_frames, geometries, strict=True)]
    fit = mask_similarity(np.asarray(normed), template_masks)
    guessed = template_labels[fit.argmax(axis=1)].reshape(frames.shape[:2])
    valid = np.asarray([geom is not None for geom in geometries]).reshape(guessed.shape)
    template_match = (guessed == info["factors"][:, :1]) & valid

    rigid_iou = []
    angle, anisotropy = [], []
    for index, sequence in enumerate(frames):
        length = len(sequence)
        path_geometry = geometries[index * length:(index + 1) * length]
        aligned = np.asarray([centered(frame, geom, resize=False)
                              for frame, geom in zip(sequence, path_geometry, strict=True)])
        rotated = np.asarray([rotate(aligned[0].astype(np.float32), delta, reshape=False, order=1) >= .5
                              for delta in range(0, 360, 5)])
        rigid_iou.append(mask_similarity(aligned, rotated).max(axis=1))
        angle.append([geom[3] if geom is not None else 0.0 for geom in path_geometry])
        anisotropy.append([geom[2] if geom is not None else 0.0 for geom in path_geometry])
    angle, anisotropy, rigid_iou = map(np.asarray, (angle, anisotropy, rigid_iou))
    result = {}
    for shape_index, shape in enumerate(SHAPES):
        selection = info["factors"][:, 0] == shape_index
        selected_base = selection & template_match[:, 0]
        by_shape = {
            "base_shape_match": int(selected_base.sum()), "anchors": int(selection.sum()),
            "input_shape_match": int((selection & (input_guesses == shape_index)).sum()),
            "target_shape_fraction_given_matched_base": (float(template_match[selected_base, 1:].mean())
                                                           if selected_base.any() else None),
            "rigid_iou_median": float(np.median(rigid_iou[selection, 1:])),
            "rigid_iou_p10": float(np.quantile(rigid_iou[selection, 1:], 0.1)),
        }
        if shape == "Ellipse":
            good_axis = anisotropy >= 0.15
            qualified = selection & good_axis[:, 0] & (good_axis.sum(axis=1) >= 12)
            differences = np.abs((angle - angle[:, :1] + 90) % 180 - 90)
            max_turn = np.where(good_axis, differences, 0).max(axis=1)
            by_shape["angle_qualified_anchors"] = int(qualified.sum())
            by_shape["median_max_axis_turn_degrees"] = float(np.median(max_turn[qualified])) if qualified.any() else None
            full_axis = selection & good_axis.all(axis=1)
            adjacent_turns = (np.roll(angle, -1, axis=1) - angle + 90) % 180 - 90
            walks_with_winding = np.rint(adjacent_turns.sum(axis=1) / 180) != 0
            by_shape["axis_clear_full_walks"] = int(full_axis.sum())
            by_shape["nonzero_winding_walks"] = int((full_axis & walks_with_winding).sum())
        result[shape] = by_shape
    return result, template_match


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("last", type=Path)
    parser.add_argument("first_walk_data", type=Path)
    parser.add_argument("last_walk_data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plot_checkpoint_outputs(args.first, args.last, args.output)
    with np.load(args.first_walk_data) as first, np.load(args.last_walk_data) as last:
        np.testing.assert_array_equal(first["factors"], last["factors"])
        np.testing.assert_array_equal(first["angles"], last["angles"])
        first_metrics, first_match = shape_metrics(first)
        last_metrics, last_match = shape_metrics(last)
        common = first_match[:, 0] & last_match[:, 0]
        for index, shape in enumerate(SHAPES):
            matched = common & (first["factors"][:, 0] == index)
            for metrics, match in ((first_metrics, first_match), (last_metrics, last_match)):
                metrics[shape]["paired_base_match_anchors"] = int(matched.sum())
                metrics[shape]["target_shape_fraction_paired_base"] = (float(match[matched, 1:].mean())
                                                                      if matched.any() else None)
        data = {str(first["step"].item()): first_metrics, str(last["step"].item()): last_metrics}
    (args.output / "circle_metrics.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
