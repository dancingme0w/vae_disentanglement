import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize
from matplotlib.patheffects import Stroke, Normal
from scipy.optimize import minimize
from scipy.special import expit

from ..numpy_model import decode, encode, load_model, render
from ..paths import BUILD, FIGURES, axis_run

BUILD.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)
result_dir = FIGURES
checkpoint = axis_run(0,1,25,1)

model = load_model(checkpoint, 0, 1, 25, 1)
fixture, _ = render(2026, 12)
with np.load(checkpoint / "evaluation/visuals.npz") as saved:
    assert np.array_equal(fixture[:, 0], saved["source"])
    reference_error = float(np.max(np.abs(expit(decode(encode(fixture, model)[0], model)) - saved["reconstruction"])))
    assert reference_error < 5e-5, reference_error

rng = np.random.default_rng(2604)
coordinates = [2, 3]

def data(seed):
    images, factors = render(seed, 4096)
    location, log_variance = encode(images, model)
    draws = location + np.exp(0.5 * log_variance) * rng.standard_normal(location.shape, dtype=np.float32)
    y_scale, x_scale, ypos, xpos = factors.T
    targets = np.column_stack([6.4 * xpos, 0.2 * (x_scale - y_scale), 6.4 * ypos, 0.2 * (x_scale + y_scale)])
    return draws, targets

fit, fit_targets = data(2027)
test, test_targets = data(2026)
center = fit.mean(axis=0)
scale = fit.std(axis=0)
fit, test = (fit - center) / scale, (test - center) / scale

def polar(z, origin):
    x, y = (z[..., coordinates] - origin).T
    return np.column_stack([np.arctan2(-x, -y), np.hypot(x, y)])

def origin_loss(origin):
    angle, radius = polar(fit, origin).T
    return -0.5 * (np.corrcoef(angle, fit_targets[:, 0])[0, 1] ** 2
                   + np.corrcoef(radius, fit_targets[:, 1])[0, 1] ** 2)

search = minimize(origin_loss, [0, 0.5], method="Powell", bounds=((-0.6, 0.7), (0.0, 1.2)))
assert search.success, search
origin = search.x
fit_polar, test_polar = polar(fit, origin), polar(test, origin)
fit_controls = np.column_stack([fit_polar, fit[:, 1], fit[:, 4]])
test_controls = np.column_stack([test_polar, test[:, 1], test[:, 4]])

def readout_scores(x_fit, x_test):
    a, b = np.polynomial.polynomial.polyvander(x_fit, 3), np.polynomial.polynomial.polyvander(x_test, 3)
    predicted = b @ np.linalg.lstsq(a, fit_targets, rcond=None)[0]
    return 1 - np.mean(np.square(predicted - test_targets), axis=0) / np.var(test_targets, axis=0)

scores = np.stack([readout_scores(a, b) for a, b in zip(fit_controls.T, test_controls.T, strict=True)])
targets = ["X position", "log aspect ratio", "Y position", "log area"]
controls = ["angle", "radius", "z1", "z4"]

# One observed posterior draw is used in all four displayed walks. Select the
# central anchors using their distance from fit-set medians in the four controls
# and the unused coordinate, before decoding any intervention.
reference = np.column_stack([fit_controls, fit[:, 0]])
candidates = np.column_stack([test_controls, test[:, 0]])
distance = ((candidates - np.median(reference, axis=0)) / reference.std(axis=0)) ** 2
anchors = np.argsort(distance.sum(axis=1))[:24]
extents = np.quantile(fit_controls, [0.10, 0.90], axis=0)
steps = np.linspace(extents[0], extents[1], 7).T
test_central = test[anchors]
base_polar = test_polar[anchors]

def from_polar(angle, radius):
    return origin + np.stack([-radius * np.sin(angle), -radius * np.cos(angle)], axis=-1)

walks = np.broadcast_to(test_central[None, :, None, :], (4, len(anchors), len(steps[0]), 5)).copy()
walks[0][..., coordinates] = from_polar(steps[0][None, :], base_polar[:, 1, None])
walks[1][..., coordinates] = from_polar(base_polar[:, 0, None], steps[1][None, :])
walks[2, :, :, 1] = steps[2]
walks[3, :, :, 4] = steps[3]
flat_walks = (walks.reshape(-1, 5) * scale + center).astype(np.float32)
decoded = np.concatenate([expit(decode(flat_walks[i:i+32], model)) for i in range(0, len(flat_walks), 32)])
decoded = decoded.reshape(*walks.shape[:-1], 64, 64)
assert np.isfinite(decoded).all()

def ellipse_measurements(probabilities):
    mask = probabilities >= 0.5
    y, x = np.indices((64, 64), dtype=np.float64)
    area = mask.sum(axis=(-2, -1))
    assert (area > 0).all()
    avg_x = (mask * x).sum(axis=(-2, -1)) / area
    avg_y = (mask * y).sum(axis=(-2, -1)) / area
    x_variance = (mask * (x - avg_x[..., None, None]) ** 2).sum(axis=(-2, -1)) / area
    y_variance = (mask * (y - avg_y[..., None, None]) ** 2).sum(axis=(-2, -1)) / area
    return np.stack([avg_x - 32, 0.5 * np.log(x_variance / y_variance), avg_y - 32, np.log(area / (np.pi * 100))], axis=-1)

measured = ellipse_measurements(decoded)
range_by_anchor = np.ptp(measured, axis=2)
median_range = np.median(range_by_anchor, axis=1)
median_endpoint_delta = np.median(measured[:, :, -1, :] - measured[:, :, 0, :], axis=1)
report = {
    "controls": controls, "targets": targets, "draws_per_split": len(test),
    "origin": origin.tolist(), "readout_r2": scores.tolist(),
    "step_extents": extents.T.tolist(),
    "representative_walk_measurements": np.round(measured[:, 0, :, :], 4).tolist(),
    "median_intervention_range": median_range.tolist(),
    "median_endpoint_delta": median_endpoint_delta.tolist(),
    "n_posterior_anchors": len(anchors),
    "reference_reconstruction_max_error": reference_error,
}
(BUILD / "horseshoe.json").write_text(json.dumps(report, indent=2) + "\n")
print("origin", origin, "minimum sample-level decoder check", reference_error, flush=True)
print("rows", controls, "columns", targets)
print("sampled readout R2\n", np.round(scores, 4))
print("median effect ranges over 24 central draws\n", np.round(median_range, 4))
print("median signed endpoint changes\n", np.round(median_endpoint_delta, 4))
print("displayed anchor endpoints and midpoint")
print(np.round(measured[:, 0, [0, 3, -1], :], 4), flush=True)

plt.rcParams.update({
    "font.size": 11, "font.family": "DejaVu Sans", "axes.labelcolor": "#26374a",
    "axes.edgecolor": "#738394", "xtick.color": "#26374a", "ytick.color": "#26374a",
    "text.color": "#172435", "mathtext.fontset": "dejavusans",
})
plot_rows = np.random.default_rng(111).choice(len(test), size=1700, replace=False)
fig, axes = plt.subplots(2, 2, figsize=(10.8, 8.2), layout="constrained")
fig.suptitle("Four factors in the sampled horseshoe code", fontsize=20, fontweight="bold")
fig.get_layout_engine().set(w_pad=0.10, h_pad=0.13, hspace=0.13, wspace=0.1)
axis_pairs = [(2, 3), (2, 3), (1, 4), (1, 4)]
titles = ["X position follows angle", "Aspect ratio follows radius", "Y position follows $z_1$", "Area follows $z_4$"]
bar_labels = ["X offset (px)", "Log width / height", "Y offset (px)", "Log area relative to baseline"]
limits = [15, 0.65, 15, 0.65]
path_points = [walks[0, 0, :, coordinates].T, walks[1, 0, :, coordinates].T]
for j, (ax, pair, title, label, vmax) in enumerate(zip(axes.flat, axis_pairs, titles, bar_labels, limits, strict=True)):
    x, y = test[:, pair].T
    cloud = ax.scatter(x[plot_rows], y[plot_rows], c=test_targets[plot_rows, j], s=15, alpha=.67,
                       linewidths=0, cmap="RdBu_r", norm=Normalize(-vmax, vmax))
    if j < 2:
        if j == 0:
            path = from_polar(np.linspace(*extents[:, 0], 90), base_polar[0, 1])
        else:
            path = path_points[j]
        ax.plot(*path.T, color="#142638", linewidth=1.8, zorder=3,
                path_effects=[Stroke(linewidth=3.8, foreground="white"), Normal()])
        ax.scatter(*path_points[j][[0, -1]].T, facecolor="white", edgecolor="#142638", s=33, zorder=4)
        ax.scatter(*origin, color="#142638", marker="+", linewidths=2, s=65, zorder=4)
    ax.set_title(title, loc="left", fontweight="bold", fontsize=13, pad=7)
    ax.set_xlabel(f"$z_{pair[0]}$ (standardized)")
    ax.set_ylabel(f"$z_{pair[1]}$ (standardized)")
    ax.set_xlim((-3.25, 3.25))
    ax.set_ylim((-3.25, 3.25) if j >= 2 else (-2.7, 3.8))
    ax.set_box_aspect(1)
    ax.set_axisbelow(True)
    ax.grid(color="#e6eaf0", linewidth=.7)
    ax.spines[["top", "right"]].set_visible(False)
    colorbar = fig.colorbar(cloud, ax=ax, shrink=.86, pad=.030, aspect=24, extend="both")
    colorbar.set_label(label)
    colorbar.outline.set_visible(False)
    colorbar.ax.tick_params(length=3)
fig.savefig(result_dir / "horseshoe-sampled-factors.png", dpi=172, facecolor="white")
plt.close(fig)

fig = plt.figure(figsize=(12.0, 7.2), facecolor="white")
fig.text(.035, .94, "Decoder walks through the horseshoe", fontsize=22, fontweight="bold")
fig.text(.035, .89, "Seed 1   ·   α = 0, β = 1, γ = 25   ·   One posterior draw, four interventions", fontsize=12, color="#40546b")
grid = fig.add_gridspec(4, 8, width_ratios=[1.55, *([1] * 7)],
                        left=.035, right=.975, bottom=.060, top=.83, wspace=.11, hspace=.20)
captions = [
    ("Angle", "Fixed radius"),
    ("Radius", "Fixed angle"),
    ("$z_1$", "Vertical position"),
    ("$z_4$", "Area"),
]
for row, (title, subtitle) in enumerate(captions):
    label_ax = fig.add_subplot(grid[row, 0])
    label_ax.text(0.0, .57, title, transform=label_ax.transAxes, fontsize=15, fontweight="bold")
    label_ax.text(0.0, .31, subtitle, transform=label_ax.transAxes, fontsize=11, color="#40546b")
    label_ax.axis("off")
    for col, artifact in enumerate(decoded[row, 0]):
        ax = fig.add_subplot(grid[row, col + 1])
        ax.imshow(artifact, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        if row == 0 and col in (0, 6):
            ax.set_title("Lower" if col == 0 else "Higher", pad=5, fontsize=11, loc="center", color="#40546b")
        ax.axis("off")
fig.savefig(result_dir / "horseshoe-polar-walks.png", dpi=173, facecolor="white")
plt.close(fig)
