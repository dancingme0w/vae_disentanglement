"""Generate all eight elongated-ellipse reconstruction and orientation probes."""

from itertools import product
import json

import numpy as np

from ..angles import (
    angular_mae, batched_decode, draw_clear, fit_predict, geometry, phase,
    posterior_draw, render, target,
)
from ..numpy_model import load_model
from ..paths import BUILD, ORIENTATION_RUNS, orientation_key


def main():
    fit = draw_clear(6300, 2048)
    validation = draw_clear(6301, 512)
    test = draw_clear(6302, 2048)
    fit_images, test_images = render(fit), render(test)
    probe_truth = target(fit)
    rng = np.random.default_rng(6305)
    fit_noise = rng.standard_normal((len(fit), 5), dtype=np.float32)
    test_noise = rng.standard_normal((len(validation) + len(test), 5), dtype=np.float32)[len(validation):]
    reconstruction = draw_clear(6315, 1024)
    images = render(reconstruction)
    noise = np.random.default_rng(6316).standard_normal((len(reconstruction), 5), dtype=np.float32)
    truth = phase(reconstruction)

    results = {}
    probes = []
    for alpha, beta, gamma in product((0, 10), (1, 11), (0, 10)):
        name = orientation_key(alpha, beta, gamma)
        weights = load_model(ORIENTATION_RUNS / name, alpha, beta, gamma, 0)
        sampled = posterior_draw(images, weights, noise)
        estimated, clear = geometry(batched_decode(sampled, weights))
        errors = np.rad2deg(np.abs((estimated - truth + np.pi / 2) % np.pi - np.pi / 2))
        results[name] = {"mae": float(errors[clear].mean()), "clear": int(clear.sum()), "total": len(images)}
        fit_draw = posterior_draw(fit_images, weights, fit_noise)
        test_draw = posterior_draw(test_images, weights, test_noise)
        scores = {}
        for label, nonlinear in (("linear", False), ("rbf", True)):
            prediction = fit_predict(fit_draw, test_draw, probe_truth, np.arange(5), nonlinear=nonlinear)
            scores[label] = angular_mae(prediction, test)
        probes.append({"name": name, "alpha": alpha, "beta": beta, "gamma": gamma, **scores})
        print(name, results[name], scores, flush=True)

    BUILD.mkdir(parents=True, exist_ok=True)
    (BUILD / "orientation_reconstruction.json").write_text(json.dumps(results, indent=2) + "\n")
    (BUILD / "orientation_probes.json").write_text(json.dumps({"rows": probes}, indent=2) + "\n")


if __name__ == "__main__":
    main()
