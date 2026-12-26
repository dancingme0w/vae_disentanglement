"""Held-out Gaussian radial-feature probes used throughout the study."""

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist

N_TRAIN = 1536
WIDTHS = (.35, .7, 1.4)
PENALTIES = (1e-7, 1e-5, 1e-3)


def r2(target, predicted):
    return 1 - np.mean((target - predicted) ** 2, axis=0) / target.var(axis=0)


def rb(fit, test, target, *, n_train=N_TRAIN):
    """Choose bandwidth and ridge per target on the fit set's validation split."""
    centers = fit[np.random.default_rng(5826).choice(n_train, 384, replace=False)]
    fit_distances = cdist(fit, centers, "sqeuclidean") / fit.shape[1]
    test_distances = cdist(test, centers, "sqeuclidean") / fit.shape[1]
    best = np.full(target.shape[1], -np.inf)
    settings = {}

    for width in WIDTHS:
        features = np.exp(-fit_distances / (2 * width**2))
        train, validation = features[:n_train], features[n_train:]
        center = train.mean(0)
        offset = target[:n_train].mean(0)
        train, validation = train - center, validation - center
        gram = train.T @ train / len(train)
        rhs = train.T @ (target[:n_train] - offset) / len(train)
        for penalty in PENALTIES:
            matrix = gram.copy()
            matrix.flat[::len(matrix) + 1] += penalty
            coefficients = cho_solve(cho_factor(matrix, check_finite=False), rhs, check_finite=False)
            scores = r2(target[n_train:], validation @ coefficients + offset)
            for index in np.flatnonzero(scores > best):
                best[index] = scores[index]
                settings[index] = (width, penalty, features)

    outputs = []
    for index in range(target.shape[1]):
        width, penalty, features = settings[index]
        center = features.mean(0)
        offset = target[:, index].mean()
        design = features - center
        gram = design.T @ design / len(design)
        rhs = design.T @ (target[:, index] - offset) / len(design)
        gram.flat[::len(gram) + 1] += penalty
        coefficients = cho_solve(cho_factor(gram, check_finite=False), rhs, check_finite=False)
        outputs.append((np.exp(-test_distances / (2 * width**2)) - center) @ coefficients + offset)
    return np.column_stack(outputs)
