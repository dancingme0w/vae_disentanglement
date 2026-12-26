"""Discrete MIG following the Locatello et al. benchmark."""

import numpy as np

MIG_POINTS = 10_000
MIG_BINS = 20
MIG_BATCH_SIZE = 16
FACTOR_SIZES = (3, 6, 40, 32, 32)


def mig_sample_indices(seed: int) -> np.ndarray:
    """Match the reference's factor draw order on the dSprites Cartesian grid."""
    random = np.random.RandomState(seed)
    indices = []
    for start in range(0, MIG_POINTS, MIG_BATCH_SIZE):
        count = min(MIG_POINTS - start, MIG_BATCH_SIZE)
        factors = tuple(random.randint(size, size=count) for size in FACTOR_SIZES)
        indices.append(np.ravel_multi_index(factors, FACTOR_SIZES))
    return np.concatenate(indices)


def normalized_mutual_information(means: np.ndarray, factors: np.ndarray) -> np.ndarray:
    """Return I(Z_i; F_j) / H(F_j), with one row per coordinate.

    Both arrays have one row per observation. Follow the bin edge
    convention in google-research/disentanglement_lib's histogram discretizer.
    """
    if (means.ndim != 2 or factors.ndim != 2 or means.shape[1] < 2
            or len(means) != len(factors) or not len(means)
            or not np.isfinite(means).all()):
        raise ValueError("MIG requires paired finite representations with at least two coordinates.")
    binned = [np.digitize(col, np.histogram(col, bins=MIG_BINS)[1][:-1]) for col in means.T]
    factor_scores = []
    for factor in factors.T:
        labels, factor_counts = np.unique(factor, return_counts=True)
        factor_ids = np.searchsorted(labels, factor)
        factor_probabilities = factor_counts / len(factor)
        entropy = -(factor_probabilities * np.log(factor_probabilities)).sum()
        if entropy <= 0:
            raise ValueError("MIG requires each supplied factor to vary.")
        mutual_information = []
        for encoded in binned:
            joint = np.bincount(
                encoded * len(labels) + factor_ids, minlength=(MIG_BINS + 1) * len(labels)
            ).reshape(MIG_BINS + 1, len(labels)) / len(factor)
            independence = joint.sum(axis=1, keepdims=True) * factor_probabilities
            nonzero = joint > 0
            mutual_information.append(
                (joint[nonzero] * np.log(joint[nonzero] / independence[nonzero])).sum()
            )
        factor_scores.append(np.asarray(mutual_information) / entropy)
    return np.asarray(factor_scores).T


def discrete_mig(means: np.ndarray, factors: np.ndarray) -> tuple[float, np.ndarray]:
    """Return the mean normalized MI gap and the gap for each factor."""
    ranked = np.sort(normalized_mutual_information(means, factors), axis=0)
    gaps = ranked[-1] - ranked[-2]
    return float(np.mean(gaps)), gaps
