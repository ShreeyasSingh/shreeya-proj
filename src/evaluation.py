"""Evaluation metrics for ASAG comparison."""

from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy.stats import pearsonr, spearmanr


def pearson_corr(human: Sequence[float], predicted: Sequence[float]) -> float:
    if len(human) < 2:
        return float("nan")
    r, _ = pearsonr(human, predicted)
    return float(r)


def spearman_corr(human: Sequence[float], predicted: Sequence[float]) -> float:
    if len(human) < 2:
        return float("nan")
    r, _ = spearmanr(human, predicted)
    return float(r)


def rmse(human: Sequence[float], predicted: Sequence[float]) -> float:
    h = np.asarray(human, dtype=float)
    p = np.asarray(predicted, dtype=float)
    return float(np.sqrt(np.mean((h - p) ** 2)))


def mae(human: Sequence[float], predicted: Sequence[float]) -> float:
    h = np.asarray(human, dtype=float)
    p = np.asarray(predicted, dtype=float)
    return float(np.mean(np.abs(h - p)))


def binary_accuracy(
    human: Sequence[float],
    predicted: Sequence[float],
    threshold: float = 2.5,
) -> float:
    """Fraction of answers where predicted and human agree on pass/fail."""
    h = np.asarray(human, dtype=float) >= threshold
    p = np.asarray(predicted, dtype=float) >= threshold
    return float(np.mean(h == p))


def quadratic_weighted_kappa(
    human: Sequence[float],
    predicted: Sequence[float],
    min_rating: int = 0,
    max_rating: int = 5,
) -> float:
    """Quadratic weighted kappa (ASAP / short-answer grading standard).

    Mohler human scores are two-annotator averages with 0.5 steps, so both
    human and predicted marks are rounded to integers in
    ``[min_rating, max_rating]`` before the confusion matrix is built.
    """
    h = np.clip(np.rint(np.asarray(human, dtype=float)), min_rating, max_rating).astype(int)
    p = np.clip(np.rint(np.asarray(predicted, dtype=float)), min_rating, max_rating).astype(int)
    if len(h) == 0:
        return float("nan")

    labels = np.arange(min_rating, max_rating + 1)
    n = len(labels)
    O = np.zeros((n, n), dtype=float)
    for a, b in zip(h, p):
        O[a - min_rating, b - min_rating] += 1.0

    hist_h = O.sum(axis=1)
    hist_p = O.sum(axis=0)
    E = np.outer(hist_h, hist_p) / O.sum()

    # Quadratic weights: w_ij = ((i-j)/(k-1))^2
    i_idx, j_idx = np.meshgrid(labels, labels, indexing="ij")
    W = ((i_idx - j_idx) / (max_rating - min_rating)) ** 2

    denom = np.sum(W * E)
    if denom == 0:
        return 1.0 if np.array_equal(h, p) else float("nan")
    return float(1.0 - np.sum(W * O) / denom)


def bootstrap_pearson_ci(
    human: Sequence[float],
    predicted: Sequence[float],
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Return ``(point_estimate, ci_low, ci_high)`` for Pearson r.

    Uses percentile bootstrap over paired (human, predicted) rows.
    """
    h = np.asarray(human, dtype=float)
    p = np.asarray(predicted, dtype=float)
    n = len(h)
    point = pearson_corr(h, p)
    if n < 3 or np.isnan(point):
        return point, float("nan"), float("nan")

    rng = np.random.default_rng(seed)
    samples = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        samples[i] = pearson_corr(h[idx], p[idx])

    samples = samples[~np.isnan(samples)]
    if len(samples) == 0:
        return point, float("nan"), float("nan")
    lo = float(np.quantile(samples, alpha / 2))
    hi = float(np.quantile(samples, 1 - alpha / 2))
    return float(point), lo, hi


def paired_bootstrap_pearson_diff(
    human: Sequence[float],
    pred_a: Sequence[float],
    pred_b: Sequence[float],
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict[str, float]:
    """Paired bootstrap on ``r(pred_b) - r(pred_a)``.

    Useful for asking whether model B's Pearson correlation with humans is
    meaningfully higher than model A's. Returns the observed difference and
    a percentile CI; if the CI excludes 0 the difference is significant at
    the chosen alpha.
    """
    h = np.asarray(human, dtype=float)
    a = np.asarray(pred_a, dtype=float)
    b = np.asarray(pred_b, dtype=float)
    n = len(h)
    r_a = pearson_corr(h, a)
    r_b = pearson_corr(h, b)
    observed = float(r_b - r_a)

    if n < 3 or np.isnan(r_a) or np.isnan(r_b):
        return {
            "diff": observed,
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "r_a": float(r_a),
            "r_b": float(r_b),
        }

    rng = np.random.default_rng(seed)
    samples = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        samples[i] = pearson_corr(h[idx], b[idx]) - pearson_corr(h[idx], a[idx])

    samples = samples[~np.isnan(samples)]
    if len(samples) == 0:
        return {
            "diff": observed,
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "r_a": float(r_a),
            "r_b": float(r_b),
        }

    return {
        "diff": observed,
        "ci_low": float(np.quantile(samples, alpha / 2)),
        "ci_high": float(np.quantile(samples, 1 - alpha / 2)),
        "r_a": float(r_a),
        "r_b": float(r_b),
    }


def all_metrics(
    human: Sequence[float],
    predicted: Sequence[float],
    binary_threshold: float = 2.5,
    n_boot: int = 1000,
    seed: int = 0,
) -> dict[str, float]:
    point, ci_lo, ci_hi = bootstrap_pearson_ci(
        human, predicted, n_boot=n_boot, seed=seed
    )
    return {
        "pearson": point,
        "pearson_ci_low": ci_lo,
        "pearson_ci_high": ci_hi,
        "spearman": spearman_corr(human, predicted),
        "rmse": rmse(human, predicted),
        "mae": mae(human, predicted),
        "binary_accuracy": binary_accuracy(human, predicted, binary_threshold),
        "quadratic_weighted_kappa": quadratic_weighted_kappa(human, predicted),
    }
