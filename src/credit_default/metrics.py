"""Credit risk metrics. y_true is 1 for default, y_score is predicted PD."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import brier_score_loss, roc_auc_score, roc_curve


def auc(y_true, y_score) -> float:
    return float(roc_auc_score(y_true, y_score))


def gini(y_true, y_score) -> float:
    """Gini = 2 * AUC - 1. The number banks usually quote."""
    return 2.0 * auc(y_true, y_score) - 1.0


def ks(y_true, y_score) -> float:
    """Kolmogorov-Smirnov: max gap between the cumulative score distributions
    of defaulters and non-defaulters."""
    fpr, tpr, _ = roc_curve(y_true, y_score)
    return float(np.max(tpr - fpr))


def psi(expected, actual, bins: int = 10) -> float:
    """Population stability index of `actual` against `expected`.
    Bins are deciles of `expected`. Rule of thumb: under 0.10 stable,
    0.10 to 0.25 watch, over 0.25 shifted."""
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    expected = expected[~np.isnan(expected)]
    actual = actual[~np.isnan(actual)]
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, 1e-6, None), np.clip(a, 1e-6, None)
    return float(np.sum((a - e) * np.log(a / e)))


def expected_calibration_error(y_true, y_score, bins: int = 10) -> float:
    """Weighted absolute PD/default-rate gap across quantile bins."""
    y_true = np.asarray(y_true, dtype=float)
    y_score = np.asarray(y_score, dtype=float)
    if y_true.ndim != 1 or y_score.ndim != 1 or len(y_true) != len(y_score):
        raise ValueError("y_true and y_score must be one-dimensional arrays of equal length")
    if len(y_true) == 0:
        raise ValueError("y_true and y_score must not be empty")
    if bins < 1:
        raise ValueError("bins must be at least 1")
    if not np.isfinite(y_true).all() or not np.isfinite(y_score).all():
        raise ValueError("y_true and y_score must contain only finite values")
    if ((y_score < 0) | (y_score > 1)).any():
        raise ValueError("y_score values must be probabilities between 0 and 1")

    edges = np.quantile(y_score, np.linspace(0, 1, bins + 1))
    assignments = np.searchsorted(edges[1:-1], y_score, side="right")
    counts = np.bincount(assignments, minlength=bins)
    weighted_gap = 0.0
    for bin_index, count in enumerate(counts):
        if count:
            mask = assignments == bin_index
            weighted_gap += count / len(y_true) * abs(
                np.mean(y_score[mask]) - np.mean(y_true[mask])
            )
    return float(weighted_gap)


def evaluate(y_true, y_score) -> dict[str, float]:
    return {
        "n": int(len(y_true)),
        "default_rate": float(np.mean(y_true)),
        "mean_pd": float(np.mean(y_score)),
        "auc": auc(y_true, y_score),
        "gini": gini(y_true, y_score),
        "ks": ks(y_true, y_score),
        "brier": float(brier_score_loss(y_true, y_score)),
    }
