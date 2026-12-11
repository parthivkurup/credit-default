import numpy as np
import pytest

from credit_default import metrics


def test_perfect_and_random_scores():
    y = np.array([0] * 50 + [1] * 50)
    perfect = np.linspace(0, 1, 100)
    assert metrics.auc(y, perfect) == 1.0
    assert metrics.gini(y, perfect) == 1.0
    assert metrics.ks(y, perfect) == 1.0

    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 20000)
    noise = rng.random(20000)
    assert abs(metrics.gini(y, noise)) < 0.03
    assert metrics.ks(y, noise) < 0.03


def test_gini_is_2auc_minus_1():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, 1000)
    s = y * 0.3 + rng.random(1000)
    assert metrics.gini(y, s) == pytest.approx(2 * metrics.auc(y, s) - 1)


def test_psi():
    rng = np.random.default_rng(3)
    a = rng.normal(0, 1, 50000)
    assert metrics.psi(a, rng.normal(0, 1, 50000)) < 0.01
    assert metrics.psi(a, rng.normal(1, 1, 50000)) > 0.25
    assert metrics.psi(a, a) == pytest.approx(0, abs=1e-9)


def test_psi_categorical_includes_missing_and_unseen_categories():
    expected = ["A", "A", "B", None]
    same = ["A", "A", "B", np.nan]
    shifted = ["A", "B", "B", "C"]

    assert metrics.psi_categorical(expected, same) == pytest.approx(0)
    assert metrics.psi_categorical(expected, shifted) > 0.25


def test_psi_categorical_rejects_empty_inputs():
    with pytest.raises(ValueError, match="must not be empty"):
        metrics.psi_categorical([], ["A"])


def test_evaluate_keys():
    y = np.array([0, 0, 1, 1])
    out = metrics.evaluate(y, np.array([0.1, 0.2, 0.7, 0.9]))
    assert set(out) == {"n", "default_rate", "mean_pd", "auc", "gini", "ks", "brier"}
    assert out["default_rate"] == 0.5


def test_expected_calibration_error_weights_quantile_bins():
    y_true = np.array([0, 0, 1, 1])
    y_score = np.array([0.1, 0.2, 0.8, 0.9])

    assert metrics.expected_calibration_error(y_true, y_score, bins=2) == pytest.approx(0.15)


def test_expected_calibration_error_rejects_non_probability_scores():
    with pytest.raises(ValueError, match="probabilities"):
        metrics.expected_calibration_error([0, 1], [-0.1, 1.1])
