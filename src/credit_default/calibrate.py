"""Step 5: validation-based PD calibration.

Run:  uv run python -m credit_default.calibrate

Calibration is fit and assessed on validation data here, so the resulting
calibration metrics are exploratory. Use the untouched test split for an
honest post-calibration assessment in step 9.
"""

from __future__ import annotations

import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import StratifiedKFold

from . import config as cfg
from . import data, metrics
from .challenger import _categorical_columns

BRIER_TIE_TOLERANCE = 1e-4


def _logit_transform(scores):
    scores = np.asarray(scores, dtype=float)
    clipped = np.clip(scores, 1e-6, 1 - 1e-6)
    return np.log(clipped / (1 - clipped))


def _new_calibrator(method):
    if method == "platt":
        return LogisticRegression(max_iter=1000)
    if method == "isotonic":
        return IsotonicRegression(out_of_bounds="clip")
    raise ValueError(f"Unknown calibration method: {method}")


def _fit_calibrator(method, y_true, scores):
    estimator = _new_calibrator(method)
    if method == "platt":
        estimator.fit(_logit_transform(scores).reshape(-1, 1), y_true)
    else:
        estimator.fit(scores, y_true)
    return estimator


def _apply_calibrator(method, estimator, scores):
    if method == "platt":
        logit_scores = _logit_transform(scores).reshape(-1, 1)
        return estimator.predict_proba(logit_scores)[:, 1]
    return estimator.predict(scores)


def apply_calibrator(artifact, scores):
    """Apply a saved calibration artifact to predicted default probabilities."""
    return _apply_calibrator(artifact["method"], artifact["estimator"], scores)


def _fit_calibrators(y_true, scores):
    result = {}
    for method in ("platt", "isotonic"):
        estimator = _fit_calibrator(method, y_true, scores)
        result[method] = (estimator, _apply_calibrator(method, estimator, scores))
    return result


def _cross_validated_brier(y_true, scores):
    y_true = np.asarray(y_true)
    scores = np.asarray(scores)
    predictions = {
        method: np.empty(len(y_true), dtype=float)
        for method in ("platt", "isotonic")
    }
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for train_indices, held_out_indices in splitter.split(scores, y_true):
        for method, oof_predictions in predictions.items():
            estimator = _fit_calibrator(
                method,
                y_true[train_indices],
                scores[train_indices],
            )
            oof_predictions[held_out_indices] = _apply_calibrator(
                method,
                estimator,
                scores[held_out_indices],
            )
    return {
        method: float(brier_score_loss(y_true, calibrated_scores))
        for method, calibrated_scores in predictions.items()
    }


def _calibration_metrics(y_true, scores):
    result = metrics.evaluate(y_true, scores)
    result["ece"] = metrics.expected_calibration_error(y_true, scores)
    return result


def _reliability_points(y_true, scores):
    return calibration_curve(
        y_true,
        scores,
        n_bins=10,
        strategy="quantile",
    )


def main() -> None:
    train_df = data.load_split("train")
    val_df = data.load_split("val")
    y_val = val_df[cfg.TARGET]

    X_val_baseline, _ = data.split_xy(val_df, cfg.BASELINE_FEATURES)
    baseline = joblib.load(cfg.ROOT / "models" / "baseline.joblib")
    baseline_scores = baseline.predict_proba(X_val_baseline)[:, 1]

    X_train_challenger, _ = data.split_xy(train_df)
    X_val_challenger, _ = data.split_xy(val_df)
    _categorical_columns(X_train_challenger, X_val_challenger)
    challenger = joblib.load(cfg.ROOT / "models" / "challenger.joblib")
    challenger_scores = challenger.predict_proba(X_val_challenger)[:, 1]

    model_scores = {
        "baseline": baseline_scores,
        "challenger": challenger_scores,
    }
    results = {
        "n": len(y_val),
        "default_rate": float(y_val.mean()),
        "calibration_metrics_are_in_sample": True,
        "models": {},
    }
    plot, axes = plt.subplots(1, 2, figsize=(13, 6))
    for axis, (model_name, scores) in zip(axes, model_scores.items()):
        oof_brier = _cross_validated_brier(y_val, scores)
        selected_name = "platt"
        if oof_brier["isotonic"] + BRIER_TIE_TOLERANCE < oof_brier["platt"]:
            selected_name = "isotonic"

        candidates = _fit_calibrators(y_val, scores)
        candidate_metrics = {
            name: _calibration_metrics(y_val, calibrated_scores)
            for name, (_, calibrated_scores) in candidates.items()
        }
        selected_model, _ = candidates[selected_name]

        model_results = {
            "uncalibrated": _calibration_metrics(y_val, scores),
            "calibrators": candidate_metrics,
            "out_of_fold_brier": oof_brier,
            "selected_calibrator": selected_name,
            "selection_metric": "5-fold stratified out-of-fold Brier",
            "platt_tie_tolerance": BRIER_TIE_TOLERANCE,
        }
        results["models"][model_name] = model_results

        curves = [
            ("Uncalibrated", scores),
            ("Platt", candidates["platt"][1]),
            ("Isotonic", candidates["isotonic"][1]),
        ]
        points = [
            _reliability_points(y_val, curve_scores)
            for _, curve_scores in curves
        ]
        axis_limit = max(
            0.05,
            max(max(predicted.max(), observed.max()) for predicted, observed in points)
            * 1.1,
        )
        axis.plot(
            [0, axis_limit],
            [0, axis_limit],
            linestyle="--",
            color="gray",
            label="Perfect",
        )
        for (label, _), (mean_predicted, fraction_positive) in zip(curves, points):
            axis.plot(
                mean_predicted,
                fraction_positive,
                marker="o",
                label=label,
            )
        axis.set(
            title=f"{model_name.title()} calibration",
            xlabel="Mean predicted PD",
            ylabel="Observed default rate",
            xlim=(0, axis_limit),
            ylim=(0, axis_limit),
        )
        axis.legend()

        joblib.dump(
            {"method": selected_name, "estimator": selected_model},
            cfg.ROOT / "models" / f"{model_name}_calibrator.joblib",
        )
        print(
            model_name,
            json.dumps(model_results, indent=2),
        )

    plot.suptitle("Validation reliability curves (calibration fit on validation)")
    plot.tight_layout()
    reports_dir = cfg.ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    plot.savefig(reports_dir / "calibration_val.png", dpi=150)
    plt.close(plot)
    with (reports_dir / "calibration_val.json").open("w") as file:
        json.dump(results, file, indent=2)


if __name__ == "__main__":
    main()
