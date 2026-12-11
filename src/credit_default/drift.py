"""Step 8: label-free drift monitoring between train, validation and test.

Run:  uv run python -m credit_default.drift

The test target is dropped immediately after loading. This module reads test
features and model scores only; test outcomes are reserved for step 9.
"""

from __future__ import annotations

import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config as cfg
from . import data, metrics
from .calibrate import apply_calibrator
from .challenger import _categorical_columns

CATEGORICAL_DRIFT_FEATURES = {"purpose", "home_ownership", "grade"}


def _feature_psi(train_df, test_df, feature):
    if feature not in train_df or feature not in test_df:
        raise ValueError(f"Drift feature {feature!r} is missing from a split")
    if feature in CATEGORICAL_DRIFT_FEATURES:
        psi_value = metrics.psi_categorical(
            train_df[feature].to_numpy(dtype=object),
            test_df[feature].to_numpy(dtype=object),
        )
        feature_type = "categorical"
    else:
        train_values = train_df[feature].to_numpy(dtype=float, na_value=np.nan)
        test_values = test_df[feature].to_numpy(dtype=float, na_value=np.nan)
        psi_value = metrics.psi(train_values, test_values)
        feature_type = "numeric"

    train_missing = float(train_df[feature].isna().mean())
    test_missing = float(test_df[feature].isna().mean())
    return {
        "type": feature_type,
        "psi_train_test": psi_value,
        "train_missing_rate": train_missing,
        "test_missing_rate": test_missing,
        "missing_rate_change": test_missing - train_missing,
    }


def main() -> None:
    train_df = data.load_split("train")
    val_df = data.load_split("val")
    test_df = data.load_split("test").drop(columns=[cfg.TARGET])

    X_train, _ = data.split_xy(train_df)
    X_val, _ = data.split_xy(val_df)
    missing_features = set(X_train.columns) - set(test_df.columns)
    if missing_features:
        raise ValueError(
            f"Test split is missing challenger features: {sorted(missing_features)}"
        )
    X_test = test_df[X_train.columns]
    _categorical_columns(X_train, X_val)
    _categorical_columns(X_train, X_test)

    challenger = joblib.load(cfg.ROOT / "models" / "challenger.joblib")
    calibrator = joblib.load(cfg.ROOT / "models" / "challenger_calibrator.joblib")
    calibrated_scores = {
        "train": apply_calibrator(
            calibrator,
            challenger.predict_proba(X_train)[:, 1],
        ),
        "val": apply_calibrator(
            calibrator,
            challenger.predict_proba(X_val)[:, 1],
        ),
        "test": apply_calibrator(
            calibrator,
            challenger.predict_proba(X_test)[:, 1],
        ),
    }

    importance_path = cfg.ROOT / "reports" / "shap_importance.csv"
    importance = pd.read_csv(importance_path)
    required_importance_columns = {"feature", "mean_abs_shap"}
    if not required_importance_columns.issubset(importance.columns):
        raise ValueError(
            f"{importance_path} must contain columns "
            f"{sorted(required_importance_columns)}"
        )
    top_features = (
        importance.sort_values("mean_abs_shap", ascending=False)
        .head(15)["feature"]
        .tolist()
    )
    monitored_features = list(dict.fromkeys([*top_features, "grade"]))
    feature_drift = {
        feature: _feature_psi(train_df, test_df, feature)
        for feature in monitored_features
    }

    business_path = cfg.ROOT / "reports" / "business_val.json"
    business_results = json.loads(business_path.read_text())
    try:
        approval_threshold = float(
            business_results["challenger_50pct_validation_cutoff"]["pd_threshold"]
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(
            f"{business_path} has no valid 50% validation PD threshold"
        ) from error
    if not 0 <= approval_threshold <= 1:
        raise ValueError(f"Invalid calibrated PD threshold: {approval_threshold}")
    fixed_threshold_approval_rate = {
        split: float(np.mean(scores <= approval_threshold))
        for split, scores in calibrated_scores.items()
    }

    results = {
        "label_free": True,
        "test_target_used": False,
        "test_outcomes_loaded": False,
        "n_by_split": {
            "train": len(train_df),
            "val": len(val_df),
            "test": len(test_df),
        },
        "score_drift": {
            "mean_calibrated_pd": {
                split: float(np.mean(scores))
                for split, scores in calibrated_scores.items()
            },
            "psi_train_val": metrics.psi(
                calibrated_scores["train"],
                calibrated_scores["val"],
            ),
            "psi_train_test": metrics.psi(
                calibrated_scores["train"],
                calibrated_scores["test"],
            ),
        },
        "fixed_validation_threshold": {
            "source": "business_val.json:challenger_50pct_validation_cutoff",
            "pd_threshold": approval_threshold,
            "approval_rate_by_split": fixed_threshold_approval_rate,
        },
        "top_features_by_mean_abs_shap": top_features,
        "feature_drift_train_test": feature_drift,
    }

    for split, mean_pd in results["score_drift"]["mean_calibrated_pd"].items():
        print(
            f"{split}: mean calibrated PD={mean_pd:.4%}, "
            "fixed-threshold approval rate="
            f"{fixed_threshold_approval_rate[split]:.2%}"
        )
    print(
        "Score PSI train->val="
        f"{results['score_drift']['psi_train_val']:.4f}, "
        "train->test="
        f"{results['score_drift']['psi_train_test']:.4f}"
    )

    reports_dir = cfg.ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    ordered_features = sorted(
        feature_drift,
        key=lambda feature: feature_drift[feature]["psi_train_test"],
        reverse=True,
    )
    figure, axis = plt.subplots(figsize=(10, 7))
    axis.barh(
        ordered_features,
        [feature_drift[feature]["psi_train_test"] for feature in ordered_features],
    )
    axis.axvline(0.10, color="orange", linestyle="--", label="Watch: 0.10")
    axis.axvline(0.25, color="red", linestyle="--", label="Shifted: 0.25")
    axis.invert_yaxis()
    axis.set(
        title="Feature population stability (train to test)",
        xlabel="Population stability index",
        ylabel="Feature",
    )
    axis.legend()
    figure.tight_layout()
    figure.savefig(reports_dir / "drift.png", dpi=150)
    plt.close(figure)
    with (reports_dir / "drift.json").open("w") as file:
        json.dump(results, file, indent=2)


if __name__ == "__main__":
    main()
