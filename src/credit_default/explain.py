"""Step 6: explain the LightGBM challenger with native TreeSHAP.

Run:  uv run python -m credit_default.explain

LightGBM's native ``booster_.predict(..., pred_contrib=True)`` returns one
log-odds SHAP value per feature plus a bias column. The SHAP package is used
only to plot those contributions, avoiding its categorical TreeExplainer path.

Correlated features split credit between them. ``tot_hi_cred_lim``,
``total_bc_limit`` and ``bc_open_to_buy`` are related, so do not over-read
their relative importance. Calibration does not change the model explanations:
Platt is a linear transform in log-odds, so it scales all SHAP values by the
same positive factor without changing signs or rankings. Missing bureau data
can itself look like a feature effect; inspect whether clusters of
contributions correspond to missing values. SHAP explains the model, not
causality.
"""

from __future__ import annotations

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from . import config as cfg
from . import data
from .challenger import _categorical_columns


def _plot_feature_data(X):
    values = np.empty(X.shape, dtype=float)
    display_values = np.empty(X.shape, dtype=object)
    for column_index, column in enumerate(X.columns):
        series = X[column]
        if isinstance(series.dtype, pd.CategoricalDtype):
            codes = series.cat.codes.to_numpy(dtype=float)
            codes[codes < 0] = np.nan
            values[:, column_index] = codes
            display_values[:, column_index] = (
                series.astype(object).fillna("Missing").to_numpy()
            )
        else:
            values[:, column_index] = series.to_numpy(dtype=float)
            display_values[:, column_index] = series.to_numpy(dtype=float)
    return values, display_values


def _save_plot(path):
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()


def main() -> None:
    train_df = data.load_split("train")
    val_df = data.load_split("val")
    val_sample = val_df.sample(n=min(20_000, len(val_df)), random_state=42).copy()
    y_sample = val_sample[cfg.TARGET].to_numpy()

    X_train, _ = data.split_xy(train_df)
    X_sample, _ = data.split_xy(val_sample)
    _categorical_columns(X_train, X_sample)

    model = joblib.load(cfg.ROOT / "models" / "challenger.joblib")
    feature_names = model.booster_.feature_name()
    if feature_names != X_sample.columns.tolist():
        raise ValueError("Challenger feature names do not match validation columns")

    contributions = model.booster_.predict(X_sample, pred_contrib=True)
    if contributions.shape != (len(X_sample), len(feature_names) + 1):
        raise ValueError(
            "Expected one contribution per feature plus a final bias column; "
            f"got shape {contributions.shape}"
        )
    shap_values = contributions[:, :-1]
    base_values = contributions[:, -1]
    raw_scores = model.booster_.predict(X_sample, raw_score=True)
    additivity_error = float(
        np.max(np.abs(shap_values.sum(axis=1) + base_values - raw_scores))
    )
    assert np.allclose(
        shap_values.sum(axis=1) + base_values,
        raw_scores,
        rtol=0,
        atol=1e-12,
    ), f"TreeSHAP additivity failed; max error={additivity_error}"
    print(f"Maximum TreeSHAP additivity error: {additivity_error:.3e}")

    plot_values, display_values = _plot_feature_data(X_sample)
    explanation = shap.Explanation(
        values=shap_values,
        base_values=base_values,
        data=plot_values,
        display_data=display_values,
        feature_names=feature_names,
    )

    reports_dir = cfg.ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    shap.plots.bar(explanation, max_display=15, show=False)
    _save_plot(reports_dir / "shap_bar.png")
    shap.plots.beeswarm(explanation, max_display=15, show=False)
    _save_plot(reports_dir / "shap_beeswarm.png")

    mean_abs_shap = np.mean(np.abs(shap_values), axis=0)
    gain = model.booster_.feature_importance(importance_type="gain")
    importance = pd.DataFrame(
        {
            "feature": feature_names,
            "mean_abs_shap": mean_abs_shap,
            "gain": gain,
        }
    )
    importance["shap_rank"] = importance["mean_abs_shap"].rank(
        ascending=False,
        method="min",
    ).astype(int)
    importance["gain_rank"] = importance["gain"].rank(
        ascending=False,
        method="min",
    ).astype(int)
    importance["rank_difference"] = importance["gain_rank"] - importance["shap_rank"]
    importance.sort_values("shap_rank").to_csv(
        reports_dir / "shap_importance.csv",
        index=False,
    )
    top_shap = set(importance.nsmallest(15, "shap_rank")["feature"])
    top_gain = set(importance.nsmallest(15, "gain_rank")["feature"])
    print("Top 15 mean |SHAP|:", importance.nsmallest(15, "shap_rank")["feature"].tolist())
    print("Top 15 gain:", importance.nsmallest(15, "gain_rank")["feature"].tolist())
    print("Top-15 overlap:", len(top_shap & top_gain), "features")

    for feature in (
        "fico",
        "dti",
        "annual_inc",
        "acc_open_past_24mths",
        "revol_util",
    ):
        axis = shap.plots.scatter(
            explanation[:, feature],
            color=explanation,
            show=False,
        )
        if feature == "annual_inc":
            incomes = X_sample[feature].to_numpy(dtype=float)
            positive_incomes = incomes[np.isfinite(incomes) & (incomes > 0)]
            if not len(positive_incomes):
                raise ValueError("annual_inc has no positive finite values for a log axis")
            axis.set_xscale("log")
            axis.set_xlim(
                left=float(positive_incomes.min() * 0.9),
                right=float(positive_incomes.max() * 1.05),
            )
        _save_plot(reports_dir / f"shap_dependence_{feature}.png")

    probabilities = model.predict_proba(X_sample)[:, 1]
    default_positions = np.flatnonzero(y_sample == 1)
    if len(default_positions) < 2:
        raise ValueError("Validation sample needs at least two defaults for local cases")
    median_probability = np.median(probabilities)
    cases = {
        "a": int(default_positions[np.argmax(probabilities[default_positions])]),
        "b": int(default_positions[np.argmin(probabilities[default_positions])]),
        "c": int(np.argmin(np.abs(probabilities - median_probability))),
    }
    for case_name, position in cases.items():
        local_explanation = shap.Explanation(
            values=shap_values[position],
            base_values=base_values[position],
            data=plot_values[position],
            display_data=display_values[position],
            feature_names=feature_names,
        )
        shap.plots.waterfall(local_explanation, max_display=15, show=False)
        row_id = val_sample.index[position]
        _save_plot(reports_dir / f"shap_loan_{row_id}.png")
        print(
            f"Case {case_name}: validation row {row_id}, "
            f"default={int(y_sample[position])}, "
            f"predicted PD={probabilities[position]:.4f}"
        )
        top_contributions = np.argsort(np.abs(shap_values[position]))[::-1][:5]
        for feature_index in top_contributions:
            value = display_values[position, feature_index]
            print(
                f"  {feature_names[feature_index]}={value}: "
                f"SHAP {shap_values[position, feature_index]:+.4f}"
            )


if __name__ == "__main__":
    main()
