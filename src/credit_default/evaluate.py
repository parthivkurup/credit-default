"""Step 9: final evaluation on the 2015 test split. Run once.

Run:  uv run python -m credit_default.evaluate [--force]

The test labels and realized cash flows are opened only in this final step.
"""

from __future__ import annotations

import argparse
import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import calibration_curve

from . import config as cfg
from . import data, metrics
from .business_utils import (
    _bootstrap_profit_differences,
    _net_profit_from_outcomes,
    _policy_at_volume,
    _sub_grade_score,
    _summarize_selection,
)
from .calibrate import apply_calibrator
from .challenger import _categorical_columns


def _calibration_metrics(y_true, scores):
    result = metrics.evaluate(y_true, scores)
    result["ece"] = metrics.expected_calibration_error(y_true, scores)
    return result


def _ranking_metrics(y_true, scores):
    return {
        "auc": metrics.auc(y_true, scores),
        "gini": metrics.gini(y_true, scores),
        "ks": metrics.ks(y_true, scores),
    }


def _read_approval_threshold(path):
    business_results = json.loads(path.read_text())
    try:
        threshold = float(
            business_results["challenger_50pct_validation_cutoff"]["pd_threshold"]
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"{path} has no valid 50% validation PD threshold") from error
    if not 0 <= threshold <= 1:
        raise ValueError(f"Invalid calibrated PD threshold: {threshold}")
    return threshold


def _evaluate_business_policies(joined, scores, net_profit, funded_amount, threshold):
    target = joined[cfg.TARGET].to_numpy(dtype=int)
    challenger_scores = np.asarray(scores["challenger_calibrated"])
    fixed_threshold_selected = challenger_scores <= threshold
    fixed_threshold_result = _summarize_selection(
        fixed_threshold_selected,
        target,
        net_profit,
        funded_amount,
    )

    sub_grade_scores = _sub_grade_score(joined["sub_grade"])
    policy_orders = {
        "grade": np.argsort(sub_grade_scores, kind="stable"),
        "baseline": np.argsort(scores["baseline_calibrated"], kind="stable"),
        "challenger": np.argsort(challenger_scores, kind="stable"),
    }
    fixed_threshold_grade_result = _policy_at_volume(
        policy_orders["grade"],
        fixed_threshold_result["loans_approved"],
        target,
        net_profit,
        funded_amount,
    )

    grade_a_to_c = joined["grade"].isin(["A", "B", "C"]).to_numpy()
    grade_a_to_c_count = int(grade_a_to_c.sum())
    matched_volumes = {}
    for volume_name, approved_count in {
        "grade_a_c": grade_a_to_c_count,
        "half_volume": round(0.5 * len(target)),
    }.items():
        matched_volumes[volume_name] = {
            "loans_approved": approved_count,
            "approval_rate": float(approved_count / len(target)),
            "policies": {
                policy: _policy_at_volume(
                    order,
                    approved_count,
                    target,
                    net_profit,
                    funded_amount,
                )
                for policy, order in policy_orders.items()
            },
        }

    bootstrap = _bootstrap_profit_differences(
        policy_orders,
        net_profit,
        {
            "grade_a_c": float(grade_a_to_c_count / len(target)),
            "half_volume": 0.5,
        },
    )
    return {
        "fixed_validation_threshold": {
            "pd_threshold": threshold,
            "policy": "approve when challenger calibrated PD <= threshold",
            "approval_rate": fixed_threshold_result["approval_rate"],
            "results": fixed_threshold_result,
            "grade_matched_at_same_approval_rate": fixed_threshold_grade_result,
        },
        "matched_volumes": matched_volumes,
        "bootstrap_profit_differences": bootstrap,
    }


def _write_reliability_plot(path, target, calibrated_scores):
    figure, axis = plt.subplots(figsize=(7, 6))
    points = {}
    for model_name, scores in calibrated_scores.items():
        mean_predicted, fraction_positive = calibration_curve(
            target,
            scores,
            n_bins=10,
            strategy="quantile",
        )
        points[model_name] = (mean_predicted, fraction_positive)
    axis_limit = max(
        0.05,
        max(
            max(predicted.max(), observed.max())
            for predicted, observed in points.values()
        )
        * 1.1,
    )
    axis.plot(
        [0, axis_limit],
        [0, axis_limit],
        linestyle="--",
        color="gray",
        label="Perfect calibration",
    )
    for model_name, (mean_predicted, fraction_positive) in points.items():
        axis.plot(
            mean_predicted,
            fraction_positive,
            marker="o",
            label=model_name.title(),
        )
    axis.set(
        title="Test reliability curves",
        xlabel="Mean predicted PD",
        ylabel="Observed default rate",
        xlim=(0, axis_limit),
        ylim=(0, axis_limit),
    )
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Final test-split model evaluation")
    parser.add_argument(
        "--force",
        action="store_true",
        help="allow rerunning when reports/test_results.json already exists",
    )
    args = parser.parse_args(argv)

    reports_dir = cfg.ROOT / "reports"
    results_path = reports_dir / "test_results.json"
    if results_path.exists() and not args.force:
        raise SystemExit(
            f"{results_path} already exists; refusing to rerun. "
            "Pass --force only to correct a verified evaluation bug."
        )

    train_df = data.load_split("train")
    test_df = data.load_split("test")
    outcomes = data.load_outcomes("test")

    X_test_baseline, _ = data.split_xy(test_df, cfg.BASELINE_FEATURES)
    X_train_challenger, _ = data.split_xy(train_df)
    X_test_challenger, _ = data.split_xy(test_df)
    _categorical_columns(X_train_challenger, X_test_challenger)

    baseline = joblib.load(cfg.ROOT / "models" / "baseline.joblib")
    baseline_raw_scores = baseline.predict_proba(X_test_baseline)[:, 1]
    baseline_calibrator = joblib.load(
        cfg.ROOT / "models" / "baseline_calibrator.joblib"
    )
    baseline_calibrated_scores = apply_calibrator(
        baseline_calibrator,
        baseline_raw_scores,
    )

    challenger = joblib.load(cfg.ROOT / "models" / "challenger.joblib")
    challenger_raw_scores = challenger.predict_proba(X_test_challenger)[:, 1]
    challenger_calibrator = joblib.load(
        cfg.ROOT / "models" / "challenger_calibrator.joblib"
    )
    challenger_calibrated_scores = apply_calibrator(
        challenger_calibrator,
        challenger_raw_scores,
    )

    joined = test_df.merge(
        outcomes,
        on=cfg.ID_COL,
        how="left",
        validate="one_to_one",
        indicator=True,
    )
    if not joined["_merge"].eq("both").all():
        raise ValueError("Some test loans have no matching cash-flow outcomes")
    if not test_df[cfg.ID_COL].reset_index(drop=True).equals(
        joined[cfg.ID_COL].reset_index(drop=True)
    ):
        raise ValueError("Joining test outcomes changed loan order")
    joined = joined.drop(columns="_merge")
    target = joined[cfg.TARGET].to_numpy(dtype=int)

    profit_result = _net_profit_from_outcomes(joined)
    net_profit = profit_result["net_profit"].to_numpy(dtype=float)
    funded_amount = joined["funded_amnt"].to_numpy(dtype=float)
    score_sets = {
        "baseline_raw": baseline_raw_scores,
        "baseline_calibrated": baseline_calibrated_scores,
        "challenger_raw": challenger_raw_scores,
        "challenger_calibrated": challenger_calibrated_scores,
    }
    if any(len(scores) != len(target) for scores in score_sets.values()):
        raise ValueError("Model score count does not match test outcome count")

    sub_grade_scores = _sub_grade_score(joined["sub_grade"])
    benchmark_results = _ranking_metrics(target, sub_grade_scores)
    model_results = {}
    for model_name, raw_scores, calibrated_scores in (
        ("baseline", baseline_raw_scores, baseline_calibrated_scores),
        ("challenger", challenger_raw_scores, challenger_calibrated_scores),
    ):
        model_results[model_name] = {
            "raw": _calibration_metrics(target, raw_scores),
            "calibrated": _calibration_metrics(target, calibrated_scores),
        }

    threshold = _read_approval_threshold(reports_dir / "business_val.json")
    business_results = _evaluate_business_policies(
        joined,
        {
            "baseline_calibrated": baseline_calibrated_scores,
            "challenger_calibrated": challenger_calibrated_scores,
        },
        net_profit,
        funded_amount,
        threshold,
    )
    results = {
        "split": "test",
        "n": len(target),
        "actual_default_rate": float(target.mean()),
        "cash_flow_reconciliation": profit_result["cash_flow_reconciliation"],
        "profit_formula": profit_result["profit_formula"],
        "servicing_fee_rate": 0.01,
        "total_servicing_fee": float(profit_result["servicing_fee"].sum()),
        "benchmark_sub_grade": benchmark_results,
        "models": model_results,
        "calibration_summary": {
            "actual_default_rate": float(target.mean()),
            "mean_calibrated_pd": {
                "baseline": float(np.mean(baseline_calibrated_scores)),
                "challenger": float(np.mean(challenger_calibrated_scores)),
            },
            "mean_pd_underprediction": {
                "baseline": float(
                    target.mean() - np.mean(baseline_calibrated_scores)
                ),
                "challenger": float(
                    target.mean() - np.mean(challenger_calibrated_scores)
                ),
            },
        },
        "business": business_results,
    }

    reports_dir.mkdir(parents=True, exist_ok=True)
    _write_reliability_plot(
        reports_dir / "calibration_test.png",
        target,
        {
            "baseline": baseline_calibrated_scores,
            "challenger": challenger_calibrated_scores,
        },
    )
    with results_path.open("w") as file:
        json.dump(results, file, indent=2)

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
