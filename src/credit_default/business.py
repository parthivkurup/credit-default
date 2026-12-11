"""Step 7: evaluate approval policies using validation cash flows.

Run:  uv run python -m credit_default.business

These are retrospective comparisons among loans Lending Club already
approved. They cannot estimate outcomes for rejected applicants. The policies
select loans at fixed Lending Club prices and do not reprice them.
"""

from __future__ import annotations

import json

import joblib
import matplotlib.pyplot as plt
import numpy as np

from . import config as cfg
from . import data
from .business_utils import (
    _best_profit_cutoff,
    _bootstrap_profit_differences,
    _net_profit_from_outcomes,
    _policy_at_volume,
    _score_threshold_at_volume,
    _sub_grade_score,
)
from .calibrate import apply_calibrator
from .challenger import _categorical_columns


def main() -> None:
    val_df = data.load_split("val")
    outcomes = data.load_outcomes("val")
    X_val_baseline, _ = data.split_xy(val_df, cfg.BASELINE_FEATURES)
    baseline = joblib.load(cfg.ROOT / "models" / "baseline.joblib")
    baseline_raw_scores = baseline.predict_proba(X_val_baseline)[:, 1]
    baseline_calibrator = joblib.load(cfg.ROOT / "models" / "baseline_calibrator.joblib")
    baseline_scores = apply_calibrator(baseline_calibrator, baseline_raw_scores)

    train_df = data.load_split("train")
    X_train_challenger, _ = data.split_xy(train_df)
    X_val_challenger, _ = data.split_xy(val_df)
    _categorical_columns(X_train_challenger, X_val_challenger)
    challenger = joblib.load(cfg.ROOT / "models" / "challenger.joblib")
    challenger_raw_scores = challenger.predict_proba(X_val_challenger)[:, 1]
    challenger_calibrator = joblib.load(
        cfg.ROOT / "models" / "challenger_calibrator.joblib"
    )
    challenger_scores = apply_calibrator(challenger_calibrator, challenger_raw_scores)

    joined = val_df.merge(
        outcomes,
        on=cfg.ID_COL,
        how="left",
        validate="one_to_one",
        indicator=True,
    )
    if not joined["_merge"].eq("both").all():
        raise ValueError("Some validation loans have no matching cash-flow outcomes")
    joined = joined.drop(columns="_merge")

    profit = _net_profit_from_outcomes(joined)
    net_profit = profit["net_profit"].to_numpy(dtype=float)
    servicing_fee = profit["servicing_fee"]
    print(
        "Cash-flow reconciliation absolute gap: "
        f"max=${profit['cash_flow_reconciliation']['max_abs_gap']:.2f}, "
        f"median=${profit['cash_flow_reconciliation']['median_abs_gap']:.8f}"
    )

    target = joined[cfg.TARGET].to_numpy(dtype=int)
    funded_amount = joined["funded_amnt"].to_numpy(dtype=float)
    paid_mean_profit = float(net_profit[target == 0].mean())
    default_mean_profit = float(net_profit[target == 1].mean())
    print(
        f"Mean net profit per loan: Fully Paid=${paid_mean_profit:.2f}, "
        f"Charged Off=${default_mean_profit:.2f}"
    )
    if paid_mean_profit <= 0 or default_mean_profit >= 0:
        raise ValueError("Net profit signs are inconsistent with loan outcomes")

    sub_grade_scores = _sub_grade_score(joined["sub_grade"])
    policies = {
        "grade": np.argsort(sub_grade_scores, kind="stable"),
        "baseline": np.argsort(baseline_scores, kind="stable"),
        "challenger": np.argsort(challenger_scores, kind="stable"),
    }
    approval_rates = (np.arange(1, 11) / 10).tolist()
    policy_sweep = {}
    for policy_name, order in policies.items():
        policy_sweep[policy_name] = [
            {
                "target_approval_rate": rate,
                **_policy_at_volume(
                    order,
                    round(rate * len(target)),
                    target,
                    net_profit,
                    funded_amount,
                ),
            }
            for rate in approval_rates
        ]

    grade_a_to_c = joined["grade"].isin(["A", "B", "C"]).to_numpy()
    matched_count = int(grade_a_to_c.sum())
    matched_rate = float(matched_count / len(target))
    matched_volume = {
        "reference_policy": "approve grades A through C",
        "loans_approved": matched_count,
        "approval_rate": matched_rate,
        "policies": {},
    }
    for policy_name, order in policies.items():
        matched_volume["policies"][policy_name] = _policy_at_volume(
            order,
            matched_count,
            target,
            net_profit,
            funded_amount,
        )

    profit_per_dollar_peaks = {
        policy_name: max(rows, key=lambda row: row["profit_per_dollar_lent"])
        for policy_name, rows in policy_sweep.items()
    }
    bootstrap = _bootstrap_profit_differences(
        policies,
        net_profit,
        {
            "grade_a_c_matched": matched_rate,
            "half_volume": 0.5,
        },
    )
    challenger_cutoff = _best_profit_cutoff(
        np.asarray(challenger_scores),
        target,
        net_profit,
        funded_amount,
    )
    challenger_half_volume_cutoff = _score_threshold_at_volume(
        np.asarray(challenger_scores),
        0.5,
    )
    results = {
        "n": len(target),
        "actual_default_rate": float(target.mean()),
        "cash_flow_reconciliation": profit["cash_flow_reconciliation"],
        "profit_formula": profit["profit_formula"],
        "servicing_fee_rate": 0.01,
        "total_servicing_fee": float(servicing_fee.sum()),
        "mean_net_profit_per_loan": {
            "fully_paid": paid_mean_profit,
            "charged_off": default_mean_profit,
        },
        "policy_sweep": {
            "target_approval_rates": approval_rates,
            "policies": policy_sweep,
        },
        "matched_volume": matched_volume,
        "profit_per_dollar_lent_peaks": profit_per_dollar_peaks,
        "bootstrap_profit_differences": bootstrap,
        "challenger_profit_maximizing_cutoff": challenger_cutoff,
        "challenger_50pct_validation_cutoff": challenger_half_volume_cutoff,
        "limitations": [
            "All loans were approved by Lending Club; rejected-applicant outcomes are unavailable.",
            "Policies keep Lending Club interest rates fixed and do not reprice loans.",
            "Profit excludes time value of money and funding costs.",
            "Profit per dollar lent is a loan-life return, not an annualized return.",
            "The cutoff is optimized on 2014 validation data and may be too loose for 2015.",
        ],
    }

    print(
        f"Grade A-C matched-volume rate={matched_rate:.1%}, "
        f"loans={matched_count:,}"
    )
    for policy_name, summary in matched_volume["policies"].items():
        print(
            f"  {policy_name}: default_rate={summary['default_rate']:.3%}, "
            f"net_profit=${summary['total_net_profit']:,.0f}, "
            f"profit_per_dollar_lent={summary['profit_per_dollar_lent']:.3%}"
        )
    print("Profit-per-dollar peaks:")
    for policy_name, summary in profit_per_dollar_peaks.items():
        print(
            f"  {policy_name}: approval_rate={summary['approval_rate']:.1%}, "
            f"profit_per_dollar_lent={summary['profit_per_dollar_lent']:.3%}"
        )
    print("Bootstrap profit-difference intervals:")
    print(json.dumps(bootstrap["volumes"], indent=2))
    print(
        "Challenger profit-maximizing cutoff:",
        json.dumps(challenger_cutoff, indent=2),
    )
    print(
        "Challenger validation 50% approval PD threshold:",
        json.dumps(challenger_half_volume_cutoff, indent=2),
    )

    reports_dir = cfg.ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(1, 2, figsize=(13, 5))
    for policy_name, rows in policy_sweep.items():
        rates = [row["approval_rate"] for row in rows]
        axes[0].plot(
            rates,
            [row["total_net_profit"] for row in rows],
            marker="o",
            label=policy_name,
        )
        axes[1].plot(
            rates,
            [row["default_rate"] for row in rows],
            marker="o",
            label=policy_name,
        )
    axes[0].set(
        title="Total net profit",
        xlabel="Approval rate",
        ylabel="Net profit ($)",
    )
    axes[1].set(
        title="Default rate among approved loans",
        xlabel="Approval rate",
        ylabel="Default rate",
    )
    for axis in axes:
        axis.grid(alpha=0.25)
        axis.legend()
    figure.tight_layout()
    figure.savefig(reports_dir / "business_val.png", dpi=150)
    plt.close(figure)
    with (reports_dir / "business_val.json").open("w") as file:
        json.dump(results, file, indent=2)


if __name__ == "__main__":
    main()
