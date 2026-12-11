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
import pandas as pd

from . import config as cfg
from . import data
from .calibrate import apply_calibrator
from .challenger import _categorical_columns


def _sub_grade_score(sub_grade):
    letters = {letter: index for index, letter in enumerate("ABCDEFG")}
    parsed = sub_grade.astype("string").str.extract(r"^([A-G])([1-5])$", expand=True)
    letter_score = parsed[0].map(letters)
    number_score = pd.to_numeric(parsed[1], errors="coerce")
    score = letter_score * 5 + number_score - 1
    if score.isna().any():
        raise ValueError("Validation sub_grade contains missing or invalid values")
    return score.to_numpy(dtype=float)


def _summarize_selection(selected, target, net_profit, funded_amount):
    count = int(selected.sum())
    lent = float(funded_amount[selected].sum())
    profit = float(net_profit[selected].sum())
    return {
        "loans_approved": count,
        "approval_rate": float(count / len(target)),
        "default_rate": float(target[selected].mean()) if count else None,
        "total_net_profit": profit,
        "profit_per_dollar_lent": float(profit / lent) if lent else None,
        "total_funded_amount": lent,
    }


def _policy_at_volume(order, n_approved, target, net_profit, funded_amount):
    selected = np.zeros(len(target), dtype=bool)
    selected[order[:n_approved]] = True
    return _summarize_selection(selected, target, net_profit, funded_amount)


def _best_profit_cutoff(scores, target, net_profit, funded_amount):
    order = np.argsort(scores, kind="stable")
    sorted_scores = scores[order]
    sorted_profit = net_profit[order]
    group_ends = np.r_[np.flatnonzero(np.diff(sorted_scores)) + 1, len(scores)]
    cumulative_profit = np.cumsum(sorted_profit)[group_ends - 1]
    best_candidate = int(np.argmax(np.r_[0.0, cumulative_profit]))

    if best_candidate == 0:
        selected = np.zeros(len(scores), dtype=bool)
        threshold = None
    else:
        threshold = float(sorted_scores[group_ends[best_candidate - 1] - 1])
        selected = scores <= threshold
    return {
        "pd_threshold": threshold,
        **_summarize_selection(selected, target, net_profit, funded_amount),
    }


def _score_threshold_at_volume(scores, approval_rate):
    if not 0 < approval_rate <= 1:
        raise ValueError("approval_rate must be greater than 0 and at most 1")
    if len(scores) == 0:
        raise ValueError("Cannot select a score threshold from an empty array")
    n_approved = round(approval_rate * len(scores))
    if n_approved == 0:
        raise ValueError("approval_rate selects no loans at this sample size")
    threshold = float(np.partition(scores, n_approved - 1)[n_approved - 1])
    selected_count = int(np.count_nonzero(scores <= threshold))
    return {
        "target_approval_rate": float(approval_rate),
        "pd_threshold": threshold,
        "loans_approved": selected_count,
        "validation_approval_rate": float(selected_count / len(scores)),
    }


def _bootstrap_profit_differences(
    policy_orders,
    net_profit,
    approval_rates,
    n_bootstrap=1000,
    random_state=42,
):
    n = len(net_profit)
    ranks = {}
    for policy, order in policy_orders.items():
        rank = np.empty(n, dtype=int)
        rank[order] = np.arange(n)
        ranks[policy] = rank

    volume_counts = {
        volume: round(rate * n) for volume, rate in approval_rates.items()
    }
    bootstrap_differences = {
        volume: {
            "baseline_minus_grade": np.empty(n_bootstrap),
            "challenger_minus_baseline": np.empty(n_bootstrap),
        }
        for volume in volume_counts
    }
    observed_differences = {}
    for volume, count in volume_counts.items():
        observed_totals = {
            policy: float(net_profit[order[:count]].sum())
            for policy, order in policy_orders.items()
        }
        observed_differences[volume] = {
            "baseline_minus_grade": (
                observed_totals["baseline"] - observed_totals["grade"]
            ),
            "challenger_minus_baseline": (
                observed_totals["challenger"] - observed_totals["baseline"]
            ),
        }

    rng = np.random.default_rng(random_state)
    for iteration in range(n_bootstrap):
        sample = rng.integers(0, n, size=n)
        for volume, count in volume_counts.items():
            totals = {}
            for policy, rank in ranks.items():
                selected_positions = np.argpartition(rank[sample], count - 1)[:count]
                totals[policy] = float(net_profit[sample[selected_positions]].sum())
            bootstrap_differences[volume]["baseline_minus_grade"][iteration] = (
                totals["baseline"] - totals["grade"]
            )
            bootstrap_differences[volume]["challenger_minus_baseline"][iteration] = (
                totals["challenger"] - totals["baseline"]
            )

    results = {}
    for volume, count in volume_counts.items():
        results[volume] = {
            "approval_rate": float(count / n),
            "loans_approved_per_replicate": count,
            "comparisons": {},
        }
        for comparison, samples in bootstrap_differences[volume].items():
            results[volume]["comparisons"][comparison] = {
                "observed_difference": observed_differences[volume][comparison],
                "ci_95": [
                    float(np.percentile(samples, 2.5)),
                    float(np.percentile(samples, 97.5)),
                ],
            }
    return {
        "n_bootstrap": n_bootstrap,
        "random_state": random_state,
        "method": "paired loan bootstrap; reselect top-ranked loans at fixed volume",
        "volumes": results,
    }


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

    required = {
        "funded_amnt",
        "total_pymnt",
        "total_rec_prncp",
        "total_rec_int",
        "total_rec_late_fee",
        "recoveries",
        "collection_recovery_fee",
    }
    missing = required - set(joined.columns)
    if missing:
        raise ValueError(f"Cash-flow outcomes are missing columns: {sorted(missing)}")

    cash_components = (
        joined["total_rec_prncp"]
        + joined["total_rec_int"]
        + joined["total_rec_late_fee"]
        + joined["recoveries"]
    )
    reconciliation_gap = (joined["total_pymnt"] - cash_components).abs()
    valid_gap = reconciliation_gap.dropna()
    if valid_gap.empty:
        raise ValueError("No complete validation cash flows for reconciliation")
    max_gap = float(valid_gap.max())
    median_gap = float(valid_gap.median())
    without_recoveries = (
        joined["total_rec_prncp"]
        + joined["total_rec_int"]
        + joined["total_rec_late_fee"]
    )
    median_gap_without_recoveries = float(
        (joined["total_pymnt"] - without_recoveries).abs().median()
    )
    recoveries_in_total_pymnt = median_gap <= median_gap_without_recoveries
    print(
        "Cash-flow reconciliation absolute gap: "
        f"max=${max_gap:.2f}, median=${median_gap:.8f}"
    )
    servicing_fee = 0.01 * joined["total_pymnt"]
    if recoveries_in_total_pymnt:
        net_profit = (
            joined["total_pymnt"]
            - joined["funded_amnt"]
            - joined["collection_recovery_fee"]
            - servicing_fee
        )
        profit_formula = (
            "total_pymnt - funded_amnt - collection_recovery_fee "
            "- 0.01 * total_pymnt"
        )
    else:
        net_profit = (
            joined["total_pymnt"]
            + joined["recoveries"]
            - joined["funded_amnt"]
            - joined["collection_recovery_fee"]
            - servicing_fee
        )
        profit_formula = (
            "total_pymnt + recoveries - funded_amnt - collection_recovery_fee "
            "- 0.01 * total_pymnt"
        )

    target = joined[cfg.TARGET].to_numpy(dtype=int)
    net_profit = net_profit.to_numpy(dtype=float)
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
        "cash_flow_reconciliation": {
            "max_abs_gap": max_gap,
            "median_abs_gap": median_gap,
            "recoveries_in_total_pymnt": bool(recoveries_in_total_pymnt),
        },
        "profit_formula": profit_formula,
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
