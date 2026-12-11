"""Shared policy-ranking, cash-flow, and bootstrap helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _sub_grade_score(sub_grade):
    letters = {letter: index for index, letter in enumerate("ABCDEFG")}
    parsed = sub_grade.astype("string").str.extract(r"^([A-G])([1-5])$", expand=True)
    letter_score = parsed[0].map(letters)
    number_score = pd.to_numeric(parsed[1], errors="coerce")
    score = letter_score * 5 + number_score - 1
    if score.isna().any():
        raise ValueError("sub_grade contains missing or invalid values")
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


def _net_profit_from_outcomes(joined):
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
        raise ValueError("No complete cash flows for reconciliation")
    without_recoveries = (
        joined["total_rec_prncp"]
        + joined["total_rec_int"]
        + joined["total_rec_late_fee"]
    )
    median_gap_without_recoveries = float(
        (joined["total_pymnt"] - without_recoveries).abs().median()
    )
    max_gap = float(valid_gap.max())
    median_gap = float(valid_gap.median())
    recoveries_in_total_pymnt = median_gap <= median_gap_without_recoveries
    servicing_fee = 0.01 * joined["total_pymnt"]
    total_received = joined["total_pymnt"]
    if recoveries_in_total_pymnt:
        profit_formula = (
            "total_pymnt - funded_amnt - collection_recovery_fee "
            "- 0.01 * total_pymnt"
        )
    else:
        total_received = total_received + joined["recoveries"]
        profit_formula = (
            "total_pymnt + recoveries - funded_amnt - collection_recovery_fee "
            "- 0.01 * total_pymnt"
        )
    net_profit = (
        total_received
        - joined["funded_amnt"]
        - joined["collection_recovery_fee"]
        - servicing_fee
    )
    return {
        "net_profit": net_profit,
        "servicing_fee": servicing_fee,
        "profit_formula": profit_formula,
        "cash_flow_reconciliation": {
            "max_abs_gap": max_gap,
            "median_abs_gap": median_gap,
            "recoveries_in_total_pymnt": bool(recoveries_in_total_pymnt),
        },
    }
