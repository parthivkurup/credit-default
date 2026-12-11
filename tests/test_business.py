import numpy as np
import pandas as pd

from credit_default.business import (
    _best_profit_cutoff,
    _bootstrap_profit_differences,
    _score_threshold_at_volume,
    _sub_grade_score,
)
from credit_default.business_utils import _net_profit_from_outcomes


def test_sub_grade_scores_follow_lending_club_order():
    scores = _sub_grade_score(pd.Series(["A1", "A5", "B1", "G5"]))

    np.testing.assert_array_equal(scores, [0, 4, 5, 34])


def test_profit_cutoff_keeps_equal_scores_together():
    result = _best_profit_cutoff(
        scores=np.array([0.1, 0.2, 0.2, 0.3]),
        target=np.array([0, 1, 0, 1]),
        net_profit=np.array([2.0, -1.0, 3.0, -10.0]),
        funded_amount=np.full(4, 100.0),
    )

    assert result["pd_threshold"] == 0.2
    assert result["loans_approved"] == 3
    assert result["total_net_profit"] == 4.0
    assert result["profit_per_dollar_lent"] == 4 / 300


def test_bootstrap_profit_differences_are_paired():
    order = np.arange(4)
    result = _bootstrap_profit_differences(
        policy_orders={
            "grade": order,
            "baseline": order,
            "challenger": order,
        },
        net_profit=np.array([1.0, -2.0, 3.0, -4.0]),
        approval_rates={"half_volume": 0.5},
        n_bootstrap=20,
    )

    comparisons = result["volumes"]["half_volume"]["comparisons"]
    assert result["n_bootstrap"] == 20
    assert comparisons["baseline_minus_grade"]["ci_95"] == [0.0, 0.0]
    assert comparisons["challenger_minus_baseline"]["ci_95"] == [0.0, 0.0]


def test_score_threshold_is_fixed_at_the_validation_volume_boundary():
    result = _score_threshold_at_volume(
        scores=np.array([0.1, 0.2, 0.2, 0.8]),
        approval_rate=0.5,
    )

    assert result["pd_threshold"] == 0.2
    assert result["loans_approved"] == 3
    assert result["validation_approval_rate"] == 0.75


def test_net_profit_counts_servicing_fee_without_double_counting_recoveries():
    outcomes = pd.DataFrame(
        {
            "funded_amnt": [100.0],
            "total_pymnt": [120.0],
            "total_rec_prncp": [100.0],
            "total_rec_int": [15.0],
            "total_rec_late_fee": [2.0],
            "recoveries": [3.0],
            "collection_recovery_fee": [1.0],
        }
    )

    result = _net_profit_from_outcomes(outcomes)

    assert result["cash_flow_reconciliation"]["recoveries_in_total_pymnt"] is True
    assert result["net_profit"].iloc[0] == 17.8
    assert result["servicing_fee"].iloc[0] == 1.2
