"""Step 4: gradient boosting challenger. YOURS TO WRITE, after the baseline.

Run:  uv run python -m credit_default.challenger

Spec
----
1. Load train and val. Use data.split_xy(df) with no feature list: that gives
   every column except the target, dates and Lending Club's benchmark columns.
2. LightGBM handles nulls natively. Cast object columns to pandas "category"
   (same categories on train and val) instead of one-hot encoding.
3. Fit LGBMClassifier with early stopping on val (callbacks=[early_stopping(50)]).
4. Tune with Optuna, 30 to 50 trials: num_leaves, learning_rate,
   min_child_samples, feature_fraction, bagging_fraction, lambda_l2.
   Objective: val AUC.
5. Print metrics.evaluate on val, save to reports/challenger_val.json, and
   compare against reports/baseline_val.json.
6. Save the model to models/challenger.joblib.

Watch for
---------
- Tuning on val means val is no longer a clean estimate. That is what the
  test split is for. Still do not touch it here.
- If the top feature by importance is something you cannot explain as known
  at application time, stop and check config.LEAKAGE_COLS.

Expect 0.01 to 0.03 AUC over the baseline. A small gain is the normal result
on this data and is worth reporting honestly.
"""

from __future__ import annotations

from . import config as cfg  # noqa: F401
from . import data, metrics  # noqa: F401


def main() -> None:
    raise NotImplementedError("Write the challenger. Spec is in the module docstring.")


if __name__ == "__main__":
    main()
