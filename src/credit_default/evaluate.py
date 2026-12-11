"""Step 9: final evaluation on the 2015 test split. YOURS TO WRITE. RUN ONCE.

Run:  uv run python -m credit_default.evaluate

Everything until now was tuned, selected or calibrated on 2014. This is the
only honest estimate of how the models would have performed on the next year
of loans. It only counts if nothing is changed after seeing it.

Run-once guard
--------------
If reports/test_results.json already exists, refuse to run and exit with a
message, unless --force is passed. If you do force a rerun (a bug, not a bad
number), say so in the README and in the commit message. Commit straight
after the first run so git records what the first run produced.

Spec
----
1. Load test and data.load_outcomes("test"). Join on id, validate one-to-one.
2. Score test with: sub_grade benchmark, baseline (raw and calibrated),
   challenger (raw and calibrated). Rebuild challenger categoricals from TRAIN.
3. Ranking and calibration, per model:
   AUC, KS, Gini, Brier, ECE (metrics.evaluate + metrics.expected_calibration_error).
   Calibration metrics on the CALIBRATED scores; AUC/KS are the same either way
   for Platt. Fill the README results table from these numbers.
4. reports/calibration_test.png: reliability curves on test, calibrated
   baseline and challenger, y = x diagonal. Expect the points above the
   diagonal (under-prediction), because 2015 defaulted more than 2014.
   Report mean calibrated PD vs actual default rate.
5. Business, reusing business.py functions (move shared helpers if needed,
   do not copy-paste):
   a) Fixed threshold: approve test loans with challenger calibrated
      PD <= the 0.122 saved in reports/business_val.json. Report approval
      rate, default rate, net profit, profit per dollar lent.
   b) Same volume by grade: approve the best sub_grades up to the approval
      rate (a) achieved. Same metrics. This is the fair comparison for (a).
   c) Matched volume at grade A-C, and at 50%: grade vs baseline vs
      challenger, with the paired bootstrap CIs from business.py.
6. Write reports/test_results.json with everything above, and update the
   README: results table, calibration paragraph, business paragraph,
   roadmap ticked.

How to write up the results
---------------------------
- Report val and test side by side. A drop from val to test is expected,
  because val was used to tune. The size of the drop is itself a finding.
- If the challenger's edge over the baseline shrinks or disappears on test,
  say so. "The simpler model held up as well" is a legitimate conclusion.
- Connect under-prediction on test to the drift found in step 8.
- No new models, features or calibrators after this run. Anything you would
  change goes in a "What I would do next" section instead.
"""

from __future__ import annotations

from . import config as cfg  # noqa: F401
from . import data, metrics  # noqa: F401


def main() -> None:
    raise NotImplementedError("Write the final evaluation. Spec is in the module docstring.")


if __name__ == "__main__":
    main()
