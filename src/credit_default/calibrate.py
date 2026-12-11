"""Step 5: calibration. YOURS TO WRITE.

Run:  uv run python -m credit_default.calibrate

AUC says whether the model ranks loans correctly. Calibration says whether
the PD itself is right: of loans scored at 20%, do about 20% default?
Pricing, expected loss and capital all use the PD number, so a well-ranked
but badly calibrated model is still wrong for a bank.

Spec
----
1. Load models/baseline.joblib and models/challenger.joblib. Score the val
   split with each. The challenger needs the same categorical handling it was
   trained with (categories from TRAIN only, see challenger._categorical_columns).
2. Reliability curve per model: 10 bins by predicted PD (quantile bins, so
   each bin has the same number of loans), mean predicted PD vs actual default
   rate per bin, plus the y = x diagonal. Save to reports/calibration_val.png.
   sklearn.calibration.calibration_curve(strategy="quantile") does the binning.
3. Metrics per model: Brier score (metrics.evaluate already has it) and
   expected calibration error (ECE): sum over bins of
   (loans in bin / total loans) * |mean predicted PD - actual default rate|.
   Add ECE to metrics.py as a function with a test.
4. Fit two calibrators on the val scores and compare:
     Platt:     LogisticRegression on logit(score)
     isotonic:  IsotonicRegression(out_of_bounds="clip")
   Plot before and after on the same figure.
5. Save the chosen calibrator per model to models/, and the metrics to
   reports/calibration_val.json.

Things to decide and be able to defend
--------------------------------------
- Val is now used a third time (Optuna, early stopping, calibration). The test
  split stays untouched, so this is acceptable, but say it in the README.
  Cleaner alternative: split 2014 into two halves, tune on one, calibrate on
  the other. Worth doing if you have time.
- Fitting AND measuring calibration on val makes the "after" curve look
  perfect by construction. The honest check of a calibrator is on test, in
  step 9. Here, only use val to choose between Platt and isotonic.
- Platt vs isotonic: isotonic is more flexible but can overfit and produces a
  step function with tied scores. Platt keeps the ranking exactly. With 160k
  rows either is defensible.
- Calibration cannot fix drift. Default rate goes 13.7% (val) to 14.9% (test).
  Expect the model to under-predict on 2015 regardless. Report it, do not try
  to correct it here. Step 8 (PSI) measures it.

Expect the logistic baseline to be close to calibrated already (it is fitted
on log-loss). If calibration changes little, that is a valid finding.
"""

from __future__ import annotations

from . import config as cfg  # noqa: F401
from . import data, metrics  # noqa: F401


def main() -> None:
    raise NotImplementedError("Write calibration. Spec is in the module docstring.")


if __name__ == "__main__":
    main()
