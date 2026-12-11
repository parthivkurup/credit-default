"""Step 8: drift between train, validation and test. YOURS TO WRITE.

Run:  uv run python -m credit_default.drift

The default rate goes 12.7% (train) -> 13.7% (val) -> 14.9% (test). This step
asks whether the borrowers changed too, and whether the model's scores moved
with them. A lender runs exactly this check every month on a live model.

Label-free by design
--------------------
This step reads test FEATURES and SCORES only. Do not read the test target or
the test outcomes here. Comparing input distributions is normal monitoring
and leaks nothing; looking at test default rates is step 9's job.
Drop cfg.TARGET from the test frame straight after loading it.

Spec
----
1. Score train, val and test with the challenger and apply its calibrator.
   (Rebuild categoricals from TRAIN, as in calibrate.py.)
2. Score drift: metrics.psi(train_pd, val_pd) and metrics.psi(train_pd, test_pd).
   Also report mean calibrated PD per split.
3. Feature drift: PSI train -> test for the top 15 features by mean |SHAP|
   (reports/shap_importance.csv), plus grade (Lending Club's own view of
   the population mix).
   - Numeric: metrics.psi. It bins on train deciles and drops nulls.
   - Categorical: add metrics.psi_categorical(expected, actual) that
     compares category shares directly (treat null as its own category,
     floor shares at 1e-6 like psi does). Add a test in test_metrics.py.
   - Null-rate shift: for each feature, null share in train vs test.
     psi() ignores nulls, so a feature whose blanks doubled would otherwise
     look stable.
4. Fixed-threshold approval rate: apply the 0.122 threshold saved in
   reports/business_val.json to train, val and test PDs and report the share
   approved. It was 50% on val by construction. On test this is the most
   business-relevant drift number, and it needs no labels.
5. Outputs:
     reports/drift.json  everything above
     reports/drift.png   horizontal bar chart of feature PSI, train -> test,
                         with vertical lines at 0.10 and 0.25

Reading PSI
-----------
Under 0.10 stable, 0.10 to 0.25 worth watching, over 0.25 the population has
shifted. These are industry rules of thumb, not statistical tests. With
280k test rows, tiny shifts are measurable but not necessarily important.

Things to decide and be able to defend
--------------------------------------
- A stable score distribution with a rising default rate means the model's
  inputs did not see the change coming. That is the worse case for a lender,
  and it is the honest explanation if step 9 shows under-prediction.
- Lending Club changed its own credit policy over 2012-2015 (wider access,
  larger loans). Feature drift here may be the lender's decisions, not the
  economy. You cannot fully separate the two from this data.
- Do not refit or recalibrate anything based on what you see here.
"""

from __future__ import annotations

from . import config as cfg  # noqa: F401
from . import data, metrics  # noqa: F401


def main() -> None:
    raise NotImplementedError("Write drift monitoring. Spec is in the module docstring.")


if __name__ == "__main__":
    main()
