"""Step 6: explainability with SHAP. YOURS TO WRITE.

Run:  uv run python -m credit_default.explain

Gain importance says how much a feature was used. SHAP says how much it moved
each individual prediction, and in which direction. A lender has to be able to
tell an applicant why they were declined, so per-loan explanations are a real
requirement, not a nice-to-have.

Spec
----
1. Load models/challenger.joblib. Score a seeded random sample of 20,000 val
   loans (sample with random_state=42 so plots are reproducible). Rebuild the
   categoricals from TRAIN, as in calibrate.py.
2. Compute SHAP values with LightGBM's built-in TreeSHAP:
       contrib = model.booster_.predict(X, pred_contrib=True)
   Columns are one per feature, plus a final bias column. Values are in
   log-odds. Use the shap package only for plotting (shap.Explanation wraps
   the array). This avoids shap's own LightGBM categorical handling.
3. Sanity check, as an assert: for every row, sum(contrib) equals the raw
   log-odds from model.predict_proba(X, raw_score=True). If this fails,
   nothing after it is trustworthy.
4. Global:
     reports/shap_bar.png       mean |SHAP| per feature, top 15
     reports/shap_beeswarm.png  top 15, colour = feature value
   Save the mean |SHAP| ranking to reports/shap_importance.csv and compare it
   with the gain ranking. Note where they disagree.
5. Dependence plots for fico, dti, annual_inc, acc_open_past_24mths and one
   feature of your choice: reports/shap_dependence_<feature>.png.
   Check each shape against intuition (FICO up = risk down, etc.).
6. Local: waterfall plots for three loans, reports/shap_loan_<n>.png:
     a) a high-PD loan that defaulted (model right)
     b) a low-PD loan that defaulted (model miss: what did it not see?)
     c) a loan near the median PD
   Write 2-3 sentences per loan in the README in plain English, as you would
   explain it to the applicant or a credit officer.

Things to decide and be able to defend
--------------------------------------
- Correlated features share credit. tot_hi_cred_lim, total_bc_limit and
  bc_open_to_buy all measure available credit, so SHAP splits the effect
  between them. Do not over-read the order within a correlated group. Say so.
- Log-odds vs probability. SHAP values add up in log-odds, not in PD. The
  Platt calibrator is a linear map on log-odds (a * logit + b), so it scales
  every SHAP value by the same factor a and leaves the ranking and signs
  unchanged. Explain the uncalibrated model and state this.
- Missingness. Some bureau fields are blank for a block of loans. If a feature
  shows a cluster of SHAP values at one point, check whether those are the
  nulls. That is the model learning "no bureau data", not the feature itself.
- SHAP explains the model, not the world. A large SHAP value for a feature is
  not evidence that it causes default.
- Val only. Do not compute SHAP on test.

Optional comparison: for the logistic baseline, the SHAP value of a feature is
its coefficient times its standardised value. Check whether both models agree
on the direction of the top features.
"""

from __future__ import annotations

from . import config as cfg  # noqa: F401
from . import data, metrics  # noqa: F401


def main() -> None:
    raise NotImplementedError("Write explainability. Spec is in the module docstring.")


if __name__ == "__main__":
    main()
