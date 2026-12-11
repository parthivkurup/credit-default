# Credit default model (Lending Club)

Predict the probability that a personal loan is charged off, using only what
was known at application time, and test whether the model ranks risk better
than Lending Club's own grades on loans issued after the training period.

Status: data pipeline done. Modelling in progress.

## Setup

```bash
uv sync
uv run pytest            # pipeline tests, no dataset needed
```

Dataset: "All Lending Club loan data" (wordsforthewise) on Kaggle. Put
`accepted_2007_to_2018Q4.csv` (or the `.csv.gz`) in `data/raw/`, then:

```bash
uv run python -m credit_default.prep
```

This writes `train.parquet`, `val.parquet`, `test.parquet`, a queryable
`loans.duckdb` and `prep_report.json` to `data/processed/`.

## Data decisions

All of these are set in `src/credit_default/config.py`.

| Decision | Choice | Why |
|---|---|---|
| Population | Finished loans only (Fully Paid, Charged Off) | Other statuses have no outcome yet |
| Term | 36-month loans | Data ends 2018Q4. 60-month loans issued after 2013 have not matured, and keeping only their "finished" loans over-samples early defaults |
| Vintages | 2012 to 2015 | Latest 36-month vintages with a full outcome window |
| Split | Train 2012-2013, validate 2014, test 2015 | Out of time. A random split overstates performance because it lets the model see the future economy |
| Leakage | Payment, recovery, hardship, settlement and refreshed FICO columns removed | Only known after origination |
| Benchmark | `grade`, `sub_grade`, `int_rate`, `installment` kept but not used as features | They are Lending Club's own risk estimate, which is the thing to beat |
| State | `addr_state` excluded from the challenger | Validation experiments showed no ranking benefit; state categories can encode noise and act as proxies |
| Missingness | Columns over 40% null in train dropped | Measured on train only |

## Roadmap

- [x] 1. Data prep with leakage filter (`prep.py`)
- [x] 2. Out-of-time split
- [x] 3. Logistic regression baseline (`baseline.py`)
- [x] 4. LightGBM challenger with Optuna (`challenger.py`)
- [x] 5. Calibration: reliability curve, Brier score, isotonic or Platt scaling
- [x] 6. Explainability: SHAP global importance and individual loans
- [x] 7. Business layer: approval cutoff, default rate and profit vs approving by grade
- [x] 8. Drift: PSI of scores and key features, train vs test
- [ ] 9. Final test-set evaluation, run once

## Results

The pruned 20-feature logistic baseline reaches 0.6669 validation AUC,
versus 0.6596 for Lending Club's `sub_grade` benchmark. The larger 48-feature
version reaches about 0.675 AUC, so the remaining difference is an explicit
tradeoff for a smaller, explainable model.

The LightGBM validation AUC is optimistic because Optuna tuning and early
stopping both use the validation split. Treat it as a development result.
Step 8 uses test features and scores only; test labels and outcomes are
reserved for the final model comparison in step 9.

Both models were already well calibrated on validation (ECE below 0.008).
Their mean PDs slightly under-predicted the 13.7% default rate; Platt
calibration corrects the overall level to about 13.7% while preserving ranking.
This is a small correction, mostly shifting the overall level. Platt is
preferred unless isotonic improves 5-fold out-of-fold Brier by more than 1e-4.
Neither model cleared that bar (gaps under 1e-5), so both use Platt, which
preserves ranking exactly. Assess the saved calibrators against test outcomes
in step 9.

### Explainability

Native LightGBM TreeSHAP contributions add to the model's raw log-odds with a
maximum validation-sample error of `1.2e-14`. Mean absolute SHAP and gain
importance overlap on 11 of their top 15 features; for example,
`num_tl_op_past_12m` ranks 10th by SHAP but 21st by gain, while `home_ownership`
ranks 12th by SHAP and 37th by gain. Correlated credit-limit features
(`tot_hi_cred_lim`, `total_bc_limit`, `bc_open_to_buy`) share attribution, so
their individual ranks should not be over-interpreted. Dependence plots show
higher FICO generally lowers risk contributions, while higher DTI, utilization,
and recent account openings raise them; risk drops steeply with income up to
about $100,000, then flattens. The colour for `purpose` represents an internal
category code, not an ordered value. Bureau missingness can itself create
contribution patterns, and SHAP is not causal.

- **Case A — high-risk default (validation row 86,955; PD 51.4%, uncalibrated):** Low FICO
  (672), modest annual income ($30,000), short installment-account history
  (14 months), and a low total bankcard limit ($3,200) pushed the estimate up.
  These are model contributions, not proof that any one factor caused default.
- **Case B — low-risk miss (validation row 157,138; PD 1.0%, uncalibrated):** The model
  assigned low risk largely because of FICO 832, $95,000 income, low DTI, and
  substantial available credit, yet the loan defaulted ([waterfall](./reports/shap_loan_157138.png)).
  This is the clearest example of the model's limits: an application-time
  snapshot cannot capture every later event or circumstance.
- **Case C — median-score repaid loan (validation row 82,955; PD 11.5%, uncalibrated):** A
  $35,000 loan increased the estimate, while $94,000 income and the borrower's
  account profile pulled it down. The loan was fully paid; SHAP contributions
  describe movement in log-odds, not percentage-point changes in PD.

### Business policy

Net profit includes the 1% servicing fee on `total_pymnt`, collection recovery
fees, and funded principal; `total_pymnt` already includes recoveries. At the
81.71% approval volume of Lending Club grades A–C, default rates are 11.45%
for the grade policy, 11.17% for the baseline, and 10.89% for the challenger.
Their net profits are $133.7M, $142.6M, and $143.0M:

| Policy at 81.71% approval | Default rate | Net profit |
|---|---:|---:|
| Lending Club grade | 11.45% | $133.7M |
| Logistic baseline | 11.17% | $142.6M |
| LightGBM challenger | 10.89% | $143.0M |

The baseline beats grades by $8.84M (+6.6%); its paired 1,000-resample loan
bootstrap 95% interval is $7.62M to $10.12M. The challenger's $0.46M gain over
the baseline has an interval of -$0.47M to $1.53M, which includes zero. At
50% approval, net profits are $83.1M for grades, $93.2M for the baseline, and
$95.7M for the challenger. In the 10%-increment sweep, profit per dollar lent
peaks at 50% for the baseline (8.48 cents) and challenger (8.72 cents); the
grade policy peaks at 70% (7.83 cents). Approving everyone yields 7.73 cents
per dollar. At 50% volume, the bootstrap interval for challenger minus
baseline is $1.37M to $3.45M. These intervals are conditional on the fitted
validation scores; model-fitting and tuning uncertainty are not included.

The total-profit-maximizing challenger cutoff is about 0.378 and approves
99.06% of validation loans. Net profit is only $0.41M higher than approving
everyone, so at Lending Club's fixed prices and before funding costs,
maximizing total profit does not produce a meaningful cutoff. The model's
potential value is in selecting better loans at a constrained approval volume,
not in this near-all-loans threshold. The cutoff is a mechanical validation
result, not a recommended operating policy.

For step 9, use the challenger's calibrated validation PD threshold for 50%
approval, saved as `challenger_50pct_validation_cutoff.pd_threshold` in
`reports/business_val.json` (0.121894). Apply this same threshold to test
scores (`PD <= threshold`); do not rerank test loans or retune the threshold to
force 50% test approval. Report the resulting test approval rate so any
validation-to-test drift remains visible.

These are retrospective comparisons among loans Lending Club already
approved, so rejected-applicant outcomes and reject inference are unavailable.
Profit excludes time value of money and funding costs, and is not annualized.
Validation informed model selection; treat the estimates as development
results and reserve the 2015 test vintage (14.9% default rate) for the final
comparison in step 9.

### Feature and score drift

The drift check is label-free: it drops the test target immediately and does
not load test cash-flow outcomes. At the fixed validation threshold of
0.121894, the approval rate is 50.00% on validation and 50.35% on test. Mean
calibrated PD shifts from 13.73% to 13.81%; score PSI is 0.0032 from train to
validation and 0.0058 from train to test, both below the 0.10 watch threshold.

All monitored feature PSI values are also below 0.10. The largest train-to-test
PSIs are `purpose` (0.060), `revol_util` (0.059), and
`acc_open_past_24mths` (0.053). PSI omits missing values, so blank-rate changes
are reported separately: `num_tl_op_past_12m` and `mo_sin_old_rev_tl_op` go
from 15.67% missing in train to 0% in test; `acc_open_past_24mths` goes from
4.19% to 0%.

The missingness change has a known source-data cause. Lending Club began
recording these bureau fields in mid-2012: `num_tl_op_past_12m` is missing for
all 2012 Q1–Q2 train loans, 57% in 2012 Q3, and complete from 2012 Q4 onward.
Loans with these blank fields have a 14.1% default rate, versus 12.4% when
present, so the model could learn missingness as a proxy for early-2012
vintage. Test has no such blanks, so this missingness signal does not affect
test scores. This is a data-collection limitation, not evidence that the
borrower mix changed.

**Step 9 prediction, before test evaluation:** the 2015 default rate is 14.9%,
up from 13.7% in validation, while mean calibrated PD on test is only 13.8%.
I expect about 1.1 percentage points of under-prediction. Score PSI is 0.006
and all feature PSI values are below 0.10, so the input drift checks do not
show this worsening outcome risk. The change appears to be in outcomes not
captured by the recorded application features; step 9 will check this
prediction against the held-out labels. Step 8 itself read no test outcomes.

### What I would do next

- Train only on 2012 Q4 onward, when these bureau fields were consistently
  recorded, and re-evaluate the temporal split. Do not refit or recalibrate
  based on step 8 or the test evaluation.

| Model | Val AUC | Val KS | Test AUC | Test KS | Test Brier |
|---|---|---|---|---|---|
| Lending Club sub_grade | 0.6596 | 0.2365 | | | |
| Logistic regression | 0.6669 | 0.2426 | | | |
| LightGBM | 0.6849 | 0.2712 | | | |

## Layout

```
src/credit_default/
  config.py      paths, split years, leakage list, baseline features
  prep.py        raw CSV -> parquet splits (DuckDB)
  data.py        load_split, split_xy
  metrics.py     AUC, Gini, KS, PSI, Brier
  baseline.py    step 3 (stub with spec)
  challenger.py  step 4 (stub with spec)
tests/           runs the pipeline on a synthetic file with the real schema quirks
```
