# Credit default model (Lending Club)

Predict the probability that a personal loan is charged off using information
available at application time, then compare risk ranking and realized profit
against Lending Club's grades on loans issued after the training period.

**2015 test AUC:** LightGBM challenger 0.688.<br>
**Business:** +14% net profit versus grades at the same approval rate.<br>
**Calibration:** 1.1-point PD under-prediction; input PSI missed outcome drift.

## Setup

```bash
uv sync
uv run pytest            # pipeline tests, no dataset needed
```

Dataset: "All Lending Club loan data" (wordsforthewise) on Kaggle. Put
`accepted_2007_to_2018Q4.csv` (or the `.csv.gz`) in `data/raw/`. Run these
commands in order to prepare the data and reproduce the results:

```bash
uv run python -m credit_default.prep
uv run python -m credit_default.baseline
uv run python -m credit_default.challenger
uv run python -m credit_default.calibrate
uv run python -m credit_default.explain
uv run python -m credit_default.business
uv run python -m credit_default.drift
uv run python -m credit_default.evaluate   # run once
```

The prep step writes `train.parquet`, `val.parquet`, `test.parquet`, a
queryable `loans.duckdb` and `prep_report.json` to `data/processed/`.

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
- [x] 9. Final test-set evaluation, run once

## Results

### Final test evaluation

| Model | Val AUC | Val KS | Test AUC | Test KS | Test Brier |
|---|---:|---:|---:|---:|---:|
| Lending Club sub-grade | 0.6596 | 0.2365 | 0.6787 | 0.2619 | — |
| Logistic regression | 0.6669 | 0.2426 | 0.6759 | 0.2540 | 0.1207 |
| LightGBM challenger | 0.6849 | 0.2712 | **0.6879** | **0.2721** | **0.1196** |

| Test policy | Default rate at 50% | Net profit at 50% | Net profit at A-C volume |
|---|---:|---:|---:|
| Lending Club sub-grade | 8.25% | $115.2M | $177.7M |
| Logistic baseline | 8.48% | $127.9M | $186.5M |
| LightGBM challenger | **8.08%** | **$131.4M** | **$189.3M** |

The challenger leads both alternatives on AUC and net profit at both matched
volumes. At A-C volume (84.54% approval), default rates are 12.44% for grades,
12.43% for baseline, and 12.18% for challenger. The 1,000-resample paired
bootstrap intervals are $7.00M–$10.62M for baseline minus grade and
$1.50M–$3.94M for challenger minus baseline. At 50% volume, both differences
also have intervals above zero: $11.03M–$14.44M and $2.21M–$4.84M,
respectively. These intervals condition on fitted model rankings.

The fixed validation PD threshold of 0.121894 approves 50.35% of test loans.
At this same volume, the challenger earns $132.1M net profit versus $115.8M
for the grade policy (+14%); default rates are 8.13% and 8.29%.

The baseline loses to sub-grade on test AUC (0.676 vs 0.679), yet earns
$12.7M more at 50% approval despite a slightly higher default rate (8.48% vs
8.25%). AUC measures ranking of defaults; net profit also includes interest
received in `total_pymnt`. Grades prioritize the lowest-risk, lower-rate
loans, while the baseline accepts slightly more risk in selecting higher-rate
loans whose outcomes are better than their Lending Club grades imply. This is
consistent with Lending Club pricing some loans too high relative to their
risk, and shows why AUC alone is not the right success criterion. Lending
Club's sub-grade AUC rose from 0.660 on validation to 0.679 on test, which
accounts for much of the baseline's lost AUC advantage.

Test default rate is 14.89%, while mean calibrated PD is 13.74% for baseline
and 13.81% for challenger: under-predictions of 1.15 and 1.07 percentage
points. Test Brier scores are 0.1207 and 0.1196; ECE is 0.0120 and 0.0112,
respectively. The step-8 prediction of about 1.1 points of under-prediction
was close.

### Development results

The pruned 20-feature logistic baseline reaches 0.6669 validation AUC,
versus 0.6596 for Lending Club's `sub_grade` benchmark. The larger 48-feature
version reaches about 0.675 AUC, so the remaining difference is an explicit
tradeoff for a smaller, explainable model.

The LightGBM validation AUC is optimistic because Optuna tuning and early
stopping both use the validation split. Treat it as a development result.
Step 8 monitored test features and scores only; test labels and outcomes were
opened only in the final evaluation.

Both models were already well calibrated on validation (ECE below 0.008).
Their mean PDs slightly under-predicted the 13.7% default rate; Platt
calibration corrects the overall level to about 13.7% while preserving ranking.
This is a small correction, mostly shifting the overall level. Platt is
preferred unless isotonic improves 5-fold out-of-fold Brier by more than 1e-4.
Neither model cleared that bar (gaps under 1e-5), so both use Platt, which
preserves ranking exactly. Assess the saved calibrators against test outcomes
in the final test results above.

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

Step 9 applied the challenger's calibrated validation PD threshold for 50%
approval, `0.121894`, from
`challenger_50pct_validation_cutoff.pd_threshold` in
`reports/business_val.json`. The same threshold approves 50.35% of test loans;
the test scores were not reranked to force a 50% approval rate.

These are retrospective comparisons among loans Lending Club already
approved, so rejected-applicant outcomes and reject inference are unavailable.
Profit excludes time value of money and funding costs, and is not annualized.
Validation informed model selection, so the validation figures are development
estimates.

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

**Step 9 prediction, recorded before test evaluation:** based on the 14.9%
2015 default rate versus 13.7% in validation and the test mean calibrated PD
of 13.8%, I expected about 1.1 percentage points of under-prediction. This
was confirmed: the actual test default rate is 14.89%, versus calibrated mean
PDs of 13.74% for baseline and 13.81% for challenger (under-predictions of
1.15 and 1.07 points). Score PSI is only 0.006 and every feature PSI is below
0.10, consistent with the increase in defaults coming from factors not
captured by the recorded application features. Step 8 itself read no test
outcomes.

### What I would do next

- Train only on 2012 Q4 onward, when these bureau fields were consistently
  recorded, and re-evaluate the temporal split.
- Develop a price-aware approval policy that explicitly optimizes risk-adjusted
  returns rather than AUC alone.
- Investigate reject inference or additional outcome data to address selection
  bias from Lending Club's already-approved population.
- Recalibrate the average default level on a more recent, labelled vintage to
  address the observed calibration drift; keep this test set as evaluation
  only.

## Layout

```
src/credit_default/
  config.py          paths, split years, leakage list, feature lists
  prep.py            raw CSV -> parquet splits + outcomes files (DuckDB)
  data.py            load_split, load_outcomes, split_xy
  metrics.py         AUC, Gini, KS, PSI, categorical PSI, Brier, ECE
  baseline.py        step 3: logistic regression
  challenger.py      step 4: LightGBM + Optuna
  calibrate.py       step 5: Platt vs isotonic, out-of-fold selection
  explain.py         step 6: TreeSHAP plots and case studies
  business.py        step 7: policy comparison on realised cash flows
  business_utils.py  shared policy and bootstrap helpers
  drift.py           step 8: label-free PSI monitoring
  evaluate.py        step 9: final test evaluation (run once)
tests/               pipeline, metrics, calibration, business and evaluation tests
reports/             metrics JSON and plots for every step
```
