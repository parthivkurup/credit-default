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
- [ ] 7. Business layer: approval cutoff, default rate and profit vs approving by grade
- [ ] 8. Drift: PSI of scores and key features, train vs test
- [ ] 9. Final test-set evaluation, run once

## Results

The pruned 20-feature logistic baseline reaches 0.6669 validation AUC,
versus 0.6596 for Lending Club's `sub_grade` benchmark. The larger 48-feature
version reaches about 0.675 AUC, so the remaining difference is an explicit
tradeoff for a smaller, explainable model.

The LightGBM validation AUC is optimistic because Optuna tuning and early
stopping both use the validation split. Treat it as a development result; the
untouched test split is reserved for the final model comparison in step 9.

Both models were already well calibrated on validation (ECE below 0.008).
Their mean PDs slightly under-predicted the 13.7% default rate; Platt
calibration corrects the overall level to about 13.7% while preserving ranking.
This is a small correction, mostly shifting the overall level. Platt is
preferred unless isotonic improves 5-fold out-of-fold Brier by more than 1e-4.
Neither model cleared that bar (gaps under 1e-5), so both use Platt, which
preserves ranking exactly. Assess the saved calibrators on the untouched test
split in step 9.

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
