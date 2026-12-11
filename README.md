# Predicting Lending Club defaults

Lending Club already grades every loan from A1 to G5, and the interest rate comes from that grade. I wanted to know whether a model built only from what's on the application could do better than the grades, measured both by AUC and by actual money made.

I trained on loans issued in 2012-13, tuned on 2014, and kept 2015 locked away until the very end. On those 2015 loans:

- The LightGBM model reaches an AUC of 0.688, against 0.679 for Lending Club's sub-grades.
- Approving the same number of loans, it makes about 14% more profit than approving by grade.
- Both models under-predict defaults by about 1.1 points, because 2015 loans went bad more often than earlier years. None of the drift checks on the inputs saw this coming.

## Results on the 2015 test set

| Model | Val AUC | Val KS | Test AUC | Test KS | Test Brier |
|---|---:|---:|---:|---:|---:|
| Lending Club sub-grade | 0.660 | 0.236 | 0.679 | 0.262 | n/a |
| Logistic regression | 0.667 | 0.243 | 0.676 | 0.254 | 0.121 |
| LightGBM | 0.685 | 0.271 | **0.688** | **0.272** | **0.120** |

Profit if you approve a fixed share of the 2015 loans, picking the best ones by each method:

| Approve by | Default rate (50% approved) | Profit (50% approved) | Profit (84.5% approved) |
|---|---:|---:|---:|
| Lending Club sub-grade | 8.25% | $115.2M | $177.7M |
| Logistic regression | 8.48% | $127.9M | $186.5M |
| LightGBM | **8.08%** | **$131.4M** | **$189.3M** |

84.5% is the share of 2015 loans graded A to C, so that column compares each model at the same volume as an "A to C only" policy. Profit is what borrowers actually paid back (recoveries included), minus the amount lent, collection fees and Lending Club's 1% servicing fee.

To check the gaps aren't noise, I resampled the loans 1,000 times and recomputed the profit difference each time. The 95% intervals:

| Comparison | 84.5% approved | 50% approved |
|---|---|---|
| Logistic minus grade | $7.0M to $10.6M | $11.0M to $14.4M |
| LightGBM minus logistic | $1.5M to $3.9M | $2.2M to $4.8M |

None of them cross zero. On 2014 the LightGBM edge at the looser volume did cross zero, so it only clearly pulled ahead on 2015.

![Profit and default rate by approval rate](reports/business_val.png)

### Worse AUC, more profit

The result I find most interesting: the logistic model loses to the sub-grades on test AUC (0.676 vs 0.679), and at 50% approval its loans even default slightly more often (8.48% vs 8.25%). It still makes $12.7M more.

AUC only scores how well you rank loans by default risk. Profit also depends on the interest rate. Approving by grade means taking the safest, lowest-rate loans first. The model is happy to take on a bit more risk for loans that pay a higher rate than their actual risk deserves. My reading is that Lending Club priced some loans too expensively, and the model found them. Either way, it's why I stopped treating "beats the benchmark on AUC" as the goal.

Part of the AUC story is that Lending Club's own grading got better: sub-grade AUC went from 0.660 on 2014 loans to 0.679 on 2015 loans. That's most of why the logistic model's AUC lead disappeared.

### The threshold I fixed in advance

Before touching the test set, I saved the probability-of-default (PD) cutoff that approved exactly half of the 2014 loans: 0.122. Applied unchanged to 2015, it approves 50.35% of loans. Those loans default at 8.13% and make $132.1M, against 8.29% and $115.8M if you approve the same number by grade.

### Calibration

The 2015 default rate was 14.89%. The calibrated models predicted an average of 13.74% (logistic) and 13.81% (LightGBM), so both came in about 1.1 points low. Expected calibration error is 0.012 and 0.011.

I wrote that 1.1-point estimate into this README before running the test evaluation (the drift section below explains how), so I'm fairly confident it's a real effect rather than something I went looking for afterwards.

![Reliability curves on 2015 loans](reports/calibration_test.png)

## How it's built

### Data decisions

All of these live in `src/credit_default/config.py`.

| Decision | Choice | Why |
|---|---|---|
| Population | Finished loans only (Fully Paid or Charged Off) | Anything else has no outcome yet |
| Term | 36-month loans | The data ends in 2018. A 60-month loan issued after 2013 hasn't finished, and keeping only the ones that have would over-count early defaults |
| Years | 2012 to 2015 | The latest 36-month loans with a full three years of history |
| Split | Train 2012-13, validate 2014, test 2015 | A random split lets the model peek at the future economy, which makes it look better than it is |
| Leakage | Payment, recovery, hardship, settlement and refreshed FICO columns removed | They're only known after the loan was issued |
| Benchmark | `grade`, `sub_grade`, `int_rate`, `installment` kept but never used as features | They're Lending Club's own risk estimate, which is what I'm trying to beat |
| State | `addr_state` dropped | It took 16% of the model's gain without improving AUC, so it was mostly fitting noise |
| Missing data | Columns more than 40% blank in train dropped | Decided on train only |

### The two models

**Logistic regression.** 20 features after pruning. I started with 48, but a lot of them overlapped (three versions of "total credit limit", for example) and the overlap flipped some coefficients to the wrong sign. Cutting to 20 cost about 0.008 AUC on validation (0.675 down to 0.667), which I'll take for a model where every coefficient makes sense.

**LightGBM.** Gets all 57 usable columns, tuned with 40 Optuna trials. Validation AUC is a little flattering because tuning and early stopping both used 2014.

### Calibration

Both models were already close on 2014 (ECE under 0.008), just slightly low on average. I compared Platt scaling with isotonic regression using 5-fold cross-validation on the 2014 loans. They came out within 0.00001 of each other on Brier score, so I went with Platt. It's simpler and keeps the ranking exactly.

### Explaining the LightGBM model

I used LightGBM's built-in SHAP values (they add back up to the model's raw score to within 1e-14). Top drivers, roughly in order: income, FICO, loan amount, recent account openings, DTI, loan purpose.

![SHAP summary](reports/shap_beeswarm.png)

Everything points the way you'd expect: higher FICO and income lower the risk, bigger loans and more recent credit-seeking raise it. Income is the odd one. Risk falls fast up to about $100k and bottoms out around $100-150k, then creeps back up a little for very high earners. Correlated features like `tot_hi_cred_lim`, `total_bc_limit` and `bc_open_to_buy` share credit with each other, so I wouldn't read much into their order.

Three individual loans from 2014 (the PDs are before calibration):

- **A risky loan that did default (PD 51%).** FICO of 672, $30k income, a $3,200 bankcard limit and only 14 months of instalment credit history. Every one of those pushed the score up.
- **A safe-looking loan that defaulted anyway (PD 1%).** FICO 832, $95k income, low DTI, plenty of unused credit. The model had no reason to worry, and it still went bad. Nothing on an application can see a job loss or a medical bill coming. [Waterfall plot](reports/shap_loan_157138.png).
- **An average loan (PD 11.5%) that was repaid.** The $35k loan size pushed risk up, and $94k income pulled it back down.

### Picking a cutoff

My first attempt was to choose the cutoff that maximised total profit on 2014. It approved 99% of loans and beat "approve everyone" by only $0.41M. At Lending Club's prices, almost every loan was profitable on average before funding costs, so maximising total profit just says "lend to everyone".

Profit per dollar lent is more useful if your capital is limited. On 2014 loans, both models peak at 50% approval (8.5 cents per dollar for logistic, 8.7 cents for LightGBM), against 7.7 cents for approving everything and 7.8 cents at best for grades. That's why the fixed threshold targets 50%.

Caveat: every loan here had already been approved by Lending Club. I never see the people they rejected, so "approve 100%" means "approve everyone they approved". The profit numbers also ignore funding costs and the time value of money, and they're three-year returns, not annual ones.

### Drift

Before opening the 2015 outcomes, I compared the 2015 inputs and scores with training (no labels involved). Everything looked stable. Score PSI was 0.006, every feature was under 0.10, and the 2014 threshold still approved 50.35% of 2015 loans. So the model thought 2015 borrowers looked just like 2014's.

But the default rate had gone from 13.7% to 14.9%, while the average predicted PD was only 13.8%. That's where the 1.1-point prediction came from. Whatever made 2015 worse wasn't in the application data.

![Feature drift, train to test](reports/drift.png)

One thing the drift check did turn up was data collection, not borrowers. Some credit bureau fields, like `num_tl_op_past_12m`, are blank for all of early 2012, about 57% of 2012 Q3, and never after that. Lending Club simply started recording them mid-2012. The blank loans defaulted more (14.1% vs 12.4%), so the model probably learned "blank means an early-2012 loan". It doesn't matter for 2015, which has no blanks, but I'd fix it next time.

### What I'd do next

- Train only on loans from 2012 Q4 onward, once those bureau fields were consistently recorded.
- Build an approval rule that uses the interest rate directly: approve a loan when expected interest outweighs expected loss. A plain PD cutoff ignores pricing, which is exactly where the profit came from.
- Look into reject inference to deal with only seeing approved loans.
- Re-calibrate the average default level on the most recent labelled year, to handle the kind of drift that showed up in 2015.

## Running it

```bash
uv sync
uv run pytest            # runs on a synthetic file, no dataset needed
```

Get "All Lending Club loan data" (wordsforthewise) from Kaggle and put `accepted_2007_to_2018Q4.csv` (or the `.csv.gz`) in `data/raw/`. Then run the steps in order:

```bash
uv run python -m credit_default.prep
uv run python -m credit_default.baseline
uv run python -m credit_default.challenger
uv run python -m credit_default.calibrate
uv run python -m credit_default.explain
uv run python -m credit_default.business
uv run python -m credit_default.drift
uv run python -m credit_default.evaluate   # refuses to run twice without --force
```

Prep writes `train.parquet`, `val.parquet` and `test.parquet` to `data/processed/`, along with `train_outcomes.parquet`, `val_outcomes.parquet` and `test_outcomes.parquet`, which hold the actual repayments (used only to score profit, never as features), a queryable `loans.duckdb` and `prep_report.json`.

```
src/credit_default/
  config.py          paths, split years, leakage list, feature lists
  prep.py            raw CSV to parquet splits and outcomes files (DuckDB)
  data.py            load_split, load_outcomes, split_xy
  metrics.py         AUC, Gini, KS, PSI, categorical PSI, Brier, ECE
  baseline.py        logistic regression
  challenger.py      LightGBM with Optuna
  calibrate.py       Platt vs isotonic, chosen by cross-validation
  explain.py         SHAP plots and individual loans
  business.py        profit comparison on actual repayments
  business_utils.py  shared policy and bootstrap helpers
  drift.py           label-free PSI checks
  evaluate.py        final 2015 evaluation
tests/               pipeline, metrics, calibration, business and evaluation tests
reports/             metrics and plots for every step
```
