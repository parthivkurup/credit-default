"""Project settings. Every modelling-relevant data decision lives here."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
RAW_GLOB = "accepted_2007_to_2018*.csv*"  # matches .csv and .csv.gz

# Finished loans only. "Current", "Late", "In Grace Period" and "Default" have
# no final outcome yet. The "Does not meet the credit policy" statuses are
# pre-2011 loans written under different rules, so they are excluded too.
GOOD_STATUS = "Fully Paid"
BAD_STATUS = "Charged Off"

# Vintage maturity. The data ends in 2018Q4. A loan only has a known outcome
# once its full term has passed, so:
#   36-month loans issued up to end of 2015 have matured
#   60-month loans issued after 2013 have not
# Keeping "finished" loans from an immature vintage keeps only the early
# charge-offs and early prepayments, which biases the default rate.
# Default: 36-month loans, vintages 2012 to 2015.
TERM_MONTHS = (36,)

# Out-of-time split by issue year (inclusive ranges).
SPLITS = {
    "train": (2012, 2013),
    "val": (2014, 2014),
    "test": (2015, 2015),
}

# Columns with more than this share of nulls in TRAIN are dropped.
MAX_MISSING = 0.40

# Known only after origination. Using any of these is target leakage.
LEAKAGE_COLS = {
    # funding outcome, decided after the application
    "funded_amnt",
    "funded_amnt_inv",
    # payment history
    "out_prncp",
    "out_prncp_inv",
    "total_pymnt",
    "total_pymnt_inv",
    "total_rec_prncp",
    "total_rec_int",
    "total_rec_late_fee",
    "recoveries",
    "collection_recovery_fee",
    "last_pymnt_d",
    "last_pymnt_amnt",
    "next_pymnt_d",
    "pymnt_plan",
    # credit pulls refreshed after origination
    "last_credit_pull_d",
    "last_fico_range_high",
    "last_fico_range_low",
    # hardship and settlement programs
    "debt_settlement_flag",
    "debt_settlement_flag_date",
    "deferral_term",
    "payment_plan_start_date",
    "orig_projected_additional_accrued_interest",
}
LEAKAGE_PREFIXES = ("hardship_", "settlement_")

# Loan id. Kept in every split file as the join key to the outcomes files.
# Never a feature.
ID_COL = "id"

# Realised cash flows, written to {split}_outcomes.parquet for the business
# evaluation in step 7 ONLY. They are leakage as features, so they never
# appear in the split files the models read.
OUTCOME_COLS = [
    "funded_amnt",
    "total_pymnt",
    "total_rec_prncp",
    "total_rec_int",
    "total_rec_late_fee",
    "recoveries",
    "collection_recovery_fee",
]

# Identifiers and free text. Not leakage, just not usable as features here.
ID_TEXT_COLS = {
    "member_id",
    "url",
    "desc",
    "emp_title",
    "title",
    "zip_code",
    "policy_code",
}

# Lending Club's own risk pricing. Known at origination, so not leakage, but
# they are the benchmark the model is compared against. Kept in the parquet
# files, excluded from model features by default.
BENCHMARK_COLS = ["grade", "sub_grade", "int_rate", "installment"]

TARGET = "target"
NON_FEATURE_COLS = [
    ID_COL,
    TARGET,
    "issue_date",
    "issue_year",
    "term_months",
    *BENCHMARK_COLS,
]

# Excluded from model features even though they are available at origination.
EXCLUDED_FEATURE_COLS = ["addr_state"]

# Starting point for the logistic regression baseline. Edit freely.
# Logistic baseline feature set. The challenger intentionally ignores this list
# and uses data.split_xy(df) with every non-leakage, non-benchmark column.
BASELINE_FEATURES = [
    "fico",
    "dti",
    "annual_inc",
    "loan_amnt",
    "revol_util",
    "inq_last_6mths",
    "delinq_2yrs",
    "revol_bal",
    "tot_cur_bal",
    "total_acc",
    "acc_open_past_24mths",
    "bc_util",
    "mo_sin_old_il_acct",
    "mo_sin_rcnt_rev_tl_op",
    "mths_since_recent_bc",
    "mths_since_recent_inq",
    "total_bal_ex_mort",
    "home_ownership",
    "purpose",
    "verification_status",
]
