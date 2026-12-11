"""Synthetic CSV with the Lending Club schema quirks, so the pipeline can be
tested without the 1.6 GB file."""

import numpy as np
import pandas as pd
import pytest

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


@pytest.fixture(scope="session")
def raw_csv(tmp_path_factory):
    rng = np.random.default_rng(0)
    n = 6000
    year = rng.integers(2011, 2018, n)
    status = rng.choice(
        ["Fully Paid", "Charged Off", "Current", "Late (31-120 days)",
         "Does not meet the credit policy. Status:Charged Off"],
        n, p=[0.60, 0.15, 0.20, 0.03, 0.02],
    )
    fico_low = rng.integers(660, 800, n)
    df = pd.DataFrame({
        "id": rng.permutation(np.arange(10**6, 10**6 + n)),
        "member_id": np.nan,
        "loan_amnt": rng.integers(1, 35, n) * 1000,
        "funded_amnt": rng.integers(1, 35, n) * 1000,
        "funded_amnt_inv": rng.integers(1, 35, n) * 1000,
        "term": rng.choice([" 36 months", " 60 months"], n, p=[0.7, 0.3]),
        "int_rate": rng.uniform(5, 25, n).round(2),
        "installment": rng.uniform(50, 900, n).round(2),
        "grade": rng.choice(list("ABCDEFG"), n),
        "sub_grade": [g + str(i) for g, i in zip(rng.choice(list("ABCDEFG"), n), rng.integers(1, 6, n))],
        "emp_title": "Teacher",
        "emp_length": rng.choice(["< 1 year", "1 year", "5 years", "10+ years", None], n),
        "home_ownership": rng.choice(["RENT", "MORTGAGE", "OWN"], n),
        "annual_inc": rng.lognormal(11, 0.5, n).round(0),
        "verification_status": rng.choice(["Verified", "Not Verified"], n),
        "issue_d": [f"{MONTHS[m]}-{y}" for m, y in zip(rng.integers(0, 12, n), year)],
        "loan_status": status,
        "pymnt_plan": "n",
        "purpose": rng.choice(["debt_consolidation", "credit_card", "car"], n),
        "zip_code": "940xx",
        "addr_state": rng.choice(["CA", "NY", "TX"], n),
        "dti": rng.uniform(0, 35, n).round(2),
        "earliest_cr_line": [f"{MONTHS[m]}-{y}" for m, y in zip(rng.integers(0, 12, n), rng.integers(1985, 2008, n))],
        "fico_range_low": fico_low,
        "fico_range_high": fico_low + 4,
        "revol_util": [f"{v:.1f}%" for v in rng.uniform(0, 100, n)],  # text variant
        "inq_last_6mths": rng.integers(0, 5, n),
        "open_acc": rng.integers(1, 30, n),
        "delinq_2yrs": rng.integers(0, 3, n),
        "pub_rec": rng.integers(0, 2, n),
        "out_prncp": 0.0,
        "total_pymnt": rng.uniform(0, 40000, n).round(2),
        "recoveries": np.where(status == "Charged Off", rng.uniform(0, 3000, n), 0).round(2),
        "last_pymnt_d": "Jan-2018",
        "last_fico_range_high": rng.integers(500, 850, n),
        "last_fico_range_low": rng.integers(500, 850, n),
        "policy_code": 1,
        "application_type": "Individual",                       # constant
        "annual_inc_joint": np.where(rng.random(n) < 0.05, 90000.0, np.nan),  # mostly null
        "hardship_flag": "N",
        "hardship_amount": np.nan,
        "debt_settlement_flag": "N",
        "settlement_amount": np.nan,
    })
    path = tmp_path_factory.mktemp("raw") / "accepted_2007_to_2018Q4.csv"
    df.to_csv(path, index=False)
    # The real file ends with summary rows that are not loans.
    with open(path, "a") as f:
        f.write("Total amount funded in policy code 1: 1465324575" + "," * (df.shape[1] - 1) + "\n")
        f.write("Total amount funded in policy code 2: 521953170" + "," * (df.shape[1] - 1) + "\n")
    return path


@pytest.fixture(scope="session")
def processed(raw_csv, tmp_path_factory):
    from credit_default import prep

    out = tmp_path_factory.mktemp("processed")
    report = prep.build(raw_path=raw_csv, out_dir=out)
    return out, report
