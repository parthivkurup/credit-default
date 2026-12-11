import pandas as pd
import pytest

from credit_default import config as cfg
from credit_default import data


@pytest.fixture(scope="module")
def splits(processed):
    out, _ = processed
    return {name: pd.read_parquet(out / f"{name}.parquet") for name in cfg.SPLITS}


def test_no_leakage_columns_survive(splits):
    for df in splits.values():
        leaked = [
            c for c in df.columns
            if c in cfg.LEAKAGE_COLS or c.startswith(cfg.LEAKAGE_PREFIXES)
        ]
        assert leaked == []
        assert not set(df.columns) & cfg.ID_TEXT_COLS
        assert "loan_status" not in df.columns


def test_outcomes_files_join_one_to_one(processed, splits):
    out, report = processed
    for name, df in splits.items():
        outcomes = data.load_outcomes(name, out)
        assert df[cfg.ID_COL].is_unique and outcomes[cfg.ID_COL].is_unique
        assert set(df[cfg.ID_COL]) == set(outcomes[cfg.ID_COL])
        # cash-flow columns live only in the outcomes files
        assert {"total_pymnt", "recoveries", "funded_amnt"} <= set(outcomes.columns)
        assert not set(df.columns) & set(cfg.OUTCOME_COLS)
    assert "total_pymnt" in report["outcome_columns"]


def test_id_is_never_a_feature(splits):
    X, _ = data.split_xy(splits["train"])
    assert cfg.ID_COL not in X.columns
    with pytest.raises(ValueError):
        data.split_xy(splits["train"], [cfg.ID_COL])


def test_splits_are_out_of_time_and_disjoint(splits):
    for name, (lo, hi) in cfg.SPLITS.items():
        years = splits[name]["issue_year"]
        assert len(years) > 0
        assert years.between(lo, hi).all()
    assert splits["train"]["issue_date"].max() < splits["val"]["issue_date"].min()
    assert splits["val"]["issue_date"].max() < splits["test"]["issue_date"].min()


def test_target_and_population(splits):
    for df in splits.values():
        assert set(df[cfg.TARGET].unique()) == {0, 1}
        assert set(df["term_months"].unique()) <= set(cfg.TERM_MONTHS)


def test_only_finished_loans(processed, raw_csv):
    _, report = processed
    raw = pd.read_csv(raw_csv, low_memory=False)
    raw = raw[raw["loan_status"].isin([cfg.GOOD_STATUS, cfg.BAD_STATUS])]
    raw = raw[raw["term"].str.contains("36")]
    year = raw["issue_d"].str[-4:].astype(int)
    for name, (lo, hi) in cfg.SPLITS.items():
        assert report["splits"][name]["rows"] == int(year.between(lo, hi).sum())


def test_parsing(splits):
    df = splits["train"]
    assert df["revol_util"].dtype.kind == "f" and df["revol_util"].between(0, 100).all()
    assert set(df["emp_length_years"].dropna().unique()) <= {0, 1, 5, 10}
    assert (df["fico"] == df["fico"].round(0)).all() and df["fico"].between(660, 805).all()
    assert (df["credit_history_months"] > 0).all()


def test_missing_and_constant_columns_dropped(processed, splits):
    _, report = processed
    dropped = report["dropped"]
    assert "annual_inc_joint" in dropped[f"missing_over_{cfg.MAX_MISSING:.0%}_in_train"]
    assert "application_type" in dropped["constant_in_train"]
    assert "annual_inc_joint" not in splits["train"].columns
    # same columns in every split
    assert list(splits["train"].columns) == list(splits["val"].columns) == list(splits["test"].columns)


def test_split_xy_blocks_benchmark_columns(splits):
    df = splits["train"]
    X, _ = data.split_xy(df)
    assert not set(X.columns) & set(cfg.NON_FEATURE_COLS)
    assert not set(X.columns) & set(cfg.EXCLUDED_FEATURE_COLS)
    assert set(cfg.BASELINE_FEATURES) & set(df.columns) <= set(X.columns)
    with pytest.raises(ValueError):
        data.split_xy(df, ["fico", "int_rate"])
    with pytest.raises(ValueError):
        data.split_xy(df, ["addr_state"])
