"""Raw Lending Club CSV -> leakage-free, out-of-time train/val/test parquet.

Run:  uv run python -m credit_default.prep
Out:  data/processed/{train,val,test}.parquet
      data/processed/{train,val,test}_outcomes.parquet  (realised cash flows,
          joined on id, for step 7 evaluation only, never features)
      data/processed/loans.duckdb      (same rows, queryable with SQL)
      data/processed/prep_report.json  (row counts, default rates, dropped columns)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import duckdb

from . import config as cfg


def find_raw(raw_dir: Path = cfg.RAW_DIR) -> Path:
    matches = sorted(raw_dir.glob(cfg.RAW_GLOB))
    if not matches:
        raise FileNotFoundError(
            f"No file matching {cfg.RAW_GLOB} in {raw_dir}. "
            "Download 'All Lending Club loan data' (wordsforthewise) from Kaggle "
            "and put the accepted loans CSV there."
        )
    return matches[0]


def _q(col: str) -> str:
    return '"' + col.replace('"', '""') + '"'


def _pct_to_double(col: str) -> str:
    return f"try_cast(replace({_q(col)}::VARCHAR, '%', '') AS DOUBLE) AS {_q(col)}"


def build(
    raw_path: Path | None = None,
    out_dir: Path = cfg.PROCESSED_DIR,
    splits: dict[str, tuple[int, int]] = cfg.SPLITS,
    terms: tuple[int, ...] = cfg.TERM_MONTHS,
    max_missing: float = cfg.MAX_MISSING,
) -> dict:
    raw_path = raw_path or find_raw()
    out_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(out_dir / "loans.duckdb"))

    # sample_size=-1 sniffs types from the whole file. The Kaggle CSV ends with
    # summary rows ("Total amount funded in policy code 1: ...") that break
    # type inference if only the head of the file is sampled.
    path_sql = str(raw_path).replace("'", "''")
    con.execute(
        f"CREATE OR REPLACE TEMP VIEW raw AS "
        f"SELECT * FROM read_csv('{path_sql}', sample_size=-1)"
    )
    schema = {name: dtype for name, dtype, *_ in con.execute("DESCRIBE raw").fetchall()}

    missing_required = {"loan_status", "issue_d", "term"} - schema.keys()
    if missing_required:
        raise ValueError(f"Raw file is missing required columns: {sorted(missing_required)}")

    # 1. Columns removed before anything else sees them.
    leakage = sorted(
        c for c in schema if c in cfg.LEAKAGE_COLS or c.startswith(cfg.LEAKAGE_PREFIXES)
    )
    id_text = sorted(c for c in schema if c in cfg.ID_TEXT_COLS)
    parsed = [
        c
        for c in (
            "loan_status",
            "issue_d",
            "term",
            "emp_length",
            "earliest_cr_line",
            "fico_range_low",
            "fico_range_high",
        )
        if c in schema
    ]
    exclude = ", ".join(_q(c) for c in leakage + id_text + parsed)

    # 2. Percent strings ("13.99%") to numbers, if this export stores them as text.
    replaces = [
        _pct_to_double(c)
        for c in ("int_rate", "revol_util")
        if c in schema and schema[c] == "VARCHAR"
    ]
    # id is read as text when the file's trailing summary rows are sniffed.
    if cfg.ID_COL not in schema:
        raise ValueError(f"Raw file has no {cfg.ID_COL} column to join outcomes on.")
    replaces.append(f"try_cast({_q(cfg.ID_COL)} AS BIGINT) AS {_q(cfg.ID_COL)}")
    replace_sql = f"REPLACE ({', '.join(replaces)})" if replaces else ""

    # 3. Derived features, all from application-time fields.
    derived = [
        f"(loan_status = '{cfg.BAD_STATUS}')::INTEGER AS {cfg.TARGET}",
        "year(issue_date) AS issue_year",
    ]
    if "emp_length" in schema:
        derived.append(
            "CASE WHEN emp_length LIKE '<%' THEN 0 "
            "ELSE try_cast(regexp_extract(emp_length::VARCHAR, '(\\d+)', 1) AS INTEGER) END "
            "AS emp_length_years"
        )
    if "earliest_cr_line" in schema:
        derived.append(
            "date_diff('month', try_strptime(earliest_cr_line::VARCHAR, '%b-%Y')::DATE, "
            "issue_date) AS credit_history_months"
        )
    if {"fico_range_low", "fico_range_high"} <= schema.keys():
        derived.append("(fico_range_low + fico_range_high) / 2.0 AS fico")

    year_lo = min(lo for lo, _ in splits.values())
    year_hi = max(hi for _, hi in splits.values())
    terms_sql = ", ".join(str(int(t)) for t in terms)

    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE filtered AS
        WITH base AS (
            SELECT *,
                   try_strptime(issue_d::VARCHAR, '%b-%Y')::DATE AS issue_date,
                   try_cast(regexp_extract(term::VARCHAR, '(\\d+)', 1) AS INTEGER) AS term_months
            FROM raw
            WHERE loan_status IN ('{cfg.GOOD_STATUS}', '{cfg.BAD_STATUS}')
        )
        SELECT * FROM base
        WHERE term_months IN ({terms_sql})
          AND year(issue_date) BETWEEN {year_lo} AND {year_hi}
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TABLE loans AS
        SELECT * EXCLUDE ({exclude}) {replace_sql},
               {", ".join(derived)}
        FROM filtered
        """
    )
    n_rows, n_ids, n_null = con.execute(
        f"SELECT count(*), count(DISTINCT {_q(cfg.ID_COL)}), "
        f"count(*) - count({_q(cfg.ID_COL)}) FROM loans"
    ).fetchone()
    if n_null or n_ids != n_rows:
        raise ValueError(
            f"{cfg.ID_COL} must be unique and non-null to join outcomes: "
            f"{n_rows} rows, {n_ids} distinct, {n_null} null."
        )

    # Realised cash flows for the business evaluation only. Separate table and
    # files, so nothing that reads the split files can use them as features.
    outcome_cols = [c for c in cfg.OUTCOME_COLS if c in schema]
    outcome_sql = ", ".join(f"try_cast({_q(c)} AS DOUBLE) AS {_q(c)}" for c in outcome_cols)
    con.execute(
        f"""
        CREATE OR REPLACE TABLE outcomes AS
        SELECT try_cast({_q(cfg.ID_COL)} AS BIGINT) AS {_q(cfg.ID_COL)},
               year(issue_date) AS issue_year,
               {outcome_sql}
        FROM filtered
        """
    )

    # 4. Missingness and constant columns, measured on TRAIN only so that
    #    validation and test never influence which features exist.
    tr_lo, tr_hi = splits["train"]
    train_where = f"issue_year BETWEEN {tr_lo} AND {tr_hi}"
    n_train = con.execute(f"SELECT count(*) FROM loans WHERE {train_where}").fetchone()[0]
    if n_train == 0:
        raise ValueError(f"No training rows for issue years {tr_lo} to {tr_hi}.")

    cols = [r[0] for r in con.execute("DESCRIBE loans").fetchall()]
    null_share = con.execute(
        "SELECT "
        + ", ".join(f"avg(({_q(c)} IS NULL)::INTEGER)" for c in cols)
        + f" FROM loans WHERE {train_where}"
    ).fetchone()
    n_distinct = con.execute(
        "SELECT "
        + ", ".join(f"count(DISTINCT {_q(c)})" for c in cols)
        + f" FROM loans WHERE {train_where}"
    ).fetchone()

    protected = set(cfg.NON_FEATURE_COLS)
    too_missing = {
        c: round(float(s), 4)
        for c, s in zip(cols, null_share)
        if s > max_missing and c not in protected
    }
    constant = [
        c
        for c, n in zip(cols, n_distinct)
        if n <= 1 and c not in protected and c not in too_missing
    ]
    keep = [c for c in cols if c not in too_missing and c not in constant]
    keep_sql = ", ".join(_q(c) for c in keep)

    # 5. Out-of-time split.
    split_stats = {}
    for name, (lo, hi) in splits.items():
        where = f"issue_year BETWEEN {lo} AND {hi}"
        out_path = str(out_dir / f"{name}.parquet").replace("'", "''")
        con.execute(
            f"COPY (SELECT {keep_sql} FROM loans WHERE {where} ORDER BY issue_date) "
            f"TO '{out_path}' (FORMAT parquet)"
        )
        outcomes_path = str(out_dir / f"{name}_outcomes.parquet").replace("'", "''")
        con.execute(
            f"COPY (SELECT * EXCLUDE (issue_year) FROM outcomes WHERE {where} "
            f"ORDER BY {_q(cfg.ID_COL)}) TO '{outcomes_path}' (FORMAT parquet)"
        )
        rows, rate = con.execute(
            f"SELECT count(*), avg({cfg.TARGET}) FROM loans WHERE {where}"
        ).fetchone()
        split_stats[name] = {
            "issue_years": [lo, hi],
            "rows": rows,
            "default_rate": round(rate, 4) if rate is not None else None,
        }

    report = {
        "raw_file": raw_path.name,
        "terms_months": list(terms),
        "splits": split_stats,
        "columns_kept": keep,
        "outcome_columns": outcome_cols,
        "dropped": {
            "leakage": leakage,
            "id_or_text": id_text,
            "parsed_into_derived": parsed,
            f"missing_over_{max_missing:.0%}_in_train": too_missing,
            "constant_in_train": constant,
        },
    }
    (out_dir / "prep_report.json").write_text(json.dumps(report, indent=2))
    con.close()
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw", type=Path, default=None, help="Path to the accepted loans CSV")
    args = parser.parse_args()

    report = build(raw_path=args.raw)
    print(f"Raw file: {report['raw_file']}  terms: {report['terms_months']}")
    for name, s in report["splits"].items():
        print(
            f"  {name:<5} {s['issue_years'][0]}-{s['issue_years'][1]}  "
            f"rows={s['rows']:>8,}  default_rate={s['default_rate']}"
        )
    dropped = report["dropped"]
    print(f"Kept {len(report['columns_kept'])} columns.")
    for reason, items in dropped.items():
        print(f"  dropped {len(items):>3}  {reason}")
    print(f"Details: {cfg.PROCESSED_DIR / 'prep_report.json'}")


if __name__ == "__main__":
    main()
