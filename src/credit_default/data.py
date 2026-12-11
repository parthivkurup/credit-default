"""Load the processed splits."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import config as cfg


def load_split(name: str, processed_dir: Path = cfg.PROCESSED_DIR) -> pd.DataFrame:
    """name is 'train', 'val' or 'test'."""
    path = processed_dir / f"{name}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: uv run python -m credit_default.prep")
    return pd.read_parquet(path)


def load_outcomes(name: str, processed_dir: Path = cfg.PROCESSED_DIR) -> pd.DataFrame:
    """Realised cash flows for a split, keyed by id. Evaluation only: these
    columns are leakage and must never be passed to a model."""
    path = processed_dir / f"{name}_outcomes.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Rerun: uv run python -m credit_default.prep")
    return pd.read_parquet(path)


def split_xy(
    df: pd.DataFrame, features: list[str] | None = None
) -> tuple[pd.DataFrame, pd.Series]:
    """Return (X, y). With features=None, X is every column except the target,
    dates, benchmark columns and configured exclusions."""
    if features is None:
        excluded = set(cfg.NON_FEATURE_COLS) | set(cfg.EXCLUDED_FEATURE_COLS)
        features = [c for c in df.columns if c not in excluded]
    banned = set(features) & set(cfg.NON_FEATURE_COLS)
    if banned:
        raise ValueError(f"Not allowed as model features: {sorted(banned)}")
    excluded = set(features) & set(cfg.EXCLUDED_FEATURE_COLS)
    if excluded:
        raise ValueError(f"Excluded from model features: {sorted(excluded)}")
    return df[features], df[cfg.TARGET]
