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


def split_xy(
    df: pd.DataFrame, features: list[str] | None = None
) -> tuple[pd.DataFrame, pd.Series]:
    """Return (X, y). With features=None, X is every column except the target,
    dates and the Lending Club benchmark columns (grade, int_rate, ...)."""
    if features is None:
        features = [c for c in df.columns if c not in cfg.NON_FEATURE_COLS]
    banned = set(features) & set(cfg.NON_FEATURE_COLS)
    if banned:
        raise ValueError(f"Not allowed as model features: {sorted(banned)}")
    return df[features], df[cfg.TARGET]
