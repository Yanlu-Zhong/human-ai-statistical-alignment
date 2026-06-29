from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd


def zscore(series: pd.Series) -> pd.Series:
    """Return a z-scored copy of a numeric series, preserving the original index."""
    x = pd.to_numeric(series, errors="coerce")
    sd = x.std(skipna=True, ddof=1)
    if pd.isna(sd) or sd == 0:
        return pd.Series(np.nan, index=x.index)
    return (x - x.mean(skipna=True)) / sd


def ntile(series: pd.Series, n: int = 4) -> pd.Series:
    """Approximate dplyr::ntile with rank-position bins."""
    x = pd.to_numeric(series, errors="coerce")
    mask = x.notna()
    out = pd.Series(np.nan, index=x.index, dtype="float")
    if mask.sum() == 0:
        return out
    ranks = x[mask].rank(method="first")
    out.loc[mask] = np.ceil(ranks * n / mask.sum()).clip(1, n)
    return out.astype("Int64")


def mark_outliers(series: pd.Series, sd_threshold: float = 2.5) -> pd.Series:
    """Mark values outside mean ± sd_threshold * SD as missing."""
    x = pd.to_numeric(series, errors="coerce").copy()
    mean = x.mean(skipna=True)
    sd = x.std(skipna=True, ddof=1)
    if pd.isna(sd) or sd == 0:
        return x
    return x.mask((x < mean - sd_threshold * sd) | (x > mean + sd_threshold * sd))


def safe_filename(name: str) -> str:
    """Convert a sheet or metric name into a safe filename."""
    clean = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(name)).strip("_")
    return clean[:80]


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path
