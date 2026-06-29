from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, pearsonr, skew

RATING_METRICS = ["frequency", "dispersion", "forward", "backward"]
CORPUS_MAP = {
    "frequency": "frequency_coca_z",
    "dispersion": "dispersion_coca_z",
    "forward": "forward_coca_z",
    "backward": "backward_coca_z",
}


def compute_alignment_metrics(data: pd.DataFrame) -> pd.DataFrame:
    """Compute correlation, quartile match, and standardized-error metrics."""
    rows = []
    for group, g in data.groupby("proficiency_label"):
        for metric, corpus_col in CORPUS_MAP.items():
            x = pd.to_numeric(g[corpus_col], errors="coerce")
            y = pd.to_numeric(g[f"{metric}_z"], errors="coerce")
            mask = x.notna() & y.notna()
            if mask.sum() >= 3:
                r, p = pearsonr(x[mask], y[mask])
            else:
                r, p = np.nan, np.nan
            q_col = f"{metric}_quartile"
            cq_col = f"{metric}_corpus_quartile"
            rows.append({
                "rater_group": group,
                "metric": metric,
                "n_rows": int(mask.sum()),
                "pearson_r": r,
                "pearson_p": p,
                "quartile_match_rate": float((g[q_col] == g[cq_col]).mean()),
                "mean_abs_standardized_error": float(pd.to_numeric(g[f"{metric}_abs_error"], errors="coerce").mean()),
            })
    return pd.DataFrame(rows)


def compute_distribution_stats(data: pd.DataFrame) -> pd.DataFrame:
    """Compute distributional summaries for standardized rating dimensions."""
    rows = []
    for group, g in data.groupby("proficiency_label"):
        for metric in RATING_METRICS:
            vals = pd.to_numeric(g[f"{metric}_z"], errors="coerce").dropna()
            rows.append({
                "group": group,
                "metric": metric,
                "n": int(vals.size),
                "mean": vals.mean(),
                "sd": vals.std(ddof=1),
                "skewness": skew(vals, bias=False) if vals.size >= 3 else np.nan,
                "kurtosis": kurtosis(vals, fisher=False, bias=False) if vals.size >= 4 else np.nan,
            })
    return pd.DataFrame(rows)


def aggregate_phrase_level(data: pd.DataFrame) -> pd.DataFrame:
    """Aggregate ratings by rater group, model, and phrase."""
    return data.groupby(["proficiency_label", "rater_type", "model_name", "phrase"], as_index=False).agg(
        frequency_mean=("frequency_clean", "mean"),
        dispersion_mean=("dispersion_clean", "mean"),
        forward_mean=("forward_clean", "mean"),
        backward_mean=("backward_clean", "mean"),
        frequency_z_mean=("frequency_z", "mean"),
        dispersion_z_mean=("dispersion_z", "mean"),
        forward_z_mean=("forward_z", "mean"),
        backward_z_mean=("backward_z", "mean"),
        n_raters=("rater_id", "nunique"),
    )
