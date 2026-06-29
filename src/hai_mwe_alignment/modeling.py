from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGETS = ["frequency_z", "dispersion_z", "forward_z", "backward_z"]
NUMERIC_FEATURES = [
    "frequency_coca_z", "dispersion_coca_z", "forward_coca_z", "backward_coca_z",
    "length1", "length2", "OTAN1", "OTAN2", "PTAN1", "PTAN2",
    "frequency1", "frequency2", "dispersion1", "dispersion2", "transparency_score",
]
CATEGORICAL_FEATURES = ["proficiency_label"]


def make_preprocessor() -> ColumnTransformer:
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("numeric", numeric_pipe, NUMERIC_FEATURES),
        ("categorical", categorical_pipe, CATEGORICAL_FEATURES),
    ])


def _rmse(y_true, y_pred) -> float:
    return float(mean_squared_error(y_true, y_pred) ** 0.5)


def evaluate_models(data: pd.DataFrame, out_dir: str | Path | None = None) -> pd.DataFrame:
    """Evaluate lightweight supervised baselines with phrase-level group splits.

    These supplementary baselines are intentionally simple and fast. They ask whether
    corpus and lexical features predict standardized human/LLM ratings under a
    phrase-held-out split, which reduces phrase memorization.
    """
    rows = []
    df = data.copy()
    groups = df["phrase"].astype(str)
    n_splits = min(3, groups.nunique())
    cv = GroupKFold(n_splits=n_splits)
    models = {
        "mean_baseline": DummyRegressor(strategy="mean"),
        "ridge": RidgeCV(alphas=np.logspace(-3, 3, 13)),
    }

    for target in TARGETS:
        y_all = pd.to_numeric(df[target], errors="coerce")
        valid = y_all.notna()
        X = df.loc[valid, NUMERIC_FEATURES + CATEGORICAL_FEATURES]
        y = y_all.loc[valid]
        g = groups.loc[valid]

        for model_name, model in models.items():
            fold_metrics = []
            for train_idx, test_idx in cv.split(X, y, groups=g):
                pipe = Pipeline([
                    ("preprocess", make_preprocessor()),
                    ("model", model),
                ])
                pipe.fit(X.iloc[train_idx], y.iloc[train_idx])
                pred = pipe.predict(X.iloc[test_idx])
                truth = y.iloc[test_idx]
                fold_metrics.append({
                    "r2": r2_score(truth, pred),
                    "mae": mean_absolute_error(truth, pred),
                    "rmse": _rmse(truth, pred),
                })
            metrics = pd.DataFrame(fold_metrics)
            rows.append({
                "target": target,
                "model": model_name,
                "cv_folds": n_splits,
                "r2_mean": metrics["r2"].mean(),
                "r2_sd": metrics["r2"].std(ddof=1),
                "mae_mean": metrics["mae"].mean(),
                "mae_sd": metrics["mae"].std(ddof=1),
                "rmse_mean": metrics["rmse"].mean(),
                "rmse_sd": metrics["rmse"].std(ddof=1),
            })

    results = pd.DataFrame(rows)
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        results.to_csv(out_dir / "baseline_model_metrics.csv", index=False)
    return results
