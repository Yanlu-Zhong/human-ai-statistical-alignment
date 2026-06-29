from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from .utils import mark_outliers, ntile, safe_filename, zscore

RATING_METRICS = ["frequency", "dispersion", "forward", "backward"]
CORPUS_MAP = {
    "frequency": "frequency_coca_z",
    "dispersion": "dispersion_coca_z",
    "forward": "forward_coca_z",
    "backward": "backward_coca_z",
}
DIFF_CORPUS_MAP = {
    "frequency": "frequency_coca_z",
    "dispersion": "dispersion_coca_z",
    "forward": "forward_coca_boxcox_z",
    "backward": "backward_coca_boxcox_z",
}


def load_raw_workbook(path: str | Path) -> dict[str, pd.DataFrame]:
    """Load the appendix workbook into named DataFrames."""
    path = Path(path)
    return {sheet: pd.read_excel(path, sheet_name=sheet) for sheet in pd.ExcelFile(path).sheet_names}


def build_human_long(intuition: pd.DataFrame) -> pd.DataFrame:
    """Convert the Qualtrics-style human-rating sheet into anonymized long format.

    The first 17 columns are survey-platform metadata in the supplied workbook and are removed.
    """
    raw = intuition[intuition["Finished"] != 0].copy()
    raw.columns = [str(x) for x in raw.iloc[0].tolist()]
    raw = raw.iloc[1:].reset_index(drop=True)
    human = raw.iloc[:, 17:].copy()
    human.insert(0, "subject_original_row", np.arange(1, len(human) + 1))

    rating_cols = [
        c for c in human.columns
        if isinstance(c, str) and any(c.startswith(f"{metric}_") for metric in RATING_METRICS)
    ]
    long_parts = []
    for col in rating_cols:
        metric, phrase = col.split("_", 1)
        part = human[["subject_original_row", "proficiency"]].copy()
        part["phrase"] = phrase
        part[metric] = pd.to_numeric(human[col], errors="coerce")
        long_parts.append(part)

    long = pd.concat(long_parts, ignore_index=True)
    long = long.groupby(["subject_original_row", "proficiency", "phrase"], as_index=False).agg(
        {metric: "first" for metric in RATING_METRICS}
    )
    long["rater_type"] = "Human"
    long["model_name"] = "Human"
    long["subject"] = long["subject_original_row"].astype(int)
    long["rater_id"] = long["subject"].apply(lambda x: f"H{x:03d}")
    long["proficiency"] = pd.to_numeric(long["proficiency"], errors="coerce").fillna(0).astype(int)
    return long[["rater_id", "subject", "phrase", "dispersion", "forward", "frequency", "backward", "proficiency", "rater_type", "model_name"]]


def build_llm_long(workbook: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Combine LLM-rating sheets into a common long format."""
    sheet_to_name = {
        "ChatGPT": "ChatGPT-4o",
        "LLaMA": "LLaMA-3.3-70B-Instruct",
        "DeepSeek": "DeepSeek-V3",
    }
    frames = []
    for sheet, model_name in sheet_to_name.items():
        df = workbook[sheet].copy()
        for col in ["dispersion", "forward", "frequency", "backward", "proficiency", "subject"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df["model_name"] = model_name
        df["rater_type"] = "LLM"
        slug = model_name.lower().replace(".", "").replace("-", "_").replace(" ", "_")
        df["run_index"] = df.groupby("model_name")["subject"].rank(method="dense").astype(int)
        df["rater_id"] = df["run_index"].apply(lambda i, slug=slug: f"{slug}_run_{i:03d}")
        frames.append(df[["rater_id", "subject", "phrase", "dispersion", "forward", "frequency", "backward", "proficiency", "rater_type", "model_name"]])
    return pd.concat(frames, ignore_index=True)


def clean_stimuli(stimuli: pd.DataFrame) -> pd.DataFrame:
    """Clean stimulus-level corpus and lexical features."""
    stimuli = stimuli.rename(columns={"Transparency score": "transparency_score"}).copy()
    keep = [
        "phrase", "word1", "word2", "frequency1", "dispersion1", "frequency2", "dispersion2",
        "frequency_coca_beforelog", "frequency_coca", "dispersion_coca", "forward_coca", "backward_coca",
        "length1", "length2", "OTAN1", "OTAN2", "PTAN1", "PTAN2", "transparency_score",
    ]
    stimuli = stimuli[keep].copy()
    for col in stimuli.columns:
        if col not in ["phrase", "word1", "word2"]:
            stimuli[col] = pd.to_numeric(stimuli[col], errors="coerce")

    stimuli["frequency_coca_z"] = zscore(stimuli["frequency_coca"])
    stimuli["dispersion_coca_z"] = -zscore(stimuli["dispersion_coca"])
    stimuli["forward_coca_z"] = zscore(stimuli["forward_coca"])
    stimuli["backward_coca_z"] = zscore(stimuli["backward_coca"])

    for col in ["forward_coca", "backward_coca"]:
        shifted = stimuli[col] - stimuli[col].min(skipna=True) + 1
        lam = -2
        boxcox = (shifted.pow(lam) - 1) / lam
        stimuli[f"{col}_boxcox_z"] = zscore(boxcox)
    return stimuli


def remove_constant_responders(ratings: pd.DataFrame, threshold: float = 0.8) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Remove raters who give the same value for more than threshold of all responses."""
    rows = []
    for rid, group in ratings.groupby("rater_id"):
        ratios = []
        for metric in RATING_METRICS:
            values = pd.to_numeric(group[metric], errors="coerce").dropna()
            ratios.append(float((values == values.iloc[0]).mean()) if len(values) else np.nan)
        rows.append({"rater_id": rid, "same_value_ratio": np.nanmean(ratios)})
    screen = pd.DataFrame(rows)
    remove_ids = set(screen.loc[screen["same_value_ratio"] > threshold, "rater_id"])
    ratings = ratings.copy()
    ratings["removed_constant_responder"] = ratings["rater_id"].isin(remove_ids)
    return ratings.loc[~ratings["removed_constant_responder"]].copy(), screen


def prepare_analysis_dataset(raw_workbook: str | Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build analysis-ready ratings, stimuli, and screening tables from the raw workbook."""
    wb = load_raw_workbook(raw_workbook)
    human = build_human_long(wb["intuition"])
    llm = build_llm_long(wb)
    ratings = pd.concat([human, llm], ignore_index=True)
    ratings["proficiency_label"] = ratings["proficiency"].map({0: "Human", 1: "ChatGPT", 2: "LLaMA", 3: "DeepSeek"}).fillna(ratings["model_name"])
    ratings, screen = remove_constant_responders(ratings)

    for metric in RATING_METRICS:
        ratings[f"{metric}_clean"] = ratings.groupby(["proficiency_label", "phrase"])[metric].transform(mark_outliers)
        ratings[f"{metric}_z"] = ratings.groupby("rater_id")[f"{metric}_clean"].transform(zscore)

    stimuli = clean_stimuli(wb["stimuli"])
    analysis = ratings.merge(stimuli, on="phrase", how="left", validate="many_to_one")

    for metric, corpus_col in CORPUS_MAP.items():
        analysis[f"{metric}_corpus_z"] = analysis[corpus_col]
        analysis[f"{metric}_quartile"] = analysis.groupby("proficiency_label")[f"{metric}_z"].transform(lambda s: ntile(s, 4))
        analysis[f"{metric}_corpus_quartile"] = analysis.groupby("proficiency_label")[corpus_col].transform(lambda s: ntile(s, 4))
    for metric, corpus_col in DIFF_CORPUS_MAP.items():
        analysis[f"{metric}_abs_error"] = (analysis[f"{metric}_z"] - analysis[corpus_col]).abs()
    return ratings, stimuli, analysis, screen


def export_pairwise_workbook(pairwise_workbook: str | Path, output_dir: str | Path) -> pd.DataFrame:
    """Export every sheet of the pairwise-comparison workbook to CSV."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    xls = pd.ExcelFile(pairwise_workbook)
    manifest = []
    for sheet in xls.sheet_names:
        df = pd.read_excel(pairwise_workbook, sheet_name=sheet)
        fname = f"{safe_filename(sheet)}.csv"
        df.to_csv(output_dir / fname, index=False)
        manifest.append({"sheet_name": sheet, "csv_file": fname, "n_rows": len(df), "n_columns": len(df.columns)})
    manifest_df = pd.DataFrame(manifest)
    manifest_df.to_csv(output_dir / "manifest.csv", index=False)
    return manifest_df
