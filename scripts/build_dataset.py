#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from hai_mwe_alignment.data_processing import export_pairwise_workbook, prepare_analysis_dataset
from hai_mwe_alignment.metrics import aggregate_phrase_level, compute_alignment_metrics, compute_distribution_stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Build processed public data from appendix workbooks.")
    parser.add_argument("--raw-workbook", required=True, help="Path to Appendix_3_raw_data.xlsx")
    parser.add_argument("--pairwise-workbook", default=None, help="Optional path to Appendix 4 pairwise-comparison workbook")
    parser.add_argument("--out", default="data/processed", help="Output directory for processed CSV files")
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ratings, stimuli, analysis, screen = prepare_analysis_dataset(args.raw_workbook)
    metrics = compute_alignment_metrics(analysis)
    dist = compute_distribution_stats(analysis)
    phrase = aggregate_phrase_level(analysis).merge(stimuli, on="phrase", how="left")

    ratings.to_csv(out / "ratings_long_public.csv", index=False)
    stimuli.to_csv(out / "stimuli.csv", index=False)
    analysis.to_csv(out / "analysis_dataset.csv", index=False)
    phrase.to_csv(out / "phrase_level_summary.csv", index=False)
    metrics.to_csv(out / "alignment_metrics.csv", index=False)
    dist.to_csv(out / "distribution_stats.csv", index=False)
    screen.to_csv(out / "constant_responder_screen.csv", index=False)

    if args.pairwise_workbook:
        export_pairwise_workbook(args.pairwise_workbook, Path("data/appendix4_pairwise_results"))

    print(f"Wrote processed data to {out}")


if __name__ == "__main__":
    main()
