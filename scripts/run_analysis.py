#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from hai_mwe_alignment.metrics import compute_alignment_metrics, compute_distribution_stats
from hai_mwe_alignment.plotting import plot_alignment_bars, plot_hexbin_alignment


def main() -> None:
    parser = argparse.ArgumentParser(description="Recompute analysis tables and figures from processed data.")
    parser.add_argument("--input", default="data/processed/analysis_dataset.csv")
    parser.add_argument("--out", default="results/recomputed")
    args = parser.parse_args()

    out = Path(args.out)
    table_dir = out / "tables"
    fig_dir = out / "figures"
    table_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    data = pd.read_csv(args.input)
    metrics = compute_alignment_metrics(data)
    dist = compute_distribution_stats(data)
    metrics.to_csv(table_dir / "alignment_metrics.csv", index=False)
    dist.to_csv(table_dir / "distribution_stats.csv", index=False)
    plot_alignment_bars(metrics, fig_dir)
    plot_hexbin_alignment(data, fig_dir)
    print(f"Wrote analysis outputs to {out}")


if __name__ == "__main__":
    main()
