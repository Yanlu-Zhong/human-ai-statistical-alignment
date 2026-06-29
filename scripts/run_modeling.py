#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from hai_mwe_alignment.modeling import evaluate_models


def main() -> None:
    parser = argparse.ArgumentParser(description="Run supplementary supervised baseline models.")
    parser.add_argument("--input", default="data/processed/analysis_dataset.csv")
    parser.add_argument("--out", default="results/modeling")
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(args.input)
    results = evaluate_models(data, out_dir=out)
    print(results.to_string(index=False))
    print(f"Wrote model results to {out}")


if __name__ == "__main__":
    main()
