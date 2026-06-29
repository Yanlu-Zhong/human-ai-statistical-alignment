# Reproducibility report

## Build summary

- Number of stimuli: 300
- Human raters after screening: 33
- LLM runs after screening: 90
- Total raters/runs after screening: 123
- Analysis rows: 36900
- Exported Appendix 4 sheets: 28
- Removed constant-response raters/runs: H007

## Verification commands run during package creation

```bash
PYTHONPATH=src python scripts/run_analysis.py --input data/processed/analysis_dataset.csv --out /tmp/hai_check
PYTHONPATH=src python scripts/run_modeling.py --input data/processed/analysis_dataset.csv --out results/modeling
```

## Generated outputs

- `data/processed/ratings_long_public.csv`
- `data/processed/analysis_dataset.csv`
- `data/processed/phrase_level_summary.csv`
- `results/tables/alignment_metrics.csv`
- `results/tables/distribution_stats.csv`
- `results/figures/*.png`
- `results/modeling/baseline_model_metrics.csv`
