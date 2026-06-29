# Data description

## Included public data

- `processed/stimuli.csv`: phrase-level corpus and lexical features.
- `processed/ratings_long_public.csv`: anonymized human and LLM ratings after constant-responder screening and outlier marking.
- `processed/analysis_dataset.csv`: analysis-ready table with standardized ratings, corpus features, quartile labels, and absolute-error metrics.
- `processed/phrase_level_summary.csv`: phrase-level mean ratings by rater group/model.
- `appendix4_pairwise_results/*.csv`: CSV exports of the complete pairwise comparison result workbook.
- `sample/*.csv`: small samples for quick inspection.

## Excluded data

The raw survey workbook is intentionally excluded because it contains administrative survey-platform metadata. Use the reproducible script in `scripts/build_dataset.py` to rebuild processed data locally.
