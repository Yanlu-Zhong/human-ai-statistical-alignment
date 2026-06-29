# Human–AI Statistical Alignment in Multiword Expression Ratings

This repository provides a Python-based reproducibility pipeline for evaluating whether large language models approximate human statistical knowledge of English binomials. The project compares human and LLM ratings of four distributional dimensions of multiword expressions: **frequency**, **dispersion**, **forward association**, and **backward association**.

This public companion repository exposes the data-processing logic, evaluation metrics, baseline modeling workflow, visualizations, and reproducibility steps without uploading the original Qualtrics-style raw workbook that contains administrative response metadata.

## Research question

Can LLM-generated psycholinguistic ratings be evaluated as a proxy for human statistical metacognition? More specifically, do LLM ratings align with corpus-derived statistics and human ratings across frequency, contextual dispersion, and directional association strength?

## What this repository includes

- Human-grounded LLM evaluation
- Behavioral-data cleaning and anonymization
- Corpus-feature integration
- Statistical alignment metrics
- Error analysis through standardized absolute deviations
- Reproducible Python project structure
- Optional API-based LLM rating collection scripts
- Supplementary supervised baseline modeling

## Data included

This repository includes processed, anonymized data derived from the supplied appendix workbook:

```text
data/processed/stimuli.csv
data/processed/ratings_long_public.csv
data/processed/analysis_dataset.csv
data/processed/phrase_level_summary.csv
data/processed/alignment_metrics.csv
data/processed/distribution_stats.csv
data/appendix4_pairwise_results/*.csv
```

The original raw workbook is **not** included because it contains survey-platform metadata. A placeholder is provided in `data/raw/README.md` explaining how to reproduce the processed data from a local raw workbook.

## Key pipeline steps

1. Read the appendix workbook.
2. Remove Qualtrics/admin metadata columns.
3. Convert human ratings from wide to long format.
4. Merge human ratings with ChatGPT-4o, LLaMA-3.3-70B-Instruct, and DeepSeek-V3 ratings.
5. Remove constant-response raters using an >80% same-value criterion.
6. Apply 2.5-SD within-group outlier marking by phrase and rating dimension.
7. Standardize ratings within each human participant or LLM run.
8. Join corpus-derived COCA statistics and lexical controls.
9. Compute Pearson alignment correlations, quartile match rates, and standardized absolute errors.
10. Generate publication-ready tables and figures.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -e .

python scripts/run_analysis.py --input data/processed/analysis_dataset.csv --out results/recomputed
python scripts/run_modeling.py --input data/processed/analysis_dataset.csv --out results/modeling
```

To rebuild the processed data from a local raw appendix workbook:

```bash
python scripts/build_dataset.py \
  --raw-workbook data/raw/Appendix_3_raw_data.xlsx \
  --pairwise-workbook data/raw/Appendix_4_Complete_pairwise_comparison_results.xlsx \
  --out data/processed
```

## Optional LLM rating collection

The original appendix reports stateless API calls for ChatGPT-4o, LLaMA-3.3-70B-Instruct, and DeepSeek-V3. This repository includes a Python template for reproducing LLM ratings if you have API access:

```bash
cp .env.example .env
python scripts/collect_llm_ratings.py --phrases data/processed/stimuli.csv --dimension frequency --dry-run
```

The script is intentionally configured to avoid storing API keys in the repository.

## Repository structure

```text
human-ai-statistical-alignment/
  README.md
  pyproject.toml
  requirements.txt
  .env.example
  configs/
  data/
    processed/
    sample/
    appendix4_pairwise_results/
    raw/
  docs/
  prompts/
  results/
    figures/
    tables/
  scripts/
  src/hai_mwe_alignment/
  tests/
```

## Main outputs

- `results/tables/alignment_metrics.csv`: correlation, p-value, quartile match, and mean absolute standardized error by rater group and dimension.
- `results/tables/distribution_stats.csv`: skewness and kurtosis for standardized ratings and corpus statistics.
- `results/figures/correlation_by_group_metric.png`: alignment correlations across human and LLM groups.
- `results/figures/quartile_match_by_group_metric.png`: ordinal agreement with corpus-statistic quartiles.
- `results/figures/hexbin_*_alignment.png`: corpus-rating alignment plots.

## Citation

If you use this repository, cite the related paper:

Zhong, Y., Todd, S. J., Gries, S. T., & Brehm, L. (2025). *Metacognition of Frequency, Directional Association Strength, and Dispersion of MWEs in First and Second Language Speakers*. Studies in Second Language Acquisition. https://doi.org/10.1017/S0272263125101411

Related LLM-rating paper:

Zhong, Y., Todd, S. J., Xu, N., & Brehm, L. (2025). *Evaluating LLMs as proxies for humans in psycholinguistic ratings: A comparison of statistical knowledge*. Research Methods in Applied Linguistics, 4(3), 100274. https://doi.org/10.1016/j.rmal.2025.100274

## Privacy and public-release note

Before making this repository public, confirm that the data-sharing permissions, publisher policy, coauthor preferences, and IRB/consent conditions allow the processed data to be hosted on GitHub. The package intentionally excludes raw Qualtrics response metadata and includes only anonymized, analysis-ready data.
