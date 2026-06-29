# Model evaluation protocol

## Evaluation dimensions

1. Frequency: perceived number of phrase occurrences.
2. Dispersion: perceived diversity of contexts in which the phrase appears.
3. Forward association: predictability of the final word from the first part.
4. Backward association: predictability of the first word from the second part.

## Core metrics

- Pearson correlation between standardized ratings and corpus-derived statistics.
- Quartile match rate between rating quartiles and corpus-statistic quartiles.
- Mean absolute standardized error between ratings and corpus statistics.
- Distributional comparison through skewness and kurtosis.

## Robustness checks

- Constant-response rater filtering.
- Within-group 2.5-SD outlier marking by phrase.
- Within-rater standardization to account for scale-use differences.
- Phrase-level aggregation for group-level comparison.

## Optional supervised baseline

This companion version includes supplementary baseline regression models that predict standardized ratings from corpus and lexical features. These models are not intended to replace the psycholinguistic analysis; they provide a predictive baseline for evaluating how corpus-derived features account for standardized human and LLM ratings.
