# Raw data folder

The original appendix workbook is not committed to this public reproducibility package because the Qualtrics-style sheet contains administrative response metadata such as IP/location/contact-related fields.

To reproduce the processed data from the original workbook, place the files here with these names:

```text
Appendix_3_raw_data.xlsx
Appendix_4_Complete_pairwise_comparison_results.xlsx
```

Then run:

```bash
python scripts/build_dataset.py   --raw-workbook data/raw/Appendix_3_raw_data.xlsx   --pairwise-workbook data/raw/Appendix_4_Complete_pairwise_comparison_results.xlsx   --out data/processed
```
