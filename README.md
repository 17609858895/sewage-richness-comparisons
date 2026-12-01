# Selecting reproducible richness comparisons in sewage resistome surveillance

Python 3.12 code for finite-depth richness prediction, grouped benchmarks, the comparison of reporting rules at equal coverage and validation using repeat sequencing runs. Predictors are anonymous count multiplicities. The analysis uses published count tables.

## Reproduce the analysis

Install the packages in requirements.txt. Download Supplementary Data 1 of [Munk et al.](https://doi.org/10.1038/s41467-022-34312-7) to source/41467_2022_34312_MOESM3_ESM.xlsx, or set MUNK_METADATA to its full path. The workbook SHA-256 is 98a24a916bddbcde80abc0bc97def94785c64024aec0eb4b93ef964c0bb220b2.

Run these commands in order. The first and third scripts retrieve the public [count archive](https://zenodo.org/records/14652833) and source metadata, and check the received file digests. The original processed release is described by [Martiny et al.](https://doi.org/10.1038/s41467-025-66070-7).

```shell
python -m pip install -r requirements.txt
python prepare_counts.py --cache source_cache
python run_benchmark.py
python replicate_challenge.py --cache source_cache
python rank_reproducibility.py --cache source_cache
python comparison_diagnostics.py --cache source_cache --iterations 1000
```

The decomposition is in comparison_diagnostics.py. The output comparison_components.csv contains point estimates and paired location-bootstrap limits, in proportions. Multiply by 100 for percentage points. Results at different reporting fractions are in comparison_coverage_components.csv. Intermediate data and results are written to data/ and results/. The repository distributes analysis code only.
