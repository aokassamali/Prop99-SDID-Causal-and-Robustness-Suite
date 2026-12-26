# California Proposition 99 and cigarette sales

How much did cigarette sales change after California passed Proposition 99? Two methods estimate a decline. **The size of the decline depends on how the analysis accounts for earlier trends.**

| Method | Estimated change in annual sales per person | Two-sided placebo p-value |
| --- | ---: | ---: |
| Synthetic control (SCM) | −19.51 packs | 0.0769 |
| Synthetic difference-in-differences (SDID) | −10.90 packs | 0.2564 |

The SDID estimate is **8.61 packs closer to zero**. Neither estimate passes the 5% threshold in the unfiltered two-sided placebo test.

[Main results](reports/tables/main_results.json) · [SCM plot](reports/figures/scm_path.png) · [SDID plot](reports/figures/sdid_path.png)

## What the estimates mean

The [smoking panel](configs/prop99.yaml) records annual cigarette sales in packs per person (`cigsale`). California is state 3. The analysis uses 1970–1988 as the baseline. The first full year after passage is 1989.

For each year from 1989 through 2000, the analysis estimates what California would have sold without the policy. It subtracts that estimate from recorded sales. The average of these annual differences is the estimated effect on California.

- **SCM** combines other states to match California's earlier sales. Each state gets a nonnegative weight. The weights sum to one.
- **SDID** also weights the earlier years. It adjusts for the gap that already existed between California and the comparison states.

SDID gives most of the time weight to 1986–1988. California had already started to diverge from the comparison states in those years.

## Placebo tests

**Other states.** The analysis applies the same intervention date to each of the 38 comparison states. It ranks California against those states by absolute effect size.

| Method | Rank out of 39 | One-sided p-value for a decline |
| --- | ---: | ---: |
| SCM | 3 | 0.0513 |
| SDID | 10 | 0.1538 |

The [results file](reports/tables/main_results.json) also shows what happens when the test excludes states with a poor fit before the policy.

**Earlier dates.** Eight tests use fictitious intervention dates and end before 1988. Both methods estimate some decline even before the policy. This limits how much of the later decline we can attribute to Proposition 99.

| Method | Mean placebo effect | Median placebo effect |
| --- | ---: | ---: |
| SCM | −4.44 | −4.00 |
| SDID | −3.02 | −2.13 |

## How sensitive are the results?

Removing one state at a time kept both estimates negative in every test. The analysis also removes groups of states with the largest weights.

| Change to the analysis | SCM range | SDID range |
| --- | ---: | ---: |
| Change the years in the comparison | −26.60 to −19.51 | −24.38 to −10.90 |
| Change the SDID penalties | — | −15.61 to −10.67 |

The baseline starts in 1970, 1975, or 1980. The comparison after the policy covers 1989–2000 or 1995–2000. The later period gives larger declines.

The largest state weight is 0.394 for SCM and 0.259 for SDID. The largest SDID time weight is 0.426. Changing the penalty on state weights affects SDID more than changing the penalty on time weights.

[Robustness summary](reports/tables/robustness_summary.json) · [Sensitivity plot](reports/figures/robustness_heatmap.png) · [Design decisions](docs/design_decisions.md)

## Run the analysis

Use Python 3.13 or later and uv. Run these commands from the project folder. The first script uses the data source in [prop99.yaml](configs/prop99.yaml).

```bash
uv sync
uv run python src/01_build_panel.py
uv run python src/02_scm_baseline.py
uv run python src/03_scm_placebos.py
uv run python src/04_sdid.py
uv run python src/05_sdid_placebos.py
uv run python src/06_robustness_suite.py
```

The first script writes the outcome matrix to `data/processed/Y.parquet` and records the [panel metadata](data/processed/meta.json). The remaining scripts write [tables](reports/tables/) and [figures](reports/figures/). See `reports/tables/robustness_grid.csv` for individual sensitivity tests after a run.

## Method references

- Abadie et al., *Synthetic Control Methods*
- Arkhangelsky et al., *Synthetic Difference-in-Differences*
