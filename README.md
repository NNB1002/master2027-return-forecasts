# Benchmarking Multi-Horizon Return Forecasts for Three Vietnamese Oil and Gas Stocks

[Download the complete replication package](https://github.com/NNB1002/master2027-return-forecasts/raw/refs/heads/main/MASTER2027_GitHub.zip) · [Browse the analysis code](CODE.md) · [Input schemas](INPUTS.md)

This repository accompanies the MASTER 2027 paper on GAS, PVD and PVS. The package contains anonymized analysis code, split manifests, model settings, audit logs and aggregate results. All comparisons use the same 14,871 forecast targets from January 2020 through August 2026. The supplementary analyses reuse an inspected evaluation period and are exploratory.

## Verify the reported results

Extract **MASTER2027_GitHub.zip**, open the directory containing verify_release.py and run the following command with Python 3.10 or later. No external Python packages or data downloads are needed for this check.

```sh
python3 verify_release.py
```

The script checks file integrity, split dates, target counts and reported comparisons, then reconstructs Table V. The archive preserves the folder structure needed to run the analysis. The files below are also displayed separately for inspection.

| Design | Splits | Checks |
| --- | --- | --- |
| Annual | [63 outer splits](annual_outer.csv) and [252 inner splits](annual_inner.csv) | [Annual replay](annual_replay.csv), [forecast audit](forecast_audit.json), [test log](forecast_checks.txt) |
| Quarterly | [243 outer splits with four model selections per split](quarterly_fits.csv) and [1,125 inner slices](quarterly_inner.csv) | [Refit audit and candidate grid](refit_audit.json), [test log](refit_checks.txt) |

## What changes with quarterly refitting?

Number of stock–horizon cells out of nine in which the adjusted interval for XGBoost minus Ridge squared loss lies above zero. Comparisons use matched refitting schedules for both models and 40-session blocks.

| Tree grid | Annual | Quarterly, January settings | Quarterly, renewed tuning |
| --- | ---: | ---: | ---: |
| Original | 7 | 7 | 7 |
| Expanded | 1 | 3 | 0 |

At PVS and 20 sessions, the first two years account for 96.3% of the cumulative annual expanded-grid XGBoost loss gap relative to Ridge. The result depends on the refitting rule. The eight-model confidence sets retain the zero-return forecast in all nine cells under both grids.

## Scope of replication

The archive README maps each table to the supporting files. The repository excludes third-party market histories, observation-level predictors, realized returns and individual forecasts. Full re-estimation and resampling require authorized access to the input snapshots described in [INPUTS.md](INPUTS.md). The public checks operate on aggregate results and logs. They cannot independently verify the raw series.

**Archive SHA-256**

```text
ec7784c9eb503cd5ed67c32fdf984847c2a0c551a1ca1e62ddf98e5fad1ebc7b
```
