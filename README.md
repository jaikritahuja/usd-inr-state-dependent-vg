# State-dependent Variance Gamma clock for USD/INR options

[![Tests](https://github.com/jaikritahuja/usd-inr-state-dependent-vg/actions/workflows/tests.yml/badge.svg)](https://github.com/jaikritahuja/usd-inr-state-dependent-vg/actions/workflows/tests.yml)

Research carried out June to August 2026 at IIT Kharagpur; code released December 2026.

Research code for one question: **does lagged realised volatility improve the
business-time clock of the Variance Gamma (VG) model when pricing NSE USD/INR
options out of sample?**

The repository contains code only. No market data, intermediate files or
result tables are included; see [`data/README.md`](data/README.md) for the
inputs and how to obtain them.

## Model

**Standard VG (benchmark).** Prices are computed from the observed forward
under

```
S_T = F * exp(omega*T + X_T),   X_T = theta*G_T + sigma*W(G_T),   G_T ~ Gamma(shape=T/nu, scale=nu)
omega = log(1 - theta*nu - 0.5*sigma^2*nu) / nu
```

with domestic discount factor `D = exp(-r_d*T)`, so put-call parity is
`C - P = D*(F - K)`. The forward `F` is the same-date, same-expiry NSE USD/INR
futures close and `r_d` is the RBI 91-day Treasury bill yield converted to a
continuously compounded rate.

**Normalised SDC-VG-RV20.** The VG process runs for `tau_d = a_d*T_d` instead
of `T_d`, while discounting still uses calendar time `T_d`. Within each 60-date
rolling window W:

```
x_d = log(lag1_realised_volatility_20d)
z_d = (x_d - mean_W(x)) / population_std_W(x)
a_d(beta) = exp(beta*z_d - log(mean_W(exp(beta*z))))
```

The clock speeds average to one over the window, so `beta` changes only how
process time is distributed across dates. At `beta = 0` the model is exactly
Standard VG, which makes the two models nested. `beta` is bounded to
`[-2, 2]`.

## Method

- **Universe:** liquid out-of-the-money options (puts with `K < F`, calls with
  `K >= F`) matched to a same-expiry futures contract.
- **Rolling design:** for each test date, the model is calibrated on the 60
  preceding eligible dates, using 10 contracts per date selected to cover
  moneyness and maturity (600 contracts per window). Selection does not use
  model prices or errors.
- **Weights:** contract liquidity is `log1p(volume) + log1p(open_interest)`;
  weights are normalised within each date and every date gets equal total
  weight.
- **Calibration:** deterministic multistart SLSQP. Every SDC fit keeps the
  nested Standard VG solution as a candidate, so it is never worse in-sample.
- **Pricing:** Fourier-cosine (COS) expansion (`N = 8192`, `L = 10`), with a
  higher-order state-clock increment for SDC-VG. Both pricers are validated
  against an adaptive Carr-Madan integral, put-call parity and no-arbitrage
  bounds before calibration. Across 729 checks, the COS pricer agreed with
  the adaptive Carr-Madan integral to within a maximum absolute difference of
  1.53 × 10⁻⁶ rupees per dollar.
- **Evaluation:** each model prices every contract in the test-date universe;
  the daily metric is the liquidity-weighted RMSE of `model_price -
  market_price`.

## Key design decisions

- **Clock normalisation and nesting.** The clock speed `a_d` is divided by
  its mean over the 60 training dates, so it averages exactly one in every
  window. `beta` therefore moves process time between calm and volatile
  dates without changing the total VG horizon. At `beta = 0` every `a_d` equals one
  and the model is Standard VG. The SDC price is computed as
  `P_anchor(a=1) + [P_high(a) - P_high(a=1)]`, so at `a = 1` it reproduces
  the Standard VG price exactly, not just to within numerical error.
- **Standard VG candidate kept in every fit.** Each SDC calibration uses the
  same 600 contracts and weights as the Standard VG fit for that date. The
  saved Standard VG estimate, with `beta = 0`, is always included as a
  candidate, and the run stops if it does not reproduce the recorded
  Standard VG objective. The selected SDC estimate must be no worse than
  this candidate in-sample, so any out-of-sample difference comes from the
  state-dependent clock and not from a weaker optimisation.
- **Pricer validation before calibration.** Before any calibration, the
  runners price a fixed grid of calls and puts with the COS method and with
  an independent adaptive Carr-Madan integral. They also check convergence
  in the COS settings `N` and `L`, convergence to Garman-Kohlhagen as
  `nu -> 0`, put-call parity and no-arbitrage bounds. A run stops if any
  check fails, and the smallest COS setting that passes is used.

## Results

The evaluation covers **13,544 option prices on 243 out-of-sample dates**,
from September 2022 to March 2024.

![Daily liquidity-weighted RMSE of Standard VG and SDC-VG-RV20 over the 243 test dates](docs/figures/rmse_by_date.png)

*Daily liquidity-weighted RMSE for each model. Shaded bands are periods with
no eligible test dates. Produced by `scripts/plot_rmse_by_date.py` from the
SDC-VG-RV20 run's daily metrics.*

| Comparison | SDC-VG-RV20 vs Standard VG |
|---|---|
| Mean daily liquidity-weighted RMSE, all dates | **17.1% lower** |
| Dates with lower error for SDC-VG-RV20 | 136 of 243 |
| High-volatility group of test dates | 6.2% higher (worse) |
| Final quarter of the sample | Advantage reversed (lower error on 26.2% of dates) |

Block-bootstrap intervals for the mean loss difference were positive.
However, they condition on the fitted losses and do not repeat the rolling
estimation under the null hypothesis, so they are not a formal test of
superiority. The results are descriptive: the improvement is not uniform, and
it reverses in the high-volatility group and in the final quarter of the
sample.

## Repository layout

```
src/options_study/
  paths.py        PROJECT_ROOT, DATA_DIR, RESULTS_DIR
  data/           point-in-time panel construction (version 2 and version 3)
  models/         VG pricers, Standard VG v1-v3, SDC-VG-RV20, validation, run orchestration
  analysis/       state-variable analysis and market-coherence diagnostics
scripts/          command-line entry points, one per pipeline step
notebooks/        exploration and the version-1 benchmark (outputs stripped)
tests/            unit and numerical tests
```

## How to reproduce

Requires Python 3.11 or later.

```bash
python -m venv .venv
```

```bash
source .venv/bin/activate
```

```bash
pip install -e ".[download,notebooks,dev]"
```

```bash
pre-commit install
```

The package must be installed in editable mode: `options_study.paths`
locates the repository root from its own file location, and every script
reads from `data/` and writes to `results/` under that root.

Run the steps in order from the repository root. From step 4 onwards, each
step refuses to overwrite an existing output directory.

| Step | Command | Output |
|---|---|---|
| 1. Download sources and build the calibration dataset | `python scripts/independent_complete.py` | `data/processed/independent_complete/` |
| 2. Version-1 Standard VG benchmark | `notebooks/02_standard_vg_calibration.ipynb` | `results/standard_vg_final/` |
| 3. State-variable analysis | `python scripts/run_state_variable_analysis.py` | `results/state_variable_analysis/` |
| 4. Point-in-time version-2 panel | `python scripts/build_validated_panel_v2.py` | `data/processed/validated_v2/` |
| 5. Standard VG v2 (pilot, then `--full`) | `python scripts/run_standard_vg_v2.py` | `results/standard_vg_v2_*` |
| 6. Market-coherence diagnostics | `python scripts/run_market_coherence_audit_v2.py` | `results/market_coherence_audit_v2/` |
| 7. Forward-synchronised version-3 panel | `python scripts/build_validated_panel_v3.py` | `data/processed/validated_v3/` |
| 8. Standard VG v3 pilot | `python scripts/run_standard_vg_v3_pilot.py` | `results/standard_vg_v3_pilot/` |
| 9. Standard VG v3, 243 dates | `python scripts/run_standard_vg_v3.py` | `results/standard_vg_v3_full/` |
| 10. SDC-VG-RV20 pilot | `python scripts/run_sdc_vg_rv20_pilot.py` | `results/sdc_vg_rv20_pilot/` |
| 11. SDC-VG-RV20, 243 dates | `python scripts/run_sdc_vg_rv20_full.py` | `results/sdc_vg_rv20_full/` |

Steps 9 and 11 are long, checkpointed runs; restart them with `--resume`.
`--dry-run` checks inputs and the run plan without calibrating. Use
`--help` on any script for its options. `scripts/run_pipeline.py` is a
separate utility that standardises raw NSE bhavcopies and downloads the
latest daily file.

Run the tests with:

```bash
pytest
```

Twelve tests read the processed data or saved results produced by the steps
above. `tests/conftest.py` marks them `requires_data` and skips them
automatically when those files are missing, so a fresh clone runs the
remaining tests without any data. Run only the data-dependent tests with
`pytest -m requires_data`.

### Reproducibility notes

- **Hash checks.** Several runners refuse to start unless the input data,
  earlier results and the source files they depend on match recorded SHA-256
  hashes.
- **Documentation-only revision.** Before publication, docstrings, comments
  and notebook text were rewritten, and the scripts were changed to import
  `PROJECT_ROOT` from `options_study.paths` instead of computing it
  themselves. This changed the source-file hashes, so the hash constants for
  source files in the runners were updated. Apart from these documentation
  and import-path changes, the code is identical to the version that produced
  the reported results; this was checked by comparing the Python syntax trees
  of every module.
- **Consequences.** Hashes recorded inside result manifests written by the
  original runs refer to the earlier source files, so checks against those
  manifests fail if old results are reused. This affects resuming an old
  checkpointed run and the manifest check in `run_sdc_vg_rv20_pilot.py`.
  Fresh runs into empty result directories are unaffected.
- **Pilot pins.** Three source-file pins in `run_sdc_vg_rv20_pilot.py` (for
  `run_standard_vg_v3.py`, `standard_vg_v3_run.py` and
  `test_standard_vg_v3_runner.py`) had already stopped matching before this
  revision, because those files changed after the pilot was run. They were
  left as they were, so the SDC pilot is kept as a record of the run and does
  not run as is.

## Manuscript

A manuscript based on this work, with Dr Abhijeet Chandra, is in preparation.

## Licence

MIT; see [LICENSE](LICENSE).
