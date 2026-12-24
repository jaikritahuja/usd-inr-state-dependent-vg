# Data

No data is included in this repository. Everything under `data/` except this
file is ignored by Git. All inputs come from public sources and are
downloaded by the scripts.

## Sources

| Source | Content | Used for |
|---|---|---|
| NSE Currency Derivatives bhavcopies (legacy nested ZIP archives; UDiFF format from 8 July 2024) | Daily USD/INR option and futures records: strike, expiry, open/high/low/close, settlement price, volume, open interest | Option prices, the futures forward, daily activity state variables |
| NSE holiday master (Currency Derivatives segment) | Trading holidays by year | Expected trading sessions |
| FBIL USD/INR reference rate, published through NSE | Daily reference rate with source timestamp | Spot returns and realised volatility (RV5, RV20, RV60) |
| RBI Weekly Statistical Supplement, "Ratios and Rates" table | 91-day Treasury bill primary yield | Domestic (India) discount rate |
| FRED series DGS3MO | 3-month US Treasury constant-maturity yield | Foreign rate in the version-1 and version-2 designs |

## Timing rules

- RBI yields are used only from the release date of the report that contains
  them.
- DGS3MO observations are treated as available on the next calendar day.
- Realised volatility is never calculated across a missing expected session,
  and state variables enter the model with a one-day lag.
- FBIL observations are accepted only if their timestamp falls on the trade
  date and no later than 17:00 IST.

## Directory layout produced by the scripts

```
data/
  raw/
    independent_complete/     NSE archives, FBIL, RBI WSS, FRED and holiday files, plus download_manifest.csv
    validated_v2/             FBIL responses re-downloaded for the version-2 build
  processed/
    independent_complete/     usdinr_option_calibration_2020_2024.csv, data dictionary, quality report
    daily_market_state.csv    version-1 daily state table (written by the state-variable analysis)
    validated_v2/             usdinr_option_panel_v2.csv, daily_market_state_v2.csv, dictionary, build manifest
    validated_v3/             usdinr_option_primary_liquid_otm_v3.csv, daily_market_state_v3.csv, build manifest
```

The version-1 analysis (notebooks 01 and 02, `run_state_variable_analysis.py`
and the version-2 build) also reads
`data/processed/independent_complete/main data final.csv`. This is the
version-1 analysis copy of the calibration dataset. No script in this
repository writes it.

Notebook `00_option_surface_exploration.ipynb` reads a contract-wise NSE
USD/INR options download saved as `data/raw/USDINR_OPTCUR*` (CSV or Excel).
