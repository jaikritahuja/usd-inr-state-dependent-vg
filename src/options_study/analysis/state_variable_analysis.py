"""Exploratory analysis of candidate state variables for the Standard VG benchmark.

The functions build a daily market-state table and summary statistics.
They do not calibrate models or modify the option-level dataset.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from pathlib import Path

if "MPLCONFIGDIR" not in os.environ:
    _mpl_config_dir = Path(os.environ.get("TMPDIR", "/tmp")) / "options_study_matplotlib"
    _mpl_config_dir.mkdir(parents=True, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(_mpl_config_dir)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ProgressCallback = Callable[[str], None] | None

SOURCE_DATA_PATH = Path("data/processed/independent_complete/main data final.csv")
DAILY_MARKET_STATE_PATH = Path("data/processed/daily_market_state.csv")
STATE_ANALYSIS_DIR = Path("results/state_variable_analysis")
STANDARD_VG_DIR = Path("results/standard_vg_final")
PARAMETER_RESULTS_PATH = STANDARD_VG_DIR / "standard_vg_parameter_results_2024.csv"
PRICING_RESULTS_PATH = STANDARD_VG_DIR / "standard_vg_pricing_results_2024.csv"
SUMMARY_PATH = STANDARD_VG_DIR / "standard_vg_summary_2024.txt"
RUN_CONFIG_PATH = STANDARD_VG_DIR / "standard_vg_run_config.json"

CANDIDATE_STATE_VARIABLES = [
    "lag1_spot_log_return",
    "lag1_absolute_spot_return",
    "lag1_realised_volatility_5d",
    "lag1_realised_volatility_20d",
    "lag1_realised_volatility_60d",
    "lag1_log_total_option_volume",
    "lag1_log_total_open_interest",
    "lag1_daily_change_open_interest",
]

DAILY_CONTEXT_COLUMNS = [
    "trade_date",
    "spot_usdinr",
    "india_rate",
    "us_rate",
    "forward_usdinr",
    "spot_log_return",
    "absolute_spot_return",
    "realised_volatility_5d",
    "realised_volatility_20d",
    "realised_volatility_60d",
    "daily_total_option_volume",
    "daily_total_open_interest",
    "daily_change_open_interest",
    "daily_number_of_traded_contracts",
    "sample_split",
]

FUTURE_OUTCOME_VARIABLES = [
    "next_day_absolute_spot_return",
    "next_day_realised_volatility_5d",
    "next_day_realised_volatility_20d",
    "next_day_realised_volatility_60d",
]

STANDARD_VG_PARAMETER_VARIABLES = [
    "sigma",
    "theta",
    "nu",
    "calibration_lwrmse",
    "test_lwrmse",
]

STANDARD_VG_DAILY_ERROR_VARIABLES = [
    "mean_pricing_error",
    "mean_absolute_error",
    "root_mean_squared_error",
    "liquidity_weighted_mean_error",
    "liquidity_weighted_mae",
    "liquidity_weighted_rmse",
]

ECONOMIC_CATEGORIES = {
    "lag1_spot_log_return": "spot direction",
    "lag1_absolute_spot_return": "spot movement magnitude",
    "lag1_realised_volatility_5d": "short-term volatility",
    "lag1_realised_volatility_20d": "monthly volatility",
    "lag1_realised_volatility_60d": "medium-term volatility",
    "lag1_log_total_option_volume": "trading activity",
    "lag1_log_total_open_interest": "market participation",
    "lag1_daily_change_open_interest": "position change",
}

REQUIRED_BENCHMARK_COLUMNS = [
    "test_date",
    "sigma",
    "theta",
    "nu",
    "calibration_lwrmse",
    "test_lwrmse",
    "success",
    "n_calibration_contracts",
    "n_test_contracts",
]

REQUIRED_PRICING_COLUMNS = [
    "trade_date",
    "settlement_price",
    "model_price",
    "liquidity_weight",
]

RUN_CONFIG_VALUES = {
    "model_name": "Standard Variance Gamma",
    "calibration_window_trading_dates": 60,
    "test_start": "2024-01-01",
    "test_end": "2024-03-28",
    "market_price_column": "settlement_price",
    "liquidity_weight_formula": "log(1 + volume) + log(1 + open_interest)",
    "calibration_sample_size": 300,
    "optimizer": "L-BFGS-B",
    "maxiter": 100,
    "numerical_method": "fixed Gauss-Legendre quadrature",
    "quadrature_points": 64,
    "integration_lower_bound": 1e-8,
    "integration_upper_bound": 100,
    "estimated_parameters": ["sigma", "theta", "nu"],
    "pricing_results_path": str(PRICING_RESULTS_PATH),
    "parameter_results_path": str(PARAMETER_RESULTS_PATH),
    "summary_path": str(SUMMARY_PATH),
}

REQUIRED_OUTPUT_CSVS = [
    STATE_ANALYSIS_DIR / "benchmark_verification.csv",
    STATE_ANALYSIS_DIR / "daily_variable_constancy_check.csv",
    STATE_ANALYSIS_DIR / "daily_variable_constancy_failures.csv",
    STATE_ANALYSIS_DIR / "data_quality_summary.csv",
    STATE_ANALYSIS_DIR / "descriptive_statistics.csv",
    STATE_ANALYSIS_DIR / "outlier_diagnostics.csv",
    STATE_ANALYSIS_DIR / "flagged_outlier_rows.csv",
    STATE_ANALYSIS_DIR / "pearson_correlation.csv",
    STATE_ANALYSIS_DIR / "spearman_correlation.csv",
    STATE_ANALYSIS_DIR / "correlation_observation_counts.csv",
    STATE_ANALYSIS_DIR / "high_correlation_pairs.csv",
    STATE_ANALYSIS_DIR / "autocorrelation_summary.csv",
    STATE_ANALYSIS_DIR / "descriptive_statistics_by_split.csv",
    STATE_ANALYSIS_DIR / "distribution_shift_by_split.csv",
    STATE_ANALYSIS_DIR / "state_vs_future_outcomes.csv",
    STATE_ANALYSIS_DIR / "daily_state_with_standard_vg_results.csv",
    STATE_ANALYSIS_DIR / "state_vs_standard_vg_parameters_and_errors.csv",
    STATE_ANALYSIS_DIR / "daily_standard_vg_pricing_error_summary.csv",
    STATE_ANALYSIS_DIR / "daily_state_with_standard_vg_error_summary.csv",
    STATE_ANALYSIS_DIR / "state_vs_standard_vg_daily_errors.csv",
    STATE_ANALYSIS_DIR / "candidate_variable_comparison.csv",
]


def resolve_project_root(start: Path | None = None) -> Path:
    """Locate the project root by searching for pyproject.toml and src/."""

    current = (start or Path.cwd()).resolve()
    if current.is_file():
        current = current.parent
    for candidate in [current, *current.parents]:
        if (candidate / "pyproject.toml").exists() and (
            candidate / "src" / "options_study"
        ).exists():
            return candidate
    raise FileNotFoundError("Could not locate the options-study project root.")


def run_full_analysis(
    project_root: Path | None = None,
    show_progress: bool = False,
) -> dict[str, object]:
    """Run the benchmark check, the daily-state construction, and the exploratory analysis."""

    root = resolve_project_root(project_root)

    def progress(message: str) -> None:
        if show_progress:
            print(message)

    results_dir = root / STATE_ANALYSIS_DIR
    plots_dir = results_dir / "plots"
    results_dir.mkdir(parents=True, exist_ok=True)

    benchmark_files = [
        root / PARAMETER_RESULTS_PATH,
        root / PRICING_RESULTS_PATH,
        root / SUMMARY_PATH,
    ]
    benchmark_hashes_before = {path: _sha256(path) for path in benchmark_files}

    progress("Stage 0: freezing and verifying the Standard VG benchmark.")
    config_created = write_standard_vg_run_config(root, progress)
    benchmark_verification = verify_standard_vg_benchmark(root, results_dir)

    progress("Stage 1: loading source data and constructing daily market state.")
    source = load_source_data(root / SOURCE_DATA_PATH)
    daily, constancy_check, constancy_failures = create_daily_market_state(
        source,
        root / DAILY_MARKET_STATE_PATH,
        results_dir,
        progress,
    )

    progress("Stage 2A-C: computing data quality, statistics, and outliers.")
    data_quality = calculate_data_quality(daily, CANDIDATE_STATE_VARIABLES)
    _write_csv(data_quality, results_dir / "data_quality_summary.csv")
    descriptive = calculate_descriptive_statistics(daily, CANDIDATE_STATE_VARIABLES)
    _write_csv(descriptive, results_dir / "descriptive_statistics.csv")
    outliers, flagged_rows = calculate_outlier_diagnostics(
        daily, CANDIDATE_STATE_VARIABLES
    )
    _write_csv(outliers, results_dir / "outlier_diagnostics.csv")
    _write_csv(flagged_rows, results_dir / "flagged_outlier_rows.csv")

    progress("Stage 2D-E: creating time-series and distribution plots.")
    create_time_series_plots(
        daily,
        CANDIDATE_STATE_VARIABLES,
        plots_dir / "time_series",
    )
    create_distribution_plots(
        daily,
        CANDIDATE_STATE_VARIABLES,
        plots_dir / "distributions",
    )

    progress("Stage 2F-G: computing correlations and autocorrelations.")
    pearson, spearman, counts, correlation_pairs = calculate_candidate_correlations(
        daily,
        CANDIDATE_STATE_VARIABLES,
    )
    pearson.to_csv(results_dir / "pearson_correlation.csv")
    spearman.to_csv(results_dir / "spearman_correlation.csv")
    counts.to_csv(results_dir / "correlation_observation_counts.csv")
    _write_csv(correlation_pairs, results_dir / "high_correlation_pairs.csv")
    create_correlation_heatmap(
        pearson,
        plots_dir / "pearson_correlation_heatmap.png",
        "Pearson correlation between candidate state variables",
    )
    create_correlation_heatmap(
        spearman,
        plots_dir / "spearman_correlation_heatmap.png",
        "Spearman correlation between candidate state variables",
    )

    autocorrelation = calculate_autocorrelations(
        daily,
        CANDIDATE_STATE_VARIABLES,
        lags=[1, 5, 20],
    )
    _write_csv(autocorrelation, results_dir / "autocorrelation_summary.csv")
    create_autocorrelation_plot(
        autocorrelation,
        plots_dir / "autocorrelation_summary.png",
    )

    progress("Stage 2H-I: comparing sample splits and future outcomes.")
    by_split, shift_by_split = calculate_split_statistics(
        daily,
        CANDIDATE_STATE_VARIABLES,
    )
    _write_csv(by_split, results_dir / "descriptive_statistics_by_split.csv")
    _write_csv(shift_by_split, results_dir / "distribution_shift_by_split.csv")

    state_vs_future = correlate_state_with_outcomes(
        daily,
        CANDIDATE_STATE_VARIABLES,
        FUTURE_OUTCOME_VARIABLES,
        "state_variable",
        "outcome_variable",
    )
    _write_csv(state_vs_future, results_dir / "state_vs_future_outcomes.csv")
    create_scatter_plots(
        daily,
        CANDIDATE_STATE_VARIABLES,
        [
            "next_day_absolute_spot_return",
            "next_day_realised_volatility_20d",
        ],
        plots_dir / "future_outcomes",
    )

    progress("Stage 2J-K: merging Standard VG benchmark results and errors.")
    state_with_params = merge_with_standard_vg_parameters(root, daily, results_dir)
    state_vs_parameters = correlate_state_with_outcomes(
        state_with_params,
        CANDIDATE_STATE_VARIABLES,
        STANDARD_VG_PARAMETER_VARIABLES,
        "state_variable",
        "benchmark_variable",
    )
    _write_csv(
        state_vs_parameters,
        results_dir / "state_vs_standard_vg_parameters_and_errors.csv",
    )

    daily_error_summary = aggregate_standard_vg_pricing_errors(root)
    _write_csv(
        daily_error_summary,
        results_dir / "daily_standard_vg_pricing_error_summary.csv",
    )
    state_with_errors = daily.merge(
        daily_error_summary,
        on="trade_date",
        how="inner",
    )
    _write_csv(
        state_with_errors,
        results_dir / "daily_state_with_standard_vg_error_summary.csv",
    )
    state_vs_errors = correlate_state_with_outcomes(
        state_with_errors,
        CANDIDATE_STATE_VARIABLES,
        STANDARD_VG_DAILY_ERROR_VARIABLES,
        "state_variable",
        "benchmark_error_variable",
    )
    _write_csv(state_vs_errors, results_dir / "state_vs_standard_vg_daily_errors.csv")

    combined_error_plot_data = state_with_params.merge(
        daily_error_summary,
        on="trade_date",
        how="left",
    )
    create_scatter_plots(
        combined_error_plot_data,
        CANDIDATE_STATE_VARIABLES,
        [
            "test_lwrmse",
            "liquidity_weighted_rmse",
            "liquidity_weighted_mean_error",
        ],
        plots_dir / "standard_vg_errors",
    )

    progress("Stage 2L-M: building comparison table and written summary.")
    comparison = build_candidate_variable_comparison(
        data_quality,
        descriptive,
        outliers,
        constancy_check,
        correlation_pairs,
        autocorrelation,
        state_vs_future,
        state_vs_parameters,
        state_vs_errors,
    )
    _write_csv(comparison, results_dir / "candidate_variable_comparison.csv")
    summary_path = results_dir / "state_variable_analysis_summary.md"
    write_research_summary(
        summary_path,
        daily,
        constancy_check,
        data_quality,
        descriptive,
        outliers,
        correlation_pairs,
        autocorrelation,
        state_vs_future,
        state_vs_parameters,
        state_vs_errors,
        comparison,
        benchmark_verification,
    )

    progress("Validating generated outputs.")
    validation = validate_generated_outputs(root)
    benchmark_hashes_after = {path: _sha256(path) for path in benchmark_files}
    validation["benchmark_files_unchanged"] = benchmark_hashes_before == benchmark_hashes_after

    if not all(bool(value) for value in validation.values()):
        failed = [key for key, value in validation.items() if not value]
        raise RuntimeError(f"Validation failed: {', '.join(failed)}")

    high_pairs = correlation_pairs[correlation_pairs["high_correlation_flag"]]
    outputs = {
        "project_root": str(root),
        "config_created": config_created,
        "daily_observations": int(len(daily)),
        "date_range": (
            _date_string(daily["trade_date"].min()),
            _date_string(daily["trade_date"].max()),
        ),
        "all_daily_variables_passed_constancy": bool(
            constancy_check["passes_constancy_check"].all()
        ),
        "variables_with_missing_values": data_quality.loc[
            data_quality["missing_observations"] > 0,
            "variable",
        ].tolist(),
        "strongest_pearson_pair": _strongest_pair(correlation_pairs, "pearson_correlation"),
        "strongest_spearman_pair": _strongest_pair(
            correlation_pairs,
            "spearman_correlation",
        ),
        "high_correlation_pairs": high_pairs[
            ["variable_1", "variable_2", "maximum_absolute_correlation"]
        ].to_dict("records"),
        "most_persistent_variables": _most_persistent_variables(autocorrelation),
        "summary_markdown_path": str(summary_path),
        "comparison_csv_path": str(results_dir / "candidate_variable_comparison.csv"),
        "daily_market_state_path": str(root / DAILY_MARKET_STATE_PATH),
        "results_directory": str(results_dir),
        "validation": validation,
    }
    progress("Stage 0, Stage 1, and Stage 2 completed.")
    return outputs


def write_standard_vg_run_config(
    project_root: Path,
    progress: ProgressCallback = None,
) -> bool:
    """Write the Standard VG run configuration if it does not exist."""

    config_path = project_root / RUN_CONFIG_PATH
    if config_path.exists():
        _progress(
            progress,
            f"WARNING: {config_path} already exists; leaving it unchanged.",
        )
        return False

    config_path.parent.mkdir(parents=True, exist_ok=True)
    config = dict(RUN_CONFIG_VALUES)
    config["generated_timestamp_utc"] = datetime.now(timezone.utc).isoformat()
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return True


def verify_standard_vg_benchmark(project_root: Path, results_dir: Path) -> pd.DataFrame:
    """Verify key benchmark counts and LWRMSE values from existing result files."""

    parameter_path = project_root / PARAMETER_RESULTS_PATH
    pricing_path = project_root / PRICING_RESULTS_PATH
    summary_path = project_root / SUMMARY_PATH
    _require_files([parameter_path, pricing_path, summary_path])

    parameters = pd.read_csv(parameter_path)
    pricing = pd.read_csv(pricing_path)
    _require_columns(parameters, REQUIRED_BENCHMARK_COLUMNS, parameter_path)
    _require_columns(pricing, ["trade_date"], pricing_path)
    _ = summary_path.read_text(encoding="utf-8")

    success = _to_bool_series(parameters["success"])
    test_lwrmse = pd.to_numeric(parameters["test_lwrmse"], errors="coerce")
    verification = pd.DataFrame(
        [
            {
                "parameter_result_row_count": int(len(parameters)),
                "pricing_result_row_count": int(len(pricing)),
                "successful_calibrations": int((success == True).sum()),
                "failed_calibrations": int((success == False).sum()),
                "mean_test_lwrmse": float(test_lwrmse.mean()),
                "median_test_lwrmse": float(test_lwrmse.median()),
                "minimum_test_lwrmse": float(test_lwrmse.min()),
                "maximum_test_lwrmse": float(test_lwrmse.max()),
            }
        ]
    )
    _write_csv(verification, results_dir / "benchmark_verification.csv")
    return verification


def load_source_data(source_path: Path) -> pd.DataFrame:
    """Load the option-level source dataset and parse the trade date."""

    _require_files([source_path])
    source = pd.read_csv(source_path)
    _require_columns(source, ["trade_date", *CANDIDATE_STATE_VARIABLES], source_path)
    source = source.copy()
    source["trade_date"] = _parse_date_column(source["trade_date"], "trade_date")
    return source


def create_daily_market_state(
    source: pd.DataFrame,
    output_path: Path,
    results_dir: Path,
    progress: ProgressCallback = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Reduce option-level rows to one daily market-state row after constancy checks."""

    source = source.copy()
    source["trade_date"] = _parse_date_column(source["trade_date"], "trade_date")
    _require_columns(
        source,
        [
            "absolute_spot_return",
            "realised_volatility_5d",
            "realised_volatility_20d",
            "realised_volatility_60d",
        ],
        output_path,
    )
    variables_to_check = _unique_existing_columns(
        source,
        ["trade_date", *DAILY_CONTEXT_COLUMNS, *CANDIDATE_STATE_VARIABLES],
    )
    constancy_check, constancy_failures = calculate_daily_constancy(
        source,
        variables_to_check,
    )
    _write_csv(constancy_check, results_dir / "daily_variable_constancy_check.csv")
    _write_csv(
        constancy_failures,
        results_dir / "daily_variable_constancy_failures.csv",
    )

    if not constancy_failures.empty:
        _progress(
            progress,
            "WARNING: at least one daily variable is inconsistent within a trade date. "
            "See daily_variable_constancy_failures.csv.",
        )
        failed_variables = set(constancy_failures["variable"].dropna())
        required_failures = failed_variables.intersection(
            set(CANDIDATE_STATE_VARIABLES + ["trade_date"])
        )
        if required_failures:
            names = ", ".join(sorted(required_failures))
            raise ValueError(f"Required daily variables failed constancy checks: {names}")
        _progress(
            progress,
            "WARNING: optional non-constant daily context variable(s) will be excluded "
            "from daily_market_state.csv: "
            + ", ".join(sorted(failed_variables)),
        )
    else:
        failed_variables = set()

    columns_to_keep = _unique_existing_columns(
        source,
        ["trade_date", *DAILY_CONTEXT_COLUMNS, *CANDIDATE_STATE_VARIABLES],
    )
    columns_to_keep = [
        column
        for column in columns_to_keep
        if column == "trade_date" or column not in failed_variables
    ]
    daily = (
        source.sort_values("trade_date", kind="mergesort")[columns_to_keep]
        .drop_duplicates(subset=["trade_date"], keep="first")
        .sort_values("trade_date", kind="mergesort")
        .reset_index(drop=True)
    )

    daily["next_day_absolute_spot_return"] = daily["absolute_spot_return"].shift(-1)
    daily["next_day_realised_volatility_5d"] = daily[
        "realised_volatility_5d"
    ].shift(-1)
    daily["next_day_realised_volatility_20d"] = daily[
        "realised_volatility_20d"
    ].shift(-1)
    daily["next_day_realised_volatility_60d"] = daily[
        "realised_volatility_60d"
    ].shift(-1)

    original_unique_dates = int(source["trade_date"].nunique(dropna=True))
    if not daily["trade_date"].is_unique:
        raise ValueError("daily_market_state.csv would contain duplicate trade_date rows.")
    if not daily["trade_date"].is_monotonic_increasing:
        raise ValueError("daily_market_state.csv is not sorted by trade_date.")
    if len(daily) != original_unique_dates:
        raise ValueError(
            "Daily row count does not match the original number of unique trade dates."
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    _write_csv(daily, output_path)
    _progress(
        progress,
        "Created daily_market_state.csv with "
        f"{len(daily)} observations from {_date_string(daily['trade_date'].min())} "
        f"to {_date_string(daily['trade_date'].max())}.",
    )
    return daily, constancy_check, constancy_failures


def calculate_daily_constancy(
    source: pd.DataFrame,
    variables: Sequence[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Check that each candidate daily variable has at most one value per date."""

    records: list[dict[str, object]] = []
    failure_records: list[dict[str, object]] = []
    grouped = source.groupby("trade_date", sort=True, dropna=False)

    for variable in variables:
        unique_counts = grouped[variable].nunique(dropna=True)
        max_unique = int(unique_counts.max()) if len(unique_counts) else 0
        passes = max_unique <= 1
        records.append(
            {
                "variable": variable,
                "maximum_unique_values_within_date": max_unique,
                "passes_constancy_check": bool(passes),
            }
        )
        if passes:
            continue
        for trade_date, count in unique_counts[unique_counts > 1].items():
            values = source.loc[source["trade_date"] == trade_date, variable].dropna()
            sample_values = values.astype(str).drop_duplicates().head(10).tolist()
            failure_records.append(
                {
                    "variable": variable,
                    "trade_date": _date_string(trade_date),
                    "unique_non_null_values": int(count),
                    "sample_values": "; ".join(sample_values),
                }
            )

    check = pd.DataFrame(records)
    failures = pd.DataFrame(
        failure_records,
        columns=[
            "variable",
            "trade_date",
            "unique_non_null_values",
            "sample_values",
        ],
    )
    return check, failures


def calculate_data_quality(
    daily: pd.DataFrame,
    variables: Sequence[str],
) -> pd.DataFrame:
    """Calculate missingness, infinite values, and simple value counts."""

    records: list[dict[str, object]] = []
    total = len(daily)
    for variable in variables:
        series = _numeric_series(daily, variable)
        missing = int(series.isna().sum())
        records.append(
            {
                "variable": variable,
                "total_observations": int(total),
                "non_missing_observations": int(series.notna().sum()),
                "missing_observations": missing,
                "missing_percentage": _percentage(missing, total),
                "positive_infinity_count": int(np.isposinf(series).sum()),
                "negative_infinity_count": int(np.isneginf(series).sum()),
                "zero_count": int((series == 0).sum()),
                "negative_count": int((series < 0).sum()),
                "number_of_unique_values": int(series.nunique(dropna=True)),
            }
        )
    return pd.DataFrame(records)


def calculate_descriptive_statistics(
    daily: pd.DataFrame,
    variables: Sequence[str],
) -> pd.DataFrame:
    """Calculate descriptive statistics using finite observations only."""

    records: list[dict[str, object]] = []
    for variable in variables:
        series = _finite_numeric_series(daily, variable).dropna()
        record: dict[str, object] = {"variable": variable, "count": int(series.count())}
        if series.empty:
            record.update(
                {
                    "mean": np.nan,
                    "median": np.nan,
                    "standard_deviation": np.nan,
                    "minimum": np.nan,
                    "percentile_1": np.nan,
                    "percentile_5": np.nan,
                    "percentile_25": np.nan,
                    "percentile_75": np.nan,
                    "percentile_95": np.nan,
                    "percentile_99": np.nan,
                    "maximum": np.nan,
                    "skewness": np.nan,
                    "excess_kurtosis": np.nan,
                }
            )
        else:
            quantiles = series.quantile([0.01, 0.05, 0.25, 0.75, 0.95, 0.99])
            record.update(
                {
                    "mean": float(series.mean()),
                    "median": float(series.median()),
                    "standard_deviation": float(series.std(ddof=1)),
                    "minimum": float(series.min()),
                    "percentile_1": float(quantiles.loc[0.01]),
                    "percentile_5": float(quantiles.loc[0.05]),
                    "percentile_25": float(quantiles.loc[0.25]),
                    "percentile_75": float(quantiles.loc[0.75]),
                    "percentile_95": float(quantiles.loc[0.95]),
                    "percentile_99": float(quantiles.loc[0.99]),
                    "maximum": float(series.max()),
                    "skewness": float(series.skew()),
                    "excess_kurtosis": float(series.kurt()),
                }
            )
        records.append(record)
    return pd.DataFrame(records)


def calculate_outlier_diagnostics(
    daily: pd.DataFrame,
    variables: Sequence[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Flag possible outliers with the IQR rule without removing them."""

    records: list[dict[str, object]] = []
    flagged_records: list[dict[str, object]] = []

    for variable in variables:
        series = _finite_numeric_series(daily, variable)
        finite = series.dropna()
        if finite.empty:
            q1 = q3 = iqr = lower = upper = np.nan
            below = above = total_flagged = 0
            denominator = 0
            flagged_mask = pd.Series(False, index=daily.index)
        else:
            q1 = float(finite.quantile(0.25))
            q3 = float(finite.quantile(0.75))
            iqr = q3 - q1
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr
            valid = series.notna()
            below_mask = valid & (series < lower)
            above_mask = valid & (series > upper)
            flagged_mask = below_mask | above_mask
            below = int(below_mask.sum())
            above = int(above_mask.sum())
            total_flagged = int(flagged_mask.sum())
            denominator = int(valid.sum())

        records.append(
            {
                "variable": variable,
                "Q1": q1,
                "Q3": q3,
                "IQR": iqr,
                "lower_fence": lower,
                "upper_fence": upper,
                "number_below_lower_fence": below,
                "number_above_upper_fence": above,
                "total_flagged_observations": total_flagged,
                "flagged_percentage": _percentage(total_flagged, denominator),
            }
        )

        if finite.empty:
            continue
        for _, row in daily.loc[flagged_mask].iterrows():
            flagged_record = {
                "trade_date": row["trade_date"],
                "flagged_variable": variable,
                "flagged_value": row[variable],
                "lower_fence": lower,
                "upper_fence": upper,
            }
            for candidate in variables:
                flagged_record[candidate] = row.get(candidate, np.nan)
            flagged_records.append(flagged_record)

    flagged_columns = [
        "trade_date",
        "flagged_variable",
        "flagged_value",
        "lower_fence",
        "upper_fence",
        *variables,
    ]
    return pd.DataFrame(records), pd.DataFrame(flagged_records, columns=flagged_columns)


def create_time_series_plots(
    daily: pd.DataFrame,
    variables: Sequence[str],
    output_dir: Path,
) -> None:
    """Create one time-series PNG for each candidate state variable."""

    output_dir.mkdir(parents=True, exist_ok=True)
    for variable in variables:
        fig, ax = plt.subplots(figsize=(10, 4.5))
        ax.plot(daily["trade_date"], _numeric_series(daily, variable), linewidth=1.3)
        ax.set_title(f"{variable} over time")
        ax.set_xlabel("Trade date")
        ax.set_ylabel(variable)
        ax.grid(True, alpha=0.35)
        fig.autofmt_xdate()
        fig.tight_layout()
        fig.savefig(output_dir / f"{_safe_filename(variable)}.png", dpi=150)
        plt.close(fig)


def create_distribution_plots(
    daily: pd.DataFrame,
    variables: Sequence[str],
    output_dir: Path,
) -> None:
    """Create histogram and horizontal boxplot PNGs for each variable."""

    output_dir.mkdir(parents=True, exist_ok=True)
    for variable in variables:
        series = _finite_numeric_series(daily, variable).dropna()

        fig, ax = plt.subplots(figsize=(7, 4.5))
        if series.empty:
            ax.text(0.5, 0.5, "No finite observations", ha="center", va="center")
        else:
            ax.hist(series, bins=30, color="#4C78A8", edgecolor="white")
        ax.set_title(f"Histogram of {variable}")
        ax.set_xlabel(variable)
        ax.set_ylabel("Frequency")
        ax.grid(True, alpha=0.25)
        fig.tight_layout()
        fig.savefig(output_dir / f"{_safe_filename(variable)}_histogram.png", dpi=150)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(7, 2.6))
        if series.empty:
            ax.text(0.5, 0.5, "No finite observations", ha="center", va="center")
        else:
            ax.boxplot(series, vert=False, patch_artist=True)
        ax.set_title(f"Boxplot of {variable}")
        ax.set_xlabel(variable)
        ax.grid(True, axis="x", alpha=0.25)
        fig.tight_layout()
        fig.savefig(output_dir / f"{_safe_filename(variable)}_boxplot.png", dpi=150)
        plt.close(fig)


def calculate_candidate_correlations(
    daily: pd.DataFrame,
    variables: Sequence[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Calculate Pearson, Spearman, observation counts, and pair flags."""

    numeric = _finite_numeric_frame(daily, variables)
    pearson = numeric.corr(method="pearson")
    spearman = numeric.corr(method="spearman")
    counts = pd.DataFrame(index=variables, columns=variables, dtype=int)
    records: list[dict[str, object]] = []

    for variable_1 in variables:
        for variable_2 in variables:
            counts.loc[variable_1, variable_2] = int(
                (numeric[variable_1].notna() & numeric[variable_2].notna()).sum()
            )

    for i, variable_1 in enumerate(variables):
        for variable_2 in variables[i + 1 :]:
            pearson_value = _float_or_nan(pearson.loc[variable_1, variable_2])
            spearman_value = _float_or_nan(spearman.loc[variable_1, variable_2])
            max_abs = _max_abs([pearson_value, spearman_value])
            records.append(
                {
                    "variable_1": variable_1,
                    "variable_2": variable_2,
                    "pearson_correlation": pearson_value,
                    "spearman_correlation": spearman_value,
                    "maximum_absolute_correlation": max_abs,
                    "observation_count": int(counts.loc[variable_1, variable_2]),
                    "high_correlation_flag": bool(
                        pd.notna(max_abs) and max_abs >= 0.80
                    ),
                }
            )

    return pearson, spearman, counts, pd.DataFrame(records)


def create_correlation_heatmap(
    correlation: pd.DataFrame,
    output_path: Path,
    title: str,
) -> None:
    """Create a labelled matplotlib heatmap with a fixed -1 to 1 scale."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    labels = list(correlation.index)
    fig_width = max(9, 0.95 * len(labels) + 4)
    fig, ax = plt.subplots(figsize=(fig_width, fig_width * 0.78))
    image = ax.imshow(correlation.to_numpy(dtype=float), vmin=-1, vmax=1, cmap="coolwarm")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    ax.set_title(title)
    for row_index, row_label in enumerate(labels):
        for col_index, col_label in enumerate(labels):
            value = correlation.loc[row_label, col_label]
            text = "NA" if pd.isna(value) else f"{value:.2f}"
            ax.text(col_index, row_index, text, ha="center", va="center", fontsize=8)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def calculate_autocorrelations(
    daily: pd.DataFrame,
    variables: Sequence[str],
    lags: Sequence[int],
) -> pd.DataFrame:
    """Calculate autocorrelation at selected lags for each state variable."""

    records: list[dict[str, object]] = []
    for variable in variables:
        series = _finite_numeric_series(daily, variable)
        for lag in lags:
            shifted = series.shift(lag)
            mask = series.notna() & shifted.notna()
            count = int(mask.sum())
            if count < 2 or series.loc[mask].nunique() < 2 or shifted.loc[mask].nunique() < 2:
                autocorrelation = np.nan
            else:
                autocorrelation = float(series.loc[mask].corr(shifted.loc[mask]))
            records.append(
                {
                    "variable": variable,
                    "lag": int(lag),
                    "autocorrelation": autocorrelation,
                    "observation_count": count,
                }
            )
    return pd.DataFrame(records)


def create_autocorrelation_plot(autocorrelation: pd.DataFrame, output_path: Path) -> None:
    """Create a grouped bar chart of lag 1, lag 5, and lag 20 autocorrelations."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    variables = list(dict.fromkeys(autocorrelation["variable"].tolist()))
    lags = sorted(autocorrelation["lag"].dropna().unique().tolist())
    x_positions = np.arange(len(variables))
    width = 0.22
    fig, ax = plt.subplots(figsize=(12, 5.5))
    for index, lag in enumerate(lags):
        values = []
        for variable in variables:
            match = autocorrelation[
                (autocorrelation["variable"] == variable)
                & (autocorrelation["lag"] == lag)
            ]
            values.append(float(match["autocorrelation"].iloc[0]) if not match.empty else np.nan)
        offset = (index - (len(lags) - 1) / 2) * width
        ax.bar(x_positions + offset, values, width=width, label=f"Lag {lag}")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_ylim(-1, 1)
    ax.set_xticks(x_positions)
    ax.set_xticklabels(variables, rotation=45, ha="right")
    ax.set_ylabel("Autocorrelation")
    ax.set_title("Autocorrelation of candidate state variables")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def calculate_split_statistics(
    daily: pd.DataFrame,
    variables: Sequence[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Calculate descriptive statistics by train, validation, and test split."""

    split_columns = [
        "variable",
        "sample_split",
        "count",
        "mean",
        "median",
        "standard_deviation",
        "minimum",
        "maximum",
    ]
    shift_columns = [
        "variable",
        "comparison_split",
        "train_mean",
        "comparison_mean",
        "mean_percentage_change_from_train",
        "train_standard_deviation",
        "comparison_standard_deviation",
        "standard_deviation_percentage_change_from_train",
    ]
    if "sample_split" not in daily.columns:
        return pd.DataFrame(columns=split_columns), pd.DataFrame(columns=shift_columns)

    observed_splits = [value for value in ["train", "validation", "test"] if value in set(daily["sample_split"].dropna())]
    other_splits = sorted(
        split
        for split in daily["sample_split"].dropna().unique().tolist()
        if split not in observed_splits
    )
    splits = observed_splits + other_splits
    records: list[dict[str, object]] = []

    for variable in variables:
        for split in splits:
            subset = daily.loc[daily["sample_split"] == split]
            series = _finite_numeric_series(subset, variable).dropna()
            records.append(
                {
                    "variable": variable,
                    "sample_split": split,
                    "count": int(series.count()),
                    "mean": float(series.mean()) if not series.empty else np.nan,
                    "median": float(series.median()) if not series.empty else np.nan,
                    "standard_deviation": float(series.std(ddof=1))
                    if len(series) >= 2
                    else np.nan,
                    "minimum": float(series.min()) if not series.empty else np.nan,
                    "maximum": float(series.max()) if not series.empty else np.nan,
                }
            )

    by_split = pd.DataFrame(records, columns=split_columns)
    shift_records: list[dict[str, object]] = []
    for variable in variables:
        train_row = by_split[
            (by_split["variable"] == variable) & (by_split["sample_split"] == "train")
        ]
        if train_row.empty:
            continue
        train_mean = _float_or_nan(train_row["mean"].iloc[0])
        train_std = _float_or_nan(train_row["standard_deviation"].iloc[0])
        for split in ["validation", "test"]:
            comparison_row = by_split[
                (by_split["variable"] == variable)
                & (by_split["sample_split"] == split)
            ]
            if comparison_row.empty:
                continue
            comparison_mean = _float_or_nan(comparison_row["mean"].iloc[0])
            comparison_std = _float_or_nan(
                comparison_row["standard_deviation"].iloc[0]
            )
            shift_records.append(
                {
                    "variable": variable,
                    "comparison_split": split,
                    "train_mean": train_mean,
                    "comparison_mean": comparison_mean,
                    "mean_percentage_change_from_train": _percentage_change(
                        comparison_mean,
                        train_mean,
                    ),
                    "train_standard_deviation": train_std,
                    "comparison_standard_deviation": comparison_std,
                    "standard_deviation_percentage_change_from_train": _percentage_change(
                        comparison_std,
                        train_std,
                    ),
                }
            )
    return by_split, pd.DataFrame(shift_records, columns=shift_columns)


def correlate_state_with_outcomes(
    data: pd.DataFrame,
    state_variables: Sequence[str],
    outcome_variables: Sequence[str],
    state_column_name: str,
    outcome_column_name: str,
) -> pd.DataFrame:
    """Calculate Pearson and Spearman correlations for state/outcome pairs."""

    records: list[dict[str, object]] = []
    for state_variable in state_variables:
        for outcome_variable in outcome_variables:
            if state_variable not in data.columns or outcome_variable not in data.columns:
                pearson = spearman = np.nan
                count = 0
            else:
                pearson, spearman, count = _pairwise_correlations(
                    data[state_variable],
                    data[outcome_variable],
                )
            records.append(
                {
                    state_column_name: state_variable,
                    outcome_column_name: outcome_variable,
                    "pearson_correlation": pearson,
                    "spearman_correlation": spearman,
                    "observation_count": int(count),
                }
            )
    return pd.DataFrame(records)


def create_scatter_plots(
    data: pd.DataFrame,
    state_variables: Sequence[str],
    outcome_variables: Sequence[str],
    output_dir: Path,
) -> None:
    """Create one scatter plot per state/outcome relationship."""

    output_dir.mkdir(parents=True, exist_ok=True)
    for state_variable in state_variables:
        for outcome_variable in outcome_variables:
            fig, ax = plt.subplots(figsize=(6.5, 4.8))
            if state_variable in data.columns and outcome_variable in data.columns:
                x = _finite_numeric_series(data, state_variable)
                y = _finite_numeric_series(data, outcome_variable)
                mask = x.notna() & y.notna()
                if mask.any():
                    ax.scatter(x.loc[mask], y.loc[mask], s=24, alpha=0.72)
                else:
                    ax.text(0.5, 0.5, "No finite paired observations", ha="center", va="center")
            else:
                ax.text(0.5, 0.5, "Missing column", ha="center", va="center")
            ax.set_title(f"{state_variable} vs {outcome_variable}")
            ax.set_xlabel(state_variable)
            ax.set_ylabel(outcome_variable)
            ax.grid(True, alpha=0.25)
            fig.tight_layout()
            fig.savefig(
                output_dir
                / f"{_safe_filename(state_variable)}_vs_{_safe_filename(outcome_variable)}.png",
                dpi=150,
            )
            plt.close(fig)


def merge_with_standard_vg_parameters(
    project_root: Path,
    daily: pd.DataFrame,
    results_dir: Path,
) -> pd.DataFrame:
    """Merge daily state rows with completed Standard VG parameter results."""

    path = project_root / PARAMETER_RESULTS_PATH
    parameters = pd.read_csv(path)
    _require_columns(parameters, REQUIRED_BENCHMARK_COLUMNS, path)
    parameters = parameters[
        [
            "test_date",
            "sigma",
            "theta",
            "nu",
            "calibration_lwrmse",
            "test_lwrmse",
            "success",
            "n_calibration_contracts",
            "n_test_contracts",
        ]
    ].copy()
    parameters["test_date"] = _parse_date_column(parameters["test_date"], "test_date")
    merged = daily.merge(
        parameters,
        left_on="trade_date",
        right_on="test_date",
        how="inner",
    )
    _write_csv(merged, results_dir / "daily_state_with_standard_vg_results.csv")
    return merged


def aggregate_standard_vg_pricing_errors(project_root: Path) -> pd.DataFrame:
    """Aggregate contract-level Standard VG pricing errors to daily metrics."""

    path = project_root / PRICING_RESULTS_PATH
    pricing = pd.read_csv(path)
    _require_columns(pricing, REQUIRED_PRICING_COLUMNS, path)
    pricing = pricing.copy()
    pricing["trade_date"] = _parse_date_column(pricing["trade_date"], "trade_date")
    pricing["settlement_price"] = pd.to_numeric(
        pricing["settlement_price"],
        errors="coerce",
    )
    pricing["model_price"] = pd.to_numeric(pricing["model_price"], errors="coerce")
    pricing["liquidity_weight"] = pd.to_numeric(
        pricing["liquidity_weight"],
        errors="coerce",
    )
    pricing["pricing_error"] = pricing["settlement_price"] - pricing["model_price"]
    pricing["absolute_error"] = pricing["pricing_error"].abs()
    pricing["squared_error"] = pricing["pricing_error"] ** 2

    records: list[dict[str, object]] = []
    for trade_date, group in pricing.groupby("trade_date", sort=True):
        error = _finite_series(group["pricing_error"])
        abs_error = _finite_series(group["absolute_error"])
        squared_error = _finite_series(group["squared_error"])
        market = _finite_series(group["settlement_price"])
        model = _finite_series(group["model_price"])
        weights = _finite_series(group["liquidity_weight"])
        valid_weight_mask = (
            group["pricing_error"].replace([np.inf, -np.inf], np.nan).notna()
            & weights.notna()
            & (weights > 0)
        )
        valid_weights = weights.loc[valid_weight_mask]
        valid_errors = error.loc[valid_weight_mask]
        valid_abs_errors = abs_error.loc[valid_weight_mask]
        valid_squared_errors = squared_error.loc[valid_weight_mask]
        weight_sum = float(valid_weights.sum()) if not valid_weights.empty else 0.0

        if weight_sum > 0:
            weighted_mean_error = float((valid_weights * valid_errors).sum() / weight_sum)
            weighted_mae = float((valid_weights * valid_abs_errors).sum() / weight_sum)
            weighted_rmse = float(
                math.sqrt((valid_weights * valid_squared_errors).sum() / weight_sum)
            )
        else:
            weighted_mean_error = weighted_mae = weighted_rmse = np.nan

        records.append(
            {
                "trade_date": trade_date,
                "number_of_contracts": int(len(group)),
                "mean_market_price": float(market.mean()) if not market.empty else np.nan,
                "mean_model_price": float(model.mean()) if not model.empty else np.nan,
                "mean_pricing_error": float(error.mean()) if not error.empty else np.nan,
                "median_pricing_error": float(error.median()) if not error.empty else np.nan,
                "mean_absolute_error": float(abs_error.mean())
                if not abs_error.empty
                else np.nan,
                "root_mean_squared_error": float(math.sqrt(squared_error.mean()))
                if not squared_error.empty
                else np.nan,
                "liquidity_weighted_mean_error": weighted_mean_error,
                "liquidity_weighted_mae": weighted_mae,
                "liquidity_weighted_rmse": weighted_rmse,
            }
        )
    return pd.DataFrame(records)


def build_candidate_variable_comparison(
    data_quality: pd.DataFrame,
    descriptive: pd.DataFrame,
    outliers: pd.DataFrame,
    constancy_check: pd.DataFrame,
    correlation_pairs: pd.DataFrame,
    autocorrelation: pd.DataFrame,
    state_vs_future: pd.DataFrame,
    state_vs_parameters: pd.DataFrame,
    state_vs_errors: pd.DataFrame,
) -> pd.DataFrame:
    """Build the final one-row-per-variable comparison table."""

    records: list[dict[str, object]] = []
    for variable in CANDIDATE_STATE_VARIABLES:
        quality_row = _one_row(data_quality, "variable", variable)
        desc_row = _one_row(descriptive, "variable", variable)
        outlier_row = _one_row(outliers, "variable", variable)
        constancy_row = _one_row(constancy_check, "variable", variable)
        related = _related_variables(correlation_pairs, variable, threshold=0.80)
        max_corr = _max_correlation_with_other(correlation_pairs, variable)
        autocorr_values = {
            lag: _lookup_autocorrelation(autocorrelation, variable, lag)
            for lag in [1, 5, 20]
        }
        infinity_count = int(
            _value(quality_row, "positive_infinity_count", 0)
            + _value(quality_row, "negative_infinity_count", 0)
        )
        missing_pct = _float_or_nan(_value(quality_row, "missing_percentage", np.nan))
        outlier_pct = _float_or_nan(_value(outlier_row, "flagged_percentage", np.nan))
        constancy_passes = bool(
            _value(constancy_row, "passes_constancy_check", False)
        )
        flag_reasons: list[str] = []
        if pd.notna(missing_pct) and missing_pct > 5:
            flag_reasons.append("missing percentage above 5%")
        if pd.notna(outlier_pct) and outlier_pct > 10:
            flag_reasons.append("outlier percentage above 10%")
        if infinity_count > 0:
            flag_reasons.append("infinite values present")
        if not constancy_passes:
            flag_reasons.append("daily constancy check failed")
        quality_flag = "Review" if flag_reasons else "Pass"
        notes = "; ".join(flag_reasons) if flag_reasons else "No rule-based data quality issue."

        records.append(
            {
                "variable": variable,
                "economic_category": ECONOMIC_CATEGORIES[variable],
                "missing_percentage": missing_pct,
                "skewness": _float_or_nan(_value(desc_row, "skewness", np.nan)),
                "excess_kurtosis": _float_or_nan(
                    _value(desc_row, "excess_kurtosis", np.nan)
                ),
                "outlier_percentage": outlier_pct,
                "autocorrelation_lag1": autocorr_values[1],
                "autocorrelation_lag5": autocorr_values[5],
                "autocorrelation_lag20": autocorr_values[20],
                "maximum_absolute_correlation_with_other_candidate": max_corr,
                "highly_correlated_with": "; ".join(related),
                "spearman_with_next_day_absolute_spot_return": _lookup_long_correlation(
                    state_vs_future,
                    "state_variable",
                    variable,
                    "outcome_variable",
                    "next_day_absolute_spot_return",
                    "spearman_correlation",
                ),
                "spearman_with_next_day_realised_volatility_20d": _lookup_long_correlation(
                    state_vs_future,
                    "state_variable",
                    variable,
                    "outcome_variable",
                    "next_day_realised_volatility_20d",
                    "spearman_correlation",
                ),
                "spearman_with_standard_vg_test_lwrmse": _lookup_long_correlation(
                    state_vs_parameters,
                    "state_variable",
                    variable,
                    "benchmark_variable",
                    "test_lwrmse",
                    "spearman_correlation",
                ),
                "spearman_with_standard_vg_daily_weighted_rmse": _lookup_long_correlation(
                    state_vs_errors,
                    "state_variable",
                    variable,
                    "benchmark_error_variable",
                    "liquidity_weighted_rmse",
                    "spearman_correlation",
                ),
                "preliminary_data_quality_flag": quality_flag,
                "notes": notes,
            }
        )
    return pd.DataFrame(records)


def write_research_summary(
    output_path: Path,
    daily: pd.DataFrame,
    constancy_check: pd.DataFrame,
    data_quality: pd.DataFrame,
    descriptive: pd.DataFrame,
    outliers: pd.DataFrame,
    correlation_pairs: pd.DataFrame,
    autocorrelation: pd.DataFrame,
    state_vs_future: pd.DataFrame,
    state_vs_parameters: pd.DataFrame,
    state_vs_errors: pd.DataFrame,
    comparison: pd.DataFrame,
    benchmark_verification: pd.DataFrame,
) -> None:
    """Write a Markdown summary of the exploratory analysis."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    date_start = _date_string(daily["trade_date"].min())
    date_end = _date_string(daily["trade_date"].max())
    constancy_passed = bool(constancy_check["passes_constancy_check"].all())
    failed_constancy = constancy_check.loc[
        ~constancy_check["passes_constancy_check"],
        "variable",
    ].tolist()
    missing = data_quality[data_quality["missing_observations"] > 0]
    skewed = descriptive[
        (descriptive["skewness"].abs() >= 1)
        | (descriptive["excess_kurtosis"].abs() >= 3)
    ]
    many_outliers = outliers[outliers["flagged_percentage"] > 10]
    high_pairs = correlation_pairs[correlation_pairs["high_correlation_flag"]].copy()
    strongest_pearson = _top_abs_rows(
        correlation_pairs,
        "pearson_correlation",
        ["variable_1", "variable_2", "pearson_correlation"],
        limit=5,
    )
    strongest_spearman = _top_abs_rows(
        correlation_pairs,
        "spearman_correlation",
        ["variable_1", "variable_2", "spearman_correlation"],
        limit=5,
    )
    future_rows = _top_abs_rows(
        state_vs_future,
        "spearman_correlation",
        ["state_variable", "outcome_variable", "spearman_correlation"],
        limit=6,
    )
    parameter_rows = _top_abs_rows(
        state_vs_parameters,
        "spearman_correlation",
        ["state_variable", "benchmark_variable", "spearman_correlation"],
        limit=6,
    )
    error_rows = _top_abs_rows(
        state_vs_errors,
        "spearman_correlation",
        ["state_variable", "benchmark_error_variable", "spearman_correlation"],
        limit=6,
    )
    overlapping = sorted(
        set(high_pairs["variable_1"].tolist() + high_pairs["variable_2"].tolist())
    )
    distinct = comparison[
        comparison["maximum_absolute_correlation_with_other_candidate"] < 0.50
    ]["variable"].tolist()
    shortlist = _preliminary_shortlist(comparison)
    benchmark = benchmark_verification.iloc[0].to_dict()

    lines = [
        "# State Variable Analysis Summary",
        "",
        "## 1. Dataset range and size",
        (
            f"The daily market-state dataset covers {len(daily)} unique trading dates "
            f"from {date_start} to {date_end}."
        ),
        (
            "The frozen Standard VG benchmark verification contains "
            f"{int(benchmark['parameter_result_row_count'])} parameter rows, "
            f"{int(benchmark['pricing_result_row_count'])} priced contracts, "
            f"{int(benchmark['successful_calibrations'])} successful calibrations, "
            f"{int(benchmark['failed_calibrations'])} failed calibrations, and mean "
            f"test LWRMSE {benchmark['mean_test_lwrmse']:.8f}."
        ),
        "",
        "## 2. Daily constancy checks",
        (
            "All checked daily variables were constant within each trade date."
            if constancy_passed
            else "At least one checked daily variable failed the within-date constancy "
            f"check: {', '.join(failed_constancy)}. Required candidate state variables "
            "all passed, so failed optional context variables were excluded from the "
            "daily market-state dataset rather than taking a first contract value."
        ),
        "",
        "## 3. Missing data",
        _format_missing_findings(missing),
        "",
        "## 4. Skewness and outlier diagnostics",
        _format_variable_list(
            skewed["variable"].tolist(),
            "Variables with absolute skewness at least 1 or absolute excess kurtosis at least 3: ",
            "No candidate variable crossed the skewness or kurtosis review threshold.",
        ),
        _format_variable_list(
            many_outliers["variable"].tolist(),
            "Variables with more than 10% IQR-flagged observations: ",
            "No candidate variable had more than 10% IQR-flagged observations.",
        ),
        "IQR outliers are flagged for inspection only; they were not removed or winsorised.",
        "",
        "## 5. Strongest Pearson relationships",
        _format_rows(strongest_pearson),
        "",
        "## 6. Strongest Spearman relationships",
        _format_rows(strongest_spearman),
        "",
        "## 7. High-correlation pairs above 0.80",
        _format_high_pairs(high_pairs),
        "High correlation is treated as overlapping information, not as a rule for deletion.",
        "",
        "## 8. Persistence at lags 1, 5, and 20",
        _format_persistence(autocorrelation),
        "",
        "## 9. Relationships with next-day market outcomes",
        _format_rows(future_rows),
        "These are descriptive correlations only. They do not show causation.",
        "",
        "## 10. Relationships with Standard VG parameters and pricing errors",
        "Parameter relationships with the largest absolute Spearman values:",
        _format_rows(parameter_rows),
        "Daily pricing-error relationships with the largest absolute Spearman values:",
        _format_rows(error_rows),
        "These relationships do not imply that a state variable causes pricing errors.",
        "",
        "## 11. Variables with overlapping information",
        _format_variable_list(
            overlapping,
            "Variables appearing in at least one high-correlation pair: ",
            "No candidate variable appeared in a pair above the 0.80 threshold.",
        ),
        "",
        "## 12. Variables that appear statistically distinct",
        _format_variable_list(
            distinct,
            "Variables with maximum absolute candidate-correlation below 0.50: ",
            "No candidate variable had maximum absolute candidate-correlation below 0.50.",
        ),
        "",
        "## 13. Preliminary shortlist for future single-variable model tests",
        _format_variable_list(
            shortlist,
            "Preliminary shortlist: ",
            "No variable met the transparent shortlist rule.",
        ),
        (
            "The shortlist is based on a balance of economic meaning, data quality, "
            "overlap with other variables, persistence, and descriptive relationships "
            "with future outcomes and Standard VG errors. It is not final model selection."
        ),
        "",
        "## 14. Limitations",
        (
            "This analysis uses full-sample descriptive statistics only for exploration "
            "and plotting. The eventual pricing model must standardise each state "
            "variable using only the rolling calibration window, never the full sample."
        ),
        (
            "Correlation does not imply causation, and no result here proves that a "
            "state-dependent VG model will improve pricing."
        ),
        (
            "Highly correlated variables should not initially enter the same clock "
            "equation because their overlapping information can make interpretation "
            "and parameter identification harder."
        ),
    ]
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def validate_generated_outputs(project_root: Path) -> dict[str, bool]:
    """Run basic checks on the generated output files."""

    source = load_source_data(project_root / SOURCE_DATA_PATH)
    daily_path = project_root / DAILY_MARKET_STATE_PATH
    daily_exists = daily_path.exists()
    daily = pd.read_csv(daily_path) if daily_exists else pd.DataFrame()
    has_trade_date = daily_exists and "trade_date" in daily.columns
    if has_trade_date:
        daily["trade_date"] = _parse_date_column(daily["trade_date"], "trade_date")
    results_dir = project_root / STATE_ANALYSIS_DIR
    required_csvs = [project_root / DAILY_MARKET_STATE_PATH, *[project_root / path for path in REQUIRED_OUTPUT_CSVS]]
    csvs_created = all(path.exists() for path in required_csvs)
    plot_dirs_created = all(
        (results_dir / "plots" / name).exists()
        for name in [
            "time_series",
            "distributions",
            "future_outcomes",
            "standard_vg_errors",
        ]
    )
    top_level_plots = all(
        (results_dir / "plots" / name).exists()
        for name in [
            "pearson_correlation_heatmap.png",
            "spearman_correlation_heatmap.png",
            "autocorrelation_summary.png",
        ]
    )
    return {
        "daily_market_state_exists": daily_exists,
        "trade_date_unique": bool(has_trade_date and daily["trade_date"].is_unique),
        "trade_date_sorted": bool(
            has_trade_date and daily["trade_date"].is_monotonic_increasing
        ),
        "daily_row_count_matches_source_unique_dates": bool(
            has_trade_date and len(daily) == source["trade_date"].nunique(dropna=True)
        ),
        "required_csv_files_created": csvs_created,
        "required_plot_folders_created": plot_dirs_created,
        "top_level_plots_created": top_level_plots,
        "correlations_between_minus_one_and_one": _validate_correlation_outputs(
            results_dir
        ),
        "autocorrelations_between_minus_one_and_one": _validate_autocorrelations(
            results_dir / "autocorrelation_summary.csv"
        ),
        "no_duplicate_variable_pair_rows": _validate_no_duplicate_pairs(
            results_dir / "high_correlation_pairs.csv"
        ),
        "summary_markdown_created": bool(
            (results_dir / "state_variable_analysis_summary.md").exists()
        ),
        "standard_vg_run_config_exists": bool((project_root / RUN_CONFIG_PATH).exists()),
    }


def _require_files(paths: Sequence[Path]) -> None:
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing required file(s): {', '.join(missing)}")


def _require_columns(data: pd.DataFrame, columns: Sequence[str], source: Path) -> None:
    missing = [column for column in columns if column not in data.columns]
    if missing:
        raise ValueError(f"{source} is missing required column(s): {', '.join(missing)}")


def _parse_date_column(series: pd.Series, name: str) -> pd.Series:
    dates = pd.to_datetime(series, errors="coerce").dt.normalize()
    missing = int(dates.isna().sum())
    if missing:
        raise ValueError(f"Column {name} contains {missing} unparsable date value(s).")
    return dates


def _write_csv(data: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    output = data.copy()
    for column in output.columns:
        if pd.api.types.is_datetime64_any_dtype(output[column]):
            output[column] = output[column].dt.strftime("%Y-%m-%d")
    output.to_csv(path, index=False)


def _numeric_series(data: pd.DataFrame, column: str) -> pd.Series:
    return pd.to_numeric(data[column], errors="coerce")


def _finite_numeric_series(data: pd.DataFrame, column: str) -> pd.Series:
    return _finite_series(_numeric_series(data, column))


def _finite_series(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan)


def _finite_numeric_frame(data: pd.DataFrame, variables: Sequence[str]) -> pd.DataFrame:
    return pd.DataFrame({variable: _finite_numeric_series(data, variable) for variable in variables})


def _pairwise_correlations(
    left: pd.Series,
    right: pd.Series,
) -> tuple[float, float, int]:
    x = _finite_series(left)
    y = _finite_series(right)
    mask = x.notna() & y.notna()
    count = int(mask.sum())
    if count < 2 or x.loc[mask].nunique() < 2 or y.loc[mask].nunique() < 2:
        return np.nan, np.nan, count
    return (
        float(x.loc[mask].corr(y.loc[mask], method="pearson")),
        float(x.loc[mask].corr(y.loc[mask], method="spearman")),
        count,
    )


def _to_bool_series(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series
    normalized = series.astype(str).str.strip().str.lower()
    return normalized.map(
        {
            "true": True,
            "1": True,
            "yes": True,
            "y": True,
            "t": True,
            "false": False,
            "0": False,
            "no": False,
            "n": False,
            "f": False,
        }
    )


def _unique_existing_columns(data: pd.DataFrame, columns: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    existing: list[str] = []
    for column in columns:
        if column in data.columns and column not in seen:
            existing.append(column)
            seen.add(column)
    return existing


def _percentage(numerator: int | float, denominator: int | float) -> float:
    if denominator == 0 or pd.isna(denominator):
        return np.nan
    return float(numerator) / float(denominator) * 100.0


def _percentage_change(new_value: float, base_value: float) -> float:
    if pd.isna(new_value) or pd.isna(base_value) or base_value == 0:
        return np.nan
    return (float(new_value) - float(base_value)) / abs(float(base_value)) * 100.0


def _float_or_nan(value: object) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return np.nan
    return result if math.isfinite(result) else np.nan


def _max_abs(values: Sequence[float]) -> float:
    finite = [abs(value) for value in values if pd.notna(value)]
    return float(max(finite)) if finite else np.nan


def _safe_filename(name: str) -> str:
    return "".join(character if character.isalnum() or character == "_" else "_" for character in name)


def _date_string(value: object) -> str:
    if pd.isna(value):
        return ""
    return pd.Timestamp(value).date().isoformat()


def _progress(progress: ProgressCallback, message: str) -> None:
    if progress is not None:
        progress(message)


def _sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _one_row(data: pd.DataFrame, column: str, value: object) -> pd.Series:
    match = data[data[column] == value]
    if match.empty:
        return pd.Series(dtype=object)
    return match.iloc[0]


def _value(row: pd.Series, column: str, default: object) -> object:
    if row.empty or column not in row.index:
        return default
    return row[column]


def _lookup_autocorrelation(data: pd.DataFrame, variable: str, lag: int) -> float:
    match = data[(data["variable"] == variable) & (data["lag"] == lag)]
    if match.empty:
        return np.nan
    return _float_or_nan(match["autocorrelation"].iloc[0])


def _lookup_long_correlation(
    data: pd.DataFrame,
    left_column: str,
    left_value: str,
    right_column: str,
    right_value: str,
    value_column: str,
) -> float:
    match = data[
        (data[left_column] == left_value)
        & (data[right_column] == right_value)
    ]
    if match.empty:
        return np.nan
    return _float_or_nan(match[value_column].iloc[0])


def _related_variables(
    pairs: pd.DataFrame,
    variable: str,
    threshold: float,
) -> list[str]:
    related: list[str] = []
    for _, row in pairs.iterrows():
        if not bool(row["maximum_absolute_correlation"] >= threshold):
            continue
        if row["variable_1"] == variable:
            related.append(str(row["variable_2"]))
        elif row["variable_2"] == variable:
            related.append(str(row["variable_1"]))
    return sorted(related)


def _max_correlation_with_other(pairs: pd.DataFrame, variable: str) -> float:
    related = pairs[(pairs["variable_1"] == variable) | (pairs["variable_2"] == variable)]
    if related.empty:
        return np.nan
    return _float_or_nan(related["maximum_absolute_correlation"].max())


def _top_abs_rows(
    data: pd.DataFrame,
    value_column: str,
    columns: Sequence[str],
    limit: int,
) -> pd.DataFrame:
    if data.empty or value_column not in data.columns:
        return pd.DataFrame(columns=columns)
    ranked = data.copy()
    ranked["_abs_value"] = ranked[value_column].abs()
    ranked = ranked.dropna(subset=["_abs_value"]).sort_values(
        "_abs_value",
        ascending=False,
    )
    return ranked.loc[:, list(columns)].head(limit).reset_index(drop=True)


def _format_rows(data: pd.DataFrame) -> str:
    if data.empty:
        return "No finite relationships were available."
    lines = []
    for _, row in data.iterrows():
        parts = []
        for column, value in row.items():
            if isinstance(value, float):
                parts.append(f"{column}={value:.4f}")
            else:
                parts.append(f"{column}={value}")
        lines.append(f"- {', '.join(parts)}")
    return "\n".join(lines)


def _format_high_pairs(high_pairs: pd.DataFrame) -> str:
    if high_pairs.empty:
        return "No candidate-variable pair exceeded the 0.80 threshold."
    lines = []
    for _, row in high_pairs.iterrows():
        lines.append(
            "- "
            f"{row['variable_1']} and {row['variable_2']}: "
            f"Pearson {row['pearson_correlation']:.4f}, "
            f"Spearman {row['spearman_correlation']:.4f}, "
            f"maximum absolute {row['maximum_absolute_correlation']:.4f}"
        )
    return "\n".join(lines)


def _format_missing_findings(missing: pd.DataFrame) -> str:
    if missing.empty:
        return "No candidate state variable has missing values."
    lines = []
    for _, row in missing.iterrows():
        lines.append(
            "- "
            f"{row['variable']}: {int(row['missing_observations'])} missing "
            f"({row['missing_percentage']:.2f}%)."
        )
    return "\n".join(lines)


def _format_variable_list(
    variables: Sequence[str],
    prefix: str,
    empty_message: str,
) -> str:
    if not variables:
        return empty_message
    return prefix + ", ".join(variables) + "."


def _format_persistence(autocorrelation: pd.DataFrame) -> str:
    rows = []
    for lag in [1, 5, 20]:
        subset = autocorrelation[autocorrelation["lag"] == lag].copy()
        subset["_abs"] = subset["autocorrelation"].abs()
        subset = subset.dropna(subset=["_abs"]).sort_values("_abs", ascending=False)
        if subset.empty:
            rows.append(f"- Lag {lag}: no finite autocorrelations.")
        else:
            best = subset.iloc[0]
            rows.append(
                f"- Lag {lag}: {best['variable']} had the largest absolute "
                f"autocorrelation ({best['autocorrelation']:.4f})."
            )
    return "\n".join(rows)


def _preliminary_shortlist(comparison: pd.DataFrame) -> list[str]:
    working = comparison.copy()
    signal_columns = [
        "spearman_with_next_day_absolute_spot_return",
        "spearman_with_next_day_realised_volatility_20d",
        "spearman_with_standard_vg_test_lwrmse",
        "spearman_with_standard_vg_daily_weighted_rmse",
    ]
    working["signal_score"] = working[signal_columns].abs().max(axis=1)
    median_score = working["signal_score"].median(skipna=True)
    if pd.isna(median_score):
        return []
    selected = working[
        (working["preliminary_data_quality_flag"] == "Pass")
        & (
            (working["signal_score"] >= median_score)
            | (working["maximum_absolute_correlation_with_other_candidate"] < 0.50)
        )
    ]
    if selected.empty:
        selected = working[working["preliminary_data_quality_flag"] == "Pass"].nlargest(
            3,
            "signal_score",
        )
    return selected["variable"].tolist()


def _strongest_pair(pairs: pd.DataFrame, column: str) -> dict[str, object]:
    if pairs.empty or column not in pairs.columns:
        return {}
    ranked = pairs.dropna(subset=[column]).copy()
    if ranked.empty:
        return {}
    ranked["_abs"] = ranked[column].abs()
    row = ranked.sort_values("_abs", ascending=False).iloc[0]
    return {
        "variable_1": row["variable_1"],
        "variable_2": row["variable_2"],
        "correlation": float(row[column]),
    }


def _most_persistent_variables(autocorrelation: pd.DataFrame) -> list[dict[str, object]]:
    lag1 = autocorrelation[autocorrelation["lag"] == 1].dropna(
        subset=["autocorrelation"]
    )
    if lag1.empty:
        return []
    ranked = lag1.assign(abs_autocorrelation=lag1["autocorrelation"].abs()).sort_values(
        "abs_autocorrelation",
        ascending=False,
    )
    return ranked[["variable", "autocorrelation"]].head(3).to_dict("records")


def _validate_correlation_outputs(results_dir: Path) -> bool:
    matrix_paths = [
        results_dir / "pearson_correlation.csv",
        results_dir / "spearman_correlation.csv",
    ]
    for path in matrix_paths:
        if not path.exists():
            return False
        matrix = pd.read_csv(path, index_col=0)
        values = matrix.apply(pd.to_numeric, errors="coerce").to_numpy().ravel()
        finite_values = pd.Series(values).dropna()
        if ((finite_values < -1.000000000001) | (finite_values > 1.000000000001)).any():
            return False

    long_paths = [
        results_dir / "high_correlation_pairs.csv",
        results_dir / "state_vs_future_outcomes.csv",
        results_dir / "state_vs_standard_vg_parameters_and_errors.csv",
        results_dir / "state_vs_standard_vg_daily_errors.csv",
    ]
    for path in long_paths:
        if not path.exists():
            return False
        data = pd.read_csv(path)
        correlation_columns = [
            column for column in data.columns if "correlation" in column.lower()
        ]
        for column in correlation_columns:
            values = pd.to_numeric(data[column], errors="coerce").dropna()
            if ((values < -1.000000000001) | (values > 1.000000000001)).any():
                return False
    return True


def _validate_autocorrelations(path: Path) -> bool:
    if not path.exists():
        return False
    data = pd.read_csv(path)
    values = pd.to_numeric(data["autocorrelation"], errors="coerce").dropna()
    return bool(not ((values < -1.000000000001) | (values > 1.000000000001)).any())


def _validate_no_duplicate_pairs(path: Path) -> bool:
    if not path.exists():
        return False
    data = pd.read_csv(path)
    if data.empty:
        return True
    pair_keys = data.apply(
        lambda row: tuple(sorted([str(row["variable_1"]), str(row["variable_2"])])),
        axis=1,
    )
    return bool(not pair_keys.duplicated().any())
