#!/usr/bin/env python3
"""Build the point-in-time version-2 USD/INR option-data foundation."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
import tempfile
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

from options_study.paths import PROJECT_ROOT  # noqa: E402

from options_study.data.validated_panel import (  # noqa: E402
    ANNUALISATION_FACTOR,
    FBIL_APPARENT_CAP,
    FBIL_MIN_REQUEST_INTERVAL_SECONDS,
    FBIL_REQUEST_ATTEMPTS,
    FBIL_REQUEST_TIMEOUT_SECONDS,
    FBIL_SAFE_CHUNK_DAYS,
    FBIL_TIMESTAMP_CUTOFF_IST,
    FBIL_URL,
    FILTER_ORDER,
    FRED_DGS3MO_URL,
    INDIA_RATE_MAX_STALENESS_DAYS,
    MATURITY_MAX_DAYS,
    MATURITY_MIN_DAYS,
    OPTION_TICK_INR,
    RBI_RATE_SERIES,
    RBI_TENOR_DAYS,
    US_RATE_MAX_STALENESS_DAYS,
    US_TENOR_YEAR_FRACTION,
    ValidatedDataError,
    aggregate_daily_option_state,
    align_india_rates_point_in_time,
    align_us_rates_point_in_time,
    assert_hash_snapshot_unchanged,
    assert_output_paths_are_versioned,
    atomic_write_csv,
    atomic_write_json,
    attach_pricing_inputs_and_filters,
    build_daily_market_state,
    close_settlement_diagnostics,
    construct_spot_state,
    data_dictionary_for_outputs,
    download_fbil_history,
    expected_currency_sessions,
    filter_diagnostics,
    load_option_base,
    load_rbi_vintages,
    load_source_url_map,
    load_us_rate_events,
    parse_currency_holidays,
    prepare_rbi_rate_events,
    project_relative,
    resolve_fbil_duplicates,
    sha256_file,
    snapshot_hashes,
    spot_gap_diagnostics,
    utc_timestamp,
    validate_canonical_outputs,
)

LEGACY_OPTION_PARENT = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "independent_complete"
    / "usdinr_option_calibration_2020_2024.csv"
)
LEGACY_CANONICAL = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "independent_complete"
    / "main data final.csv"
)
LEGACY_DAILY_STATE = PROJECT_ROOT / "data" / "processed" / "daily_market_state.csv"
LEGACY_RAW_ROOT = PROJECT_ROOT / "data" / "raw" / "independent_complete"
LEGACY_RAW_MANIFEST = LEGACY_RAW_ROOT / "download_manifest.csv"
LEGACY_RBI_DIRECTORY = LEGACY_RAW_ROOT / "rbi_wss"
LEGACY_FRED_PATH = (
    LEGACY_RAW_ROOT / "fred" / "DGS3MO_2019-09-23_2024-03-28.csv"
)
LEGACY_HOLIDAY_DIRECTORY = LEGACY_RAW_ROOT / "nse_holidays"
LEGACY_STANDARD_RESULTS = PROJECT_ROOT / "results" / "standard_vg_final"
LEGACY_STATE_RESULTS = PROJECT_ROOT / "results" / "state_variable_analysis"

RAW_V2_ROOT = PROJECT_ROOT / "data" / "raw" / "validated_v2"
RAW_V2_FBIL = RAW_V2_ROOT / "fbil_spot"
RAW_V2_REQUEST_MANIFEST = RAW_V2_ROOT / "fbil_request_manifest_v2.csv"
PROCESSED_V2_ROOT = PROJECT_ROOT / "data" / "processed" / "validated_v2"
PANEL_PATH = PROCESSED_V2_ROOT / "usdinr_option_panel_v2.csv"
DAILY_STATE_PATH = PROCESSED_V2_ROOT / "daily_market_state_v2.csv"
DICTIONARY_PATH = PROCESSED_V2_ROOT / "data_dictionary_v2.csv"
BUILD_MANIFEST_PATH = PROCESSED_V2_ROOT / "build_manifest_v2.json"
IMPLEMENTATION_MODULE_PATH = (
    PROJECT_ROOT / "src" / "options_study" / "data" / "validated_panel.py"
)
IMPLEMENTATION_SCRIPT_PATH = Path(__file__).resolve()

RESULTS_V2_ROOT = PROJECT_ROOT / "results" / "data_validation_v2"
FBIL_DUPLICATES_PATH = RESULTS_V2_ROOT / "fbil_duplicate_conflicts_v2.csv"
SPOT_GAPS_PATH = RESULTS_V2_ROOT / "spot_gap_diagnostics_v2.csv"
FILTER_COUNTS_PATH = RESULTS_V2_ROOT / "filter_counts_v2.csv"
FILTER_INTERSECTIONS_PATH = (
    RESULTS_V2_ROOT / "filter_failure_intersections_v2.csv"
)
FILTER_PAIRS_PATH = RESULTS_V2_ROOT / "filter_pair_intersections_v2.csv"
CLOSE_SETTLEMENT_PATH = (
    RESULTS_V2_ROOT / "close_settlement_diagnostics_v2.csv"
)
VALIDATION_SUMMARY_PATH = RESULTS_V2_ROOT / "validation_summary_v2.json"

DEFAULT_START = date(2022, 6, 3)
DEFAULT_END = date(2024, 3, 28)
DEFAULT_SPOT_START = date(2020, 1, 1)


def parse_arguments() -> argparse.Namespace:
    """Parse version-2 build controls."""

    parser = argparse.ArgumentParser(
        description=(
            "Build a point-in-time USD/INR close-price panel without running "
            "any option-pricing calibration."
        )
    )
    parser.add_argument("--start", type=date.fromisoformat, default=DEFAULT_START)
    parser.add_argument("--end", type=date.fromisoformat, default=DEFAULT_END)
    parser.add_argument(
        "--spot-start",
        type=date.fromisoformat,
        default=DEFAULT_SPOT_START,
        help="Start of validated FBIL history used for RV burn-in.",
    )
    arguments = parser.parse_args()
    if arguments.start > arguments.end:
        parser.error("--start must not be after --end")
    if arguments.spot_start >= arguments.start:
        parser.error("--spot-start must precede --start")
    if (
        arguments.start,
        arguments.end,
        arguments.spot_start,
    ) != (DEFAULT_START, DEFAULT_END, DEFAULT_SPOT_START):
        parser.error(
            "the canonical v2 output names are fixed to 2022-06-03..2024-03-28 "
            "with FBIL burn-in from 2020-01-01"
        )
    return arguments


def git_output(*arguments: str) -> str:
    """Return a local Git command result without contacting a remote."""

    result = subprocess.run(
        ["git", *arguments],
        cwd=PROJECT_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def installed_versions() -> dict[str, str]:
    """Return versions of direct and research-runtime dependencies."""

    names = [
        "numpy",
        "pandas",
        "requests",
        "beautifulsoup4",
        "pytest",
        "scipy",
        "matplotlib",
    ]
    versions: dict[str, str] = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "not-installed"
    return versions


def hash_map_digest(mapping: dict[str, str]) -> str:
    """Hash a stable JSON representation of a path-to-hash map."""

    payload = json.dumps(mapping, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def protected_legacy_paths() -> list[Path]:
    """Return the version-1 files and directories this build must not modify."""

    return [
        LEGACY_CANONICAL,
        LEGACY_OPTION_PARENT,
        LEGACY_DAILY_STATE,
        LEGACY_RAW_ROOT,
        LEGACY_STANDARD_RESULTS,
        LEGACY_STATE_RESULTS,
    ]


def output_paths() -> list[Path]:
    """Return all paths this script may write."""

    return [
        RAW_V2_ROOT,
        PROCESSED_V2_ROOT,
        RESULTS_V2_ROOT,
        PANEL_PATH,
        DAILY_STATE_PATH,
        DICTIONARY_PATH,
        BUILD_MANIFEST_PATH,
        FBIL_DUPLICATES_PATH,
        SPOT_GAPS_PATH,
        FILTER_COUNTS_PATH,
        FILTER_INTERSECTIONS_PATH,
        FILTER_PAIRS_PATH,
        CLOSE_SETTLEMENT_PATH,
        VALIDATION_SUMMARY_PATH,
    ]


def _iso_or_none(value: Any) -> str | None:
    if pd.isna(value):
        return None
    return pd.Timestamp(value).date().isoformat()


def _finite_max(series: pd.Series) -> float | None:
    numeric = pd.to_numeric(series, errors="coerce")
    finite = numeric[np.isfinite(numeric)]
    return float(finite.max()) if len(finite) else None


def _first_valid_date(frame: pd.DataFrame, column: str) -> str | None:
    valid = frame.loc[frame[column].notna(), "trade_date"]
    return _iso_or_none(valid.iloc[0]) if len(valid) else None


def order_panel_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Put identifiers/targets first while preserving every validated field."""

    first = [
        "trade_date",
        "expiry_date",
        "days_to_expiry",
        "years_to_expiry",
        "option_type",
        "strike",
        "market_price",
        "close_price",
        "settlement_price",
        "open_price",
        "high_price",
        "low_price",
        "volume",
        "open_interest",
        "change_in_open_interest",
        "spot_usdinr",
        "india_rate_raw_percent",
        "india_rate_continuous",
        "us_rate_raw_percent",
        "us_rate_continuous",
        "forward_usdinr",
    ]
    final = [
        *first,
        *[column for column in frame.columns if column not in first],
    ]
    return frame[final].sort_values(
        ["trade_date", "expiry_date", "option_type", "strike"],
        kind="stable",
    ).reset_index(drop=True)


def input_hashes(
    holiday_paths: list[Path],
    rbi_paths: list[Path],
    fbil_paths: list[Path],
) -> dict[str, dict[str, Any]]:
    """Hash every file read by the build."""

    paths = [
        LEGACY_OPTION_PARENT,
        LEGACY_RAW_MANIFEST,
        LEGACY_FRED_PATH,
        *holiday_paths,
        *rbi_paths,
        RAW_V2_REQUEST_MANIFEST,
        *fbil_paths,
    ]
    return {
        project_relative(path, PROJECT_ROOT): {
            "sha256": sha256_file(path),
            "bytes": path.stat().st_size,
        }
        for path in sorted(set(paths))
    }


def output_hashes(paths: list[Path]) -> dict[str, dict[str, Any]]:
    """Hash written non-manifest outputs."""

    return {
        project_relative(path, PROJECT_ROOT): {
            "sha256": sha256_file(path),
            "bytes": path.stat().st_size,
        }
        for path in paths
    }


def staged_output_hashes(
    final_to_staged: dict[Path, Path],
) -> dict[str, dict[str, Any]]:
    """Hash validated staged bytes while recording their final paths."""

    return {
        project_relative(final_path, PROJECT_ROOT): {
            "sha256": sha256_file(staged_path),
            "bytes": staged_path.stat().st_size,
        }
        for final_path, staged_path in final_to_staged.items()
    }


def build_validation_summary(
    *,
    arguments: argparse.Namespace,
    raw_spot: pd.DataFrame,
    resolved_spot: pd.DataFrame,
    duplicate_diagnostics: pd.DataFrame,
    gaps: pd.DataFrame,
    spot_state: pd.DataFrame,
    daily_state: pd.DataFrame,
    enriched_options: pd.DataFrame,
    panel: pd.DataFrame,
    filter_counts: pd.DataFrame,
    close_settlement: pd.DataFrame,
) -> dict[str, Any]:
    """Create the strict-JSON validation summary for the build."""

    conflict_dates = sorted(
        pd.to_datetime(
            duplicate_diagnostics.loc[
                duplicate_diagnostics["material_conflict"].fillna(False),
                "trade_date",
            ],
            errors="coerce",
        )
        .dropna()
        .dt.date.astype(str)
        .unique()
        .tolist()
    )
    future_india = int(
        (
            daily_state["india_rate_availability_date"].notna()
            & (
                daily_state["india_rate_availability_date"]
                > daily_state["trade_date"]
            )
        ).sum()
    )
    future_us = int(
        (
            daily_state["us_rate_assumed_availability_date"].notna()
            & (
                daily_state["us_rate_assumed_availability_date"]
                > daily_state["trade_date"]
            )
        ).sum()
    )
    raw_max_india = _finite_max(
        daily_state["india_rate_observation_staleness_days"]
    )
    eligible_max_india = _finite_max(
        panel["india_rate_observation_staleness_days"]
    )
    raw_max_us = _finite_max(daily_state["us_rate_staleness_days"])
    eligible_max_us = _finite_max(panel["us_rate_staleness_days"])
    close_summary = {
        key: (
            value.item()
            if isinstance(value, np.generic)
            else value
        )
        for key, value in close_settlement.iloc[0].to_dict().items()
    }
    for key, value in list(close_summary.items()):
        if isinstance(value, float) and not math_is_finite(value):
            close_summary[key] = None
    return {
        "requested_option_period": {
            "start": arguments.start.isoformat(),
            "end": arguments.end.isoformat(),
        },
        "requested_fbil_period": {
            "start": arguments.spot_start.isoformat(),
            "end": arguments.end.isoformat(),
        },
        "fbil": {
            "raw_records": int(len(raw_spot)),
            "resolved_observations": int(len(resolved_spot)),
            "resolved_first_date": _iso_or_none(
                resolved_spot["trade_date"].min()
            ),
            "resolved_last_date": _iso_or_none(
                resolved_spot["trade_date"].max()
            ),
            "duplicate_rows": int(len(duplicate_diagnostics)),
            "materially_conflicting_dates": conflict_dates,
            "unexplained_expected_session_gaps": int(len(gaps)),
            "missing_expected_dates": [
                _iso_or_none(value)
                for value in gaps["missing_expected_date"].tolist()
            ],
        },
        "realised_volatility": {
            "first_valid_rv5": _first_valid_date(
                spot_state, "realised_volatility_5d"
            ),
            "first_valid_rv20": _first_valid_date(
                spot_state, "realised_volatility_20d"
            ),
            "first_valid_rv60": _first_valid_date(
                spot_state, "realised_volatility_60d"
            ),
            "valid_lagged_rv20_option_dates": int(
                daily_state["lag1_realised_volatility_20d"].notna().sum()
            ),
        },
        "rates": {
            "maximum_india_observation_staleness_all_option_dates": raw_max_india,
            "maximum_india_observation_staleness_eligible_panel": eligible_max_india,
            "maximum_us_observation_staleness_all_option_dates": raw_max_us,
            "maximum_us_observation_staleness_eligible_panel": eligible_max_us,
            "india_availability_after_trade_date_rows": future_india,
            "us_availability_after_trade_date_rows": future_us,
            "stale_india_option_dates": int(
                (~daily_state["india_rate_is_fresh"].fillna(False)).sum()
            ),
            "stale_us_option_dates": int(
                (~daily_state["us_rate_is_fresh"].fillna(False)).sum()
            ),
        },
        "options": {
            "pre_filter_rows": int(len(enriched_options)),
            "pre_filter_unique_dates": int(
                enriched_options["trade_date"].nunique()
            ),
            "final_panel_rows": int(len(panel)),
            "final_panel_unique_dates": int(panel["trade_date"].nunique()),
            "daily_state_rows": int(len(daily_state)),
            "daily_state_unique_dates": int(
                daily_state["trade_date"].nunique()
            ),
            "filter_counts": {
                row["filter"]: {
                    "independent_failure_rows": int(
                        row["independent_failure_rows"]
                    ),
                    "sequential_removed_rows": int(
                        row["sequential_removed_rows"]
                    ),
                    "remaining_rows": int(row["remaining_rows"]),
                }
                for _, row in filter_counts.iterrows()
            },
        },
        "close_settlement": close_summary,
        "validation": {
            "unique_option_contract_keys": bool(
                not panel.duplicated(
                    ["trade_date", "expiry_date", "option_type", "strike"]
                ).any()
            ),
            "one_daily_state_row_per_date": bool(
                not daily_state.duplicated("trade_date").any()
            ),
            "market_price_equals_close_price": bool(
                panel["market_price"].equals(panel["close_price"])
            ),
            "cross_gap_nonmissing_return_rows": int(
                (
                    ~daily_state["spot_return_is_continuous"].fillna(False)
                    & daily_state["spot_log_return"].notna()
                ).sum()
            ),
        },
    }


def math_is_finite(value: float) -> bool:
    """Return whether a number is finite."""

    return bool(np.isfinite(value))


def _run_build_in_staging(
    arguments: argparse.Namespace,
    staging_root: Path,
) -> dict[str, Any]:
    """Build and validate outputs in a staging directory, then publish them without overwriting."""

    protected = protected_legacy_paths()
    assert_output_paths_are_versioned(output_paths(), protected)
    if PROCESSED_V2_ROOT.exists() or RESULTS_V2_ROOT.exists():
        existing = [
            project_relative(path, PROJECT_ROOT)
            for path in (PROCESSED_V2_ROOT, RESULTS_V2_ROOT)
            if path.exists()
        ]
        raise ValidatedDataError(
            "refusing to overwrite an existing v2 publication: "
            + ", ".join(existing)
        )
    legacy_before = snapshot_hashes(protected, PROJECT_ROOT)
    legacy_digest_before = hash_map_digest(legacy_before)

    staged_processed_root = staging_root / "processed"
    staged_results_root = staging_root / "results"
    staged_panel = staged_processed_root / PANEL_PATH.name
    staged_daily_state = staged_processed_root / DAILY_STATE_PATH.name
    staged_dictionary = staged_processed_root / DICTIONARY_PATH.name
    staged_manifest = staged_processed_root / BUILD_MANIFEST_PATH.name
    staged_fbil_duplicates = staged_results_root / FBIL_DUPLICATES_PATH.name
    staged_spot_gaps = staged_results_root / SPOT_GAPS_PATH.name
    staged_filter_counts = staged_results_root / FILTER_COUNTS_PATH.name
    staged_filter_intersections = (
        staged_results_root / FILTER_INTERSECTIONS_PATH.name
    )
    staged_filter_pairs = staged_results_root / FILTER_PAIRS_PATH.name
    staged_close_settlement = (
        staged_results_root / CLOSE_SETTLEMENT_PATH.name
    )
    staged_validation_summary = (
        staged_results_root / VALIDATION_SUMMARY_PATH.name
    )
    RAW_V2_ROOT.mkdir(parents=True, exist_ok=True)
    staged_processed_root.mkdir(parents=True, exist_ok=False)
    staged_results_root.mkdir(parents=True, exist_ok=False)

    holiday_paths = sorted(
        LEGACY_HOLIDAY_DIRECTORY.glob("currency_holidays_*.json")
    )
    required_years = set(range(arguments.spot_start.year, arguments.end.year + 1))
    available_years = {
        int(path.stem.rsplit("_", maxsplit=1)[-1])
        for path in holiday_paths
    }
    missing_years = sorted(required_years - available_years)
    if missing_years:
        raise ValidatedDataError(
            f"missing NSE currency holiday files for years: {missing_years}"
        )
    holidays = parse_currency_holidays(
        [
            path
            for path in holiday_paths
            if int(path.stem.rsplit("_", maxsplit=1)[-1]) in required_years
        ]
    )

    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": (
                "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/125.0 Safari/537.36"
            ),
            "Accept-Language": "en-US,en;q=0.9",
        }
    )
    raw_spot, request_manifest = download_fbil_history(
        session,
        arguments.spot_start,
        arguments.end,
        raw_directory=RAW_V2_FBIL,
        request_manifest_path=RAW_V2_REQUEST_MANIFEST,
        project_root=PROJECT_ROOT,
    )
    resolved_spot, duplicate_diagnostics = resolve_fbil_duplicates(
        raw_spot,
        diagnostic_path=staged_fbil_duplicates,
    )
    expected_sessions = expected_currency_sessions(
        arguments.spot_start, arguments.end, holidays
    )
    expected_sessions = expected_sessions.union(
        pd.DatetimeIndex(resolved_spot["trade_date"])
    ).sort_values()
    gaps = spot_gap_diagnostics(resolved_spot, expected_sessions)
    atomic_write_csv(gaps, staged_spot_gaps)
    spot_state = construct_spot_state(resolved_spot, expected_sessions)

    options = load_option_base(
        LEGACY_OPTION_PARENT,
        start=arguments.start,
        end=arguments.end,
    )
    activity = aggregate_daily_option_state(options)
    target_options = options.loc[
        options["trade_date"].between(
            pd.Timestamp(arguments.start), pd.Timestamp(arguments.end)
        )
    ]
    option_trade_dates = pd.DatetimeIndex(
        target_options["trade_date"].drop_duplicates().sort_values()
    )

    source_urls = load_source_url_map(LEGACY_RAW_MANIFEST)
    rbi_paths = sorted(LEGACY_RBI_DIRECTORY.glob("ratios_rates_*.html"))
    rbi_vintages = load_rbi_vintages(
        rbi_paths,
        project_root=PROJECT_ROOT,
        source_url_by_path=source_urls,
    )
    rbi_events = prepare_rbi_rate_events(rbi_vintages)
    india_rates = align_india_rates_point_in_time(
        option_trade_dates, rbi_events
    )
    us_events = load_us_rate_events(
        LEGACY_FRED_PATH, project_root=PROJECT_ROOT
    )
    us_rates = align_us_rates_point_in_time(option_trade_dates, us_events)

    daily_state = build_daily_market_state(
        option_trade_dates,
        spot_state,
        india_rates,
        us_rates,
        activity,
    )
    enriched_options = attach_pricing_inputs_and_filters(
        options,
        daily_state,
        start=arguments.start,
        end=arguments.end,
    )
    filter_counts, filter_intersections, filter_pairs = filter_diagnostics(
        enriched_options
    )
    close_settlement = close_settlement_diagnostics(
        enriched_options,
        option_tick_tolerance=OPTION_TICK_INR,
    )
    panel = order_panel_columns(
        enriched_options.loc[enriched_options["is_primary_eligible"]].copy()
    )
    daily_state = daily_state.sort_values(
        "trade_date", kind="stable"
    ).reset_index(drop=True)
    validate_canonical_outputs(panel, daily_state)

    dictionary = data_dictionary_for_outputs(
        list(panel.columns), list(daily_state.columns)
    )
    atomic_write_csv(panel, staged_panel)
    atomic_write_csv(daily_state, staged_daily_state)
    atomic_write_csv(dictionary, staged_dictionary)
    atomic_write_csv(filter_counts, staged_filter_counts)
    atomic_write_csv(filter_intersections, staged_filter_intersections)
    atomic_write_csv(filter_pairs, staged_filter_pairs)
    atomic_write_csv(close_settlement, staged_close_settlement)

    summary = build_validation_summary(
        arguments=arguments,
        raw_spot=raw_spot,
        resolved_spot=resolved_spot,
        duplicate_diagnostics=duplicate_diagnostics,
        gaps=gaps,
        spot_state=spot_state,
        daily_state=daily_state,
        enriched_options=enriched_options,
        panel=panel,
        filter_counts=filter_counts,
        close_settlement=close_settlement,
    )
    atomic_write_json(summary, staged_validation_summary)

    fbil_paths = sorted(RAW_V2_FBIL.glob("fbil_usdinr_*.json"))
    direct_inputs = input_hashes(
        [
            path
            for path in holiday_paths
            if int(path.stem.rsplit("_", maxsplit=1)[-1]) in required_years
        ],
        rbi_paths,
        fbil_paths,
    )
    final_to_staged = {
        PANEL_PATH: staged_panel,
        DAILY_STATE_PATH: staged_daily_state,
        DICTIONARY_PATH: staged_dictionary,
        FBIL_DUPLICATES_PATH: staged_fbil_duplicates,
        SPOT_GAPS_PATH: staged_spot_gaps,
        FILTER_COUNTS_PATH: staged_filter_counts,
        FILTER_INTERSECTIONS_PATH: staged_filter_intersections,
        FILTER_PAIRS_PATH: staged_filter_pairs,
        CLOSE_SETTLEMENT_PATH: staged_close_settlement,
        VALIDATION_SUMMARY_PATH: staged_validation_summary,
    }
    written_hashes = staged_output_hashes(final_to_staged)

    legacy_after = assert_hash_snapshot_unchanged(
        legacy_before, protected, PROJECT_ROOT
    )
    legacy_digest_after = hash_map_digest(legacy_after)
    manifest: dict[str, Any] = {
        "schema_version": 2,
        "build_timestamp_utc": utc_timestamp(),
        "git": {
            "revision": git_output("rev-parse", "HEAD"),
            "branch": git_output("branch", "--show-current"),
            "status_short": git_output("status", "--short"),
            "remote_interaction": "none",
        },
        "runtime": {
            "python": platform.python_version(),
            "implementation": platform.python_implementation(),
            "dependencies": installed_versions(),
        },
        "implementation_files": output_hashes(
            [
                IMPLEMENTATION_MODULE_PATH,
                IMPLEMENTATION_SCRIPT_PATH,
                PROJECT_ROOT / "pyproject.toml",
            ]
        ),
        "inputs": direct_inputs,
        "outputs": written_hashes,
        "manifest_hash_policy": (
            "The manifest does not contain its own byte hash because that is "
            "self-referential; hash it after writing."
        ),
        "publication": {
            "build_id": staging_root.name,
            "write_once": True,
            "protocol": "results-first, processed-manifest-last",
            "completion_marker": project_relative(
                BUILD_MANIFEST_PATH, PROJECT_ROOT
            ),
            "consumer_rule": (
                "Treat the build as complete only when the completion marker "
                "exists and every recorded output hash matches."
            ),
        },
        "date_ranges": {
            "option_panel_requested": {
                "start": arguments.start.isoformat(),
                "end": arguments.end.isoformat(),
            },
            "fbil_requested": {
                "start": arguments.spot_start.isoformat(),
                "end": arguments.end.isoformat(),
            },
            "option_panel_observed": {
                "start": _iso_or_none(panel["trade_date"].min()),
                "end": _iso_or_none(panel["trade_date"].max()),
            },
            "daily_state_observed": {
                "start": _iso_or_none(daily_state["trade_date"].min()),
                "end": _iso_or_none(daily_state["trade_date"].max()),
            },
        },
        "row_counts": {
            "option_input_target_rows": int(len(enriched_options)),
            "option_panel_rows": int(len(panel)),
            "option_panel_unique_dates": int(panel["trade_date"].nunique()),
            "daily_state_rows": int(len(daily_state)),
            "daily_state_unique_dates": int(
                daily_state["trade_date"].nunique()
            ),
            "fbil_raw_records": int(len(raw_spot)),
            "fbil_resolved_dates": int(len(resolved_spot)),
            "rbi_report_vintage_rows": int(len(rbi_vintages)),
            "rbi_release_events": int(len(rbi_events)),
            "us_rate_events": int(len(us_events)),
        },
        "filter_counts": summary["options"]["filter_counts"],
        "data_sources": {
            "option_base": project_relative(
                LEGACY_OPTION_PARENT, PROJECT_ROOT
            ),
            "option_base_policy": (
                "Only immutable NSE option-source fields are reused; all v1 "
                "spot, rate, state, pricing, and eligibility fields are ignored."
            ),
            "fbil_url": FBIL_URL,
            "fbil_request_ledger": project_relative(
                RAW_V2_REQUEST_MANIFEST, PROJECT_ROOT
            ),
            "rbi_identifier": f"RBI WSS: {RBI_RATE_SERIES}",
            "fred_url": FRED_DGS3MO_URL,
            "fred_series": "DGS3MO",
            "currency_calendar": (
                "NSE Currency Derivatives weekdays excluding official CD "
                "holidays, union any actual FBIL publication dates"
            ),
        },
        "fbil_request_configuration": {
            "pagination": (
                "unsupported/undocumented: response metadata has no page, "
                "cursor, total, or next fields; common page/offset parameters "
                "returned identical response hashes during endpoint inspection"
            ),
            "inclusive_chunk_days": FBIL_SAFE_CHUNK_DAYS,
            "apparent_record_cap": FBIL_APPARENT_CAP,
            "timeout_seconds": FBIL_REQUEST_TIMEOUT_SECONDS,
            "maximum_attempts_per_request": FBIL_REQUEST_ATTEMPTS,
            "minimum_request_interval_seconds": (
                FBIL_MIN_REQUEST_INTERVAL_SECONDS
            ),
            "request_parameters": ["from=DD-MM-YYYY", "to=DD-MM-YYYY"],
            "cap_policy": (
                "Any response reaching the apparent cap is recorded and rejected"
            ),
            "request_count": int(len(request_manifest)),
            "request_status_counts": {
                str(key): int(value)
                for key, value in request_manifest["status"]
                .value_counts(dropna=False)
                .items()
            },
            "timestamp_validity_rule": (
                "Convert CDR_TIMESTAMP to Asia/Kolkata; require its local date "
                f"to equal TRADE_DATE and its local time <= "
                f"{FBIL_TIMESTAMP_CUTOFF_IST} IST."
            ),
            "duplicate_resolution_rule": (
                "Select the unique greatest valid CDR_TIMESTAMP; break identical "
                "latest records by stable source provenance; reject tied latest "
                "timestamps with materially different USD/INR values."
            ),
        },
        "rate_availability_rules": {
            "india": (
                "Align backward on RBI report release/availability date; "
                "availability_date=release_date at date resolution; require "
                "availability_date<=trade_date."
            ),
            "india_observation_staleness_diagnostic_days": (
                INDIA_RATE_MAX_STALENESS_DAYS
            ),
            "us": (
                "Assume DGS3MO becomes available on observation_date+1 calendar "
                "day, then align backward; never use same-date or future values."
            ),
            "us_observation_staleness_diagnostic_days": (
                US_RATE_MAX_STALENESS_DAYS
            ),
            "staleness_policy": (
                "Freshness flags are diagnostics only. Eligibility requires a "
                "finite point-in-time rate; no unrequested staleness cutoff is "
                "used to improve or select the sample."
            ),
        },
        "rate_conversion": {
            "quote_convention_assumption": (
                "Annualised simple/investment-basis short-tenor percentage yield"
            ),
            "formula": (
                "r_continuous = log(1 + (raw_percent/100)*tau) / tau"
            ),
            "india_tenor": f"{RBI_TENOR_DAYS}/365 ACT/365",
            "us_tenor": f"{US_TENOR_YEAR_FRACTION} years",
            "yield_curve_interpolation": "none",
        },
        "realised_volatility": {
            "return_formula": "log(S_t/S_{t-1})",
            "formula": (
                "sqrt(252)*sample_std(ddof=1) of exactly W contiguous returns"
            ),
            "windows": [5, 20, 60],
            "annualisation_factor": ANNUALISATION_FACTOR,
            "gap_policy": (
                "No interpolation; a missing expected currency session sets the "
                "cross-gap return missing and resets every RV window."
            ),
            "lag_policy": (
                "Shift once only after the ordered gap-safe daily series is built"
            ),
        },
        "market_activity": {
            "option_activity_lookback_calendar_days": 30,
            "aggregation_scope": (
                "All deduplicated USD/INR option contracts before pricing "
                "eligibility filters."
            ),
            "volume_transform": "shift(1, log1p(sum(volume by trade_date)))",
            "open_interest_transform": (
                "shift(1, log1p(sum(open_interest by trade_date)))"
            ),
            "open_interest_change": (
                "shift(1, first_difference(sum(open_interest by trade_date)))"
            ),
            "missing_policy": "no silent fills",
        },
        "market_price_policy": {
            "primary_target": "market_price = close_price",
            "settlement_price": "retained for diagnostics only; never fills close",
            "option_bound_tolerance_inr": OPTION_TICK_INR,
            "maturity_scope_days": [
                MATURITY_MIN_DAYS,
                MATURITY_MAX_DAYS,
            ],
            "maturity_scope_reason": (
                "retained from v1 for scope comparability, not selected on "
                "model performance"
            ),
            "liquidity_rule": "finite volume>0 and finite open_interest>0",
            "filter_order": FILTER_ORDER,
        },
        "important_assumptions_and_warnings": [
            (
                "RBI HTML has report dates but no intraday publication time; "
                "date-level availability equals release date."
            ),
            (
                "The cached FRED graph CSV is a current historical extract with "
                "no release-time or vintage fields; next-day availability is "
                "therefore imposed conservatively."
            ),
            (
                "DGS3MO and the RBI 91-day yield are converted under a documented "
                "short-tenor simple-yield assumption; no curve interpolation is used."
            ),
            (
                "All-market option activity is aggregated before any pricing filter."
            ),
            (
                f"Unexplained expected-session FBIL gaps: {len(gaps)}."
            ),
        ],
        "legacy_immutability": {
            "protected_file_count": int(len(legacy_before)),
            "hash_map_digest_before": legacy_digest_before,
            "hash_map_digest_after": legacy_digest_after,
            "unchanged": legacy_digest_before == legacy_digest_after,
            "protected_hashes": legacy_before,
            "key_legacy_hashes": {
                project_relative(LEGACY_CANONICAL, PROJECT_ROOT): legacy_before[
                    project_relative(LEGACY_CANONICAL, PROJECT_ROOT)
                ],
                project_relative(
                    LEGACY_OPTION_PARENT, PROJECT_ROOT
                ): legacy_before[
                    project_relative(LEGACY_OPTION_PARENT, PROJECT_ROOT)
                ],
                project_relative(
                    LEGACY_DAILY_STATE, PROJECT_ROOT
                ): legacy_before[
                    project_relative(LEGACY_DAILY_STATE, PROJECT_ROOT)
                ],
            },
        },
        "validation_summary": summary,
    }
    atomic_write_json(manifest, staged_manifest)
    final_after_manifest = assert_hash_snapshot_unchanged(
        legacy_before, protected, PROJECT_ROOT
    )
    if hash_map_digest(final_after_manifest) != legacy_digest_before:
        raise ValidatedDataError("legacy immutability failed after manifest write")
    if PROCESSED_V2_ROOT.exists() or RESULTS_V2_ROOT.exists():
        raise ValidatedDataError(
            "a v2 publication target appeared during the staged build"
        )
    staged_results_root.rename(RESULTS_V2_ROOT)
    staged_processed_root.rename(PROCESSED_V2_ROOT)
    return summary


def run_build(arguments: argparse.Namespace) -> dict[str, Any]:
    """Run the version-2 build inside a temporary staging directory."""

    if (
        arguments.start,
        arguments.end,
        arguments.spot_start,
    ) != (DEFAULT_START, DEFAULT_END, DEFAULT_SPOT_START):
        raise ValidatedDataError(
            "canonical v2 output names require the fixed documented date scope"
        )
    with tempfile.TemporaryDirectory(
        prefix=".validated_v2_staging_",
        dir=PROJECT_ROOT,
    ) as staging_directory:
        return _run_build_in_staging(
            arguments,
            Path(staging_directory),
        )


def main() -> int:
    """Command-line entry point."""

    arguments = parse_arguments()
    try:
        summary = run_build(arguments)
    except (
        ValidatedDataError,
        OSError,
        ValueError,
        KeyError,
        pd.errors.ParserError,
        subprocess.CalledProcessError,
    ) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False))
    print(f"Panel: {PANEL_PATH}")
    print(f"Daily state: {DAILY_STATE_PATH}")
    print(f"Manifest: {BUILD_MANIFEST_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
