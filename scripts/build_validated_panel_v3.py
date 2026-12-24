#!/usr/bin/env python3
"""Build the forward-synchronised version-3 data files."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from options_study.paths import PROJECT_ROOT  # noqa: E402

from options_study.analysis.market_coherence import (  # noqa: E402
    load_usdinr_futures_history,
)
from options_study.data.validated_panel_v3 import (  # noqa: E402
    FUTURES_KEY,
    OPTION_KEY,
    OPTION_TICK_INR,
    PRIMARY_FILTERS,
    ROBUSTNESS_FILTERS,
    ValidatedV3Error,
    add_universe_weights,
    build_data_dictionary,
    build_date_coverage,
    build_date_expiry_coherence,
    build_filter_counts,
    build_forward_synchronised_panel,
    build_matched_pair_diagnostics,
    summarise_pairs,
    validate_daily_state_clone,
)

V2_DIRECTORY = PROJECT_ROOT / "data" / "processed" / "validated_v2"
V2_PANEL = V2_DIRECTORY / "usdinr_option_panel_v2.csv"
V2_DAILY_STATE = V2_DIRECTORY / "daily_market_state_v2.csv"
V2_DICTIONARY = V2_DIRECTORY / "data_dictionary_v2.csv"
V2_MANIFEST = V2_DIRECTORY / "build_manifest_v2.json"
FUTURES_ARCHIVE_DIRECTORY = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "independent_complete"
    / "nse_currency_bhavcopy"
)
FULL_V2_PARAMETERS = (
    PROJECT_ROOT
    / "results"
    / "standard_vg_v2_full"
    / "standard_vg_v2_full_parameters.csv"
)
MARKET_AUDIT_CONFIG = (
    PROJECT_ROOT
    / "results"
    / "market_coherence_audit_v2"
    / "market_coherence_audit_v2_config.json"
)
MARKET_AUDIT_REPORT = (
    PROJECT_ROOT
    / "results"
    / "market_coherence_audit_v2"
    / "market_coherence_audit_v2_report.md"
)

DATA_OUTPUT_DIRECTORY = (
    PROJECT_ROOT / "data" / "processed" / "validated_v3"
)
RESULT_OUTPUT_DIRECTORY = PROJECT_ROOT / "results" / "data_validation_v3"

DATA_OUTPUT_NAMES = {
    "complete_panel": "usdinr_option_panel_forward_v3.csv",
    "primary_panel": "usdinr_option_primary_liquid_otm_v3.csv",
    "robustness_panel": "usdinr_option_settlement_robustness_v3.csv",
    "daily_state": "daily_market_state_v3.csv",
    "futures_matches": "exact_futures_matches_v3.csv",
    "dictionary": "data_dictionary_v3.csv",
    "manifest": "build_manifest_v3.json",
}
RESULT_OUTPUT_NAMES = {
    "filter_counts": "filter_counts_v3.csv",
    "rejections": "option_rejections_v3.csv",
    "date_coverage": "date_coverage_v3.csv",
    "date_expiry_coverage": "date_expiry_coverage_v3.csv",
    "pair_diagnostics": "matched_pair_market_coherence_v3.csv",
    "date_expiry_coherence": "date_expiry_market_coherence_v3.csv",
    "validation_summary": "validation_summary_v3.json",
    "report": "validated_v3_report.md",
}

IMPLEMENTATION_PATHS = (
    PROJECT_ROOT
    / "src"
    / "options_study"
    / "data"
    / "validated_panel_v3.py",
    Path(__file__).resolve(),
    PROJECT_ROOT / "pyproject.toml",
)

PROTECTED_PATHS = (
    PROJECT_ROOT / "src" / "options_study" / "models" / "standard_vg.py",
    PROJECT_ROOT / "data" / "processed" / "independent_complete",
    PROJECT_ROOT / "data" / "processed" / "daily_market_state.csv",
    PROJECT_ROOT / "data" / "processed" / "validated_v2",
    PROJECT_ROOT / "data" / "raw" / "validated_v2",
    FUTURES_ARCHIVE_DIRECTORY,
    PROJECT_ROOT / "results" / "data_validation_v2",
    PROJECT_ROOT / "results" / "market_coherence_audit_v2",
    PROJECT_ROOT / "results" / "standard_vg_v2_pilot",
    PROJECT_ROOT / "results" / "standard_vg_v2_full",
    PROJECT_ROOT / "results" / "standard_vg_final",
)

# Hashes of the protected inputs, recorded before the version-3 build was
# implemented.
EXPECTED_PROTECTED_TREE_HASHES = {
    "src/options_study/models/standard_vg.py": (
        "0bcc07fbb9fada68b4f398d0eae8fd3fb919f8d5b93833771cb3b65436a4bdb2"
    ),
    "data/processed/independent_complete": (
        "c66df08a8a41a5c3d7b3f9d221df8cb15bdcd44808a8142dbb401461a05137bc"
    ),
    "data/processed/daily_market_state.csv": (
        "9455eb3167d35288b5028d81386d688a063454417eaa5e81689a00cec37ca165"
    ),
    "data/processed/validated_v2": (
        "e37f29ac8db10e10049dbeaa07ccd8c3de0226ba903a05398c3ce78848aac89f"
    ),
    "data/raw/validated_v2": (
        "bec8f5a0b11e835a194f7f736773e96b9e11fc22091ee7930d940aa420d2f1f0"
    ),
    "data/raw/independent_complete/nse_currency_bhavcopy": (
        "d223c107f92c7fc2f64ffe58a506ef59f5dc50216c40eec110a054b860bb44fe"
    ),
    "results/data_validation_v2": (
        "38403584a22ab47970df130432935d5702a461d1dc29066353305e144c6c5526"
    ),
    "results/market_coherence_audit_v2": (
        "adcb8e05a12c061c204aa2a680f8f934e861ca8c22f784e61a5b074ced9e8f71"
    ),
    "results/standard_vg_v2_pilot": (
        "4ed616a73d785a002e233e8cac1ee5ea583808c4cbff7e51ef3dd70d8947d5c6"
    ),
    "results/standard_vg_v2_full": (
        "973f7278c4320524fb535ba8774a587074471ff367dc3c3c2abb776bf68c6e32"
    ),
    "results/standard_vg_final": (
        "5bc1991a16c1c29de82e992d80f31452e6a027f1e1c71dce08ca7ed093783138"
    ),
}


def sha256_file(path: Path) -> str:
    """Return the SHA-256 digest of a file."""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def project_relative(path: Path) -> str:
    """Return a portable project-relative POSIX path."""

    return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()


def tree_hash(path: Path) -> tuple[str, int, int]:
    """Hash file content and project-relative path for an immutable tree."""

    if not path.exists():
        raise FileNotFoundError(path)
    files = [path] if path.is_file() else sorted(
        candidate for candidate in path.rglob("*") if candidate.is_file()
    )
    digest = hashlib.sha256()
    byte_count = 0
    for candidate in files:
        relative = project_relative(candidate).encode("utf-8")
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        file_digest = bytes.fromhex(sha256_file(candidate))
        digest.update(file_digest)
        byte_count += candidate.stat().st_size
    return digest.hexdigest(), len(files), byte_count


def protected_tree_snapshot() -> dict[str, dict[str, int | str]]:
    """Hash every protected path with the deterministic tree-hash rule."""

    snapshot: dict[str, dict[str, int | str]] = {}
    for path in PROTECTED_PATHS:
        digest, file_count, byte_count = tree_hash(path)
        snapshot[project_relative(path)] = {
            "sha256": digest,
            "file_count": file_count,
            "byte_count": byte_count,
        }
    return snapshot


def verify_expected_protected_hashes(
    snapshot: dict[str, dict[str, int | str]],
) -> None:
    """Raise if any protected path differs from its recorded hash."""

    observed = {
        path: str(metadata["sha256"]) for path, metadata in snapshot.items()
    }
    if observed != EXPECTED_PROTECTED_TREE_HASHES:
        mismatches = {
            path: {
                "expected": EXPECTED_PROTECTED_TREE_HASHES.get(path),
                "observed": observed.get(path),
            }
            for path in sorted(
                set(observed) | set(EXPECTED_PROTECTED_TREE_HASHES)
            )
            if observed.get(path) != EXPECTED_PROTECTED_TREE_HASHES.get(path)
        }
        raise ValidatedV3Error(
            "protected artifact hash mismatch: "
            + json.dumps(mismatches, sort_keys=True)
        )


def git_output(*arguments: str) -> str:
    result = subprocess.run(
        ["git", *arguments],
        cwd=PROJECT_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def installed_versions() -> dict[str, str]:
    packages = ("numpy", "pandas", "pytest", "ruff", "scipy", "options-study")
    versions: dict[str, str] = {}
    for package in packages:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "not installed"
    return versions


def csv_bytes(frame: pd.DataFrame) -> bytes:
    """Serialize deterministically without relying on locale defaults."""

    output = frame.copy()
    for column in output.columns:
        if pd.api.types.is_datetime64_any_dtype(output[column]):
            output[column] = output[column].dt.strftime("%Y-%m-%d")
    return output.to_csv(
        index=False,
        lineterminator="\n",
        float_format="%.17g",
    ).encode("utf-8")


def json_bytes(value: dict[str, Any]) -> bytes:
    return (
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode("utf-8")


def write_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)


def numeric_distribution(series: pd.Series) -> dict[str, float | int]:
    values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    values = values[np.isfinite(values)]
    if not values.size:
        return {"count": 0}
    return {
        "count": int(values.size),
        "minimum": float(np.min(values)),
        "q25": float(np.quantile(values, 0.25)),
        "median": float(np.median(values)),
        "mean": float(np.mean(values)),
        "q75": float(np.quantile(values, 0.75)),
        "maximum": float(np.max(values)),
    }


def date_expiry_coverage(
    all_rows: pd.DataFrame,
    synchronized: pd.DataFrame,
    primary: pd.DataFrame,
    robustness: pd.DataFrame,
) -> pd.DataFrame:
    """Return row coverage for every validated-v2 date-expiry key."""

    def counts(frame: pd.DataFrame, name: str) -> pd.DataFrame:
        return (
            frame.groupby(FUTURES_KEY, as_index=False)
            .size()
            .rename(columns={"size": name})
        )

    result = counts(all_rows, "validated_v2_rows")
    for frame, name in (
        (synchronized, "exact_futures_matched_rows"),
        (primary, "primary_rows"),
        (robustness, "settlement_robustness_rows"),
    ):
        result = result.merge(
            counts(frame, name),
            on=FUTURES_KEY,
            how="left",
            validate="one_to_one",
        )
    count_columns = [
        "exact_futures_matched_rows",
        "primary_rows",
        "settlement_robustness_rows",
    ]
    result[count_columns] = result[count_columns].fillna(0).astype(int)
    return result.sort_values(FUTURES_KEY, kind="stable").reset_index(drop=True)


def _portable_source_file(value: str) -> str:
    archive, separator, member = str(value).partition("::")
    relative = project_relative(Path(archive))
    return relative + (separator + member if separator else "")


def load_inputs() -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    tuple[Path, ...],
]:
    """Load the version-2 inputs and the matching local futures records."""

    panel = pd.read_csv(V2_PANEL, low_memory=False)
    panel["trade_date"] = pd.to_datetime(panel["trade_date"], errors="raise")
    panel["expiry_date"] = pd.to_datetime(panel["expiry_date"], errors="raise")
    daily_state = pd.read_csv(V2_DAILY_STATE, low_memory=False)
    futures, archive_paths = load_usdinr_futures_history(
        FUTURES_ARCHIVE_DIRECTORY,
        panel["trade_date"].unique(),
    )
    archive_hash_by_date = {
        pd.Timestamp(path.stem.removeprefix("cd_bhavcopy_")).normalize(): (
            sha256_file(path)
        )
        for path in archive_paths
    }
    futures["source_futures_archive_sha256"] = futures["trade_date"].map(
        archive_hash_by_date
    )
    if futures["source_futures_archive_sha256"].isna().any():
        raise ValidatedV3Error("a futures archive hash could not be attached")
    futures["source_futures_file"] = futures[
        "source_futures_file"
    ].map(_portable_source_file)
    return panel, daily_state, futures, archive_paths


def build_daily_state_v3(daily_state_v2: pd.DataFrame) -> pd.DataFrame:
    """Add an explicit spot name without recalculating any state variable."""

    result = daily_state_v2.copy()
    if "state_spot_fbil" in result:
        raise ValidatedV3Error("v2 state unexpectedly has the v3 spot alias")
    spot_index = result.columns.get_loc("spot_usdinr")
    result.insert(spot_index + 1, "state_spot_fbil", result["spot_usdinr"])
    validate_daily_state_clone(daily_state_v2, result)
    return result


def build_summary(
    panel_v2: pd.DataFrame,
    synchronized: pd.DataFrame,
    primary: pd.DataFrame,
    robustness: pd.DataFrame,
    rejections: pd.DataFrame,
    futures_matches: pd.DataFrame,
    date_coverage: pd.DataFrame,
    date_expiry: pd.DataFrame,
    pairs: pd.DataFrame,
    previous_test_dates: pd.DatetimeIndex,
) -> dict[str, Any]:
    """Create the complete deterministic validation summary."""

    feasible = date_coverage.loc[
        date_coverage["supports_preceding_60_eligible_dates"],
        "trade_date",
    ]
    feasible_set = set(pd.to_datetime(feasible))
    previous_set = set(pd.to_datetime(previous_test_dates))
    previous_missing = sorted(previous_set - feasible_set)
    primary_counts = primary.groupby("trade_date").size()
    previous_primary = primary.loc[
        primary["trade_date"].isin(previous_set)
    ]
    feasible_2024 = pd.DatetimeIndex(feasible).year == 2024
    feasible_2024_dates = pd.DatetimeIndex(feasible[feasible_2024])
    pilot_dates = feasible_2024_dates[:3]
    pilot_rows = primary.loc[primary["trade_date"].isin(pilot_dates)]
    full_2024_rows = primary.loc[
        primary["trade_date"].isin(feasible_2024_dates)
    ]
    pair_overall = summarise_pairs(pairs)
    liquid_pairs = pairs.loc[pairs["liquid_pair_both_legs_100"]]
    pair_liquid = summarise_pairs(liquid_pairs)
    march_pairs = pairs.loc[
        pairs["trade_date"].eq(pd.Timestamp("2024-03-22"))
    ]
    march_liquid = march_pairs.loc[
        march_pairs["liquid_pair_both_legs_100"]
    ]
    march_primary = primary.loc[
        primary["trade_date"].eq(pd.Timestamp("2024-03-22"))
    ]
    march_robustness = robustness.loc[
        robustness["trade_date"].eq(pd.Timestamp("2024-03-22"))
    ]

    close_bound_failures = int(
        (~synchronized["close_price_within_futures_forward_bounds"]).sum()
    )
    settlement_bound_failures = int(
        (~synchronized[
            "settlement_price_within_futures_forward_bounds"
        ]).sum()
    )
    primary_date_expiry = set(
        map(tuple, primary[FUTURES_KEY].drop_duplicates().to_numpy())
    )
    robustness_date_expiry = set(
        map(tuple, robustness[FUTURES_KEY].drop_duplicates().to_numpy())
    )
    base_date_expiry = set(
        map(tuple, panel_v2[FUTURES_KEY].drop_duplicates().to_numpy())
    )
    primary_ce = int(primary["option_type"].eq("CE").sum())
    primary_pe = int(primary["option_type"].eq("PE").sum())
    base_ce = int(synchronized["option_type"].eq("CE").sum())
    base_pe = int(synchronized["option_type"].eq("PE").sum())
    maturity_buckets = pd.cut(
        primary["days_to_expiry"],
        bins=(6, 14, 30, 60, 90),
        labels=("7-14", "15-30", "31-60", "61-90"),
        include_lowest=True,
    ).value_counts(sort=False)

    summary: dict[str, Any] = {
        "schema_version": 3,
        "status": "passed",
        "coverage": {
            "validated_v2_rows": int(len(panel_v2)),
            "validated_v2_dates": int(panel_v2["trade_date"].nunique()),
            "validated_v2_date_expiry_keys": int(
                panel_v2[FUTURES_KEY].drop_duplicates().shape[0]
            ),
            "exact_futures_matched_rows": int(len(synchronized)),
            "exact_futures_matched_dates": int(
                synchronized["trade_date"].nunique()
            ),
            "exact_futures_matched_date_expiry_keys": int(
                synchronized[FUTURES_KEY].drop_duplicates().shape[0]
            ),
            "unmatched_option_rows": int(
                (~rejections["filter_v3_exact_futures_match"]).sum()
            ),
            "duplicate_futures_keys_after_audited_parser": int(
                futures_matches.duplicated(FUTURES_KEY).sum()
            ),
            "ambiguous_futures_keys": 0,
            "primary_rows": int(len(primary)),
            "primary_dates": int(primary["trade_date"].nunique()),
            "primary_date_expiry_keys": int(len(primary_date_expiry)),
            "settlement_robustness_rows": int(len(robustness)),
            "settlement_robustness_dates": int(
                robustness["trade_date"].nunique()
            ),
            "settlement_robustness_date_expiry_keys": int(
                len(robustness_date_expiry)
            ),
            "dates_lost_primary": int(
                panel_v2["trade_date"].nunique()
                - primary["trade_date"].nunique()
            ),
            "dates_lost_settlement_robustness": int(
                panel_v2["trade_date"].nunique()
                - robustness["trade_date"].nunique()
            ),
            "date_expiry_keys_lost_primary": int(
                len(base_date_expiry - primary_date_expiry)
            ),
            "date_expiry_keys_lost_settlement_robustness": int(
                len(base_date_expiry - robustness_date_expiry)
            ),
        },
        "bounds": {
            "tolerance_inr": OPTION_TICK_INR,
            "close_forward_bound_failure_rows": close_bound_failures,
            "settlement_forward_bound_failure_rows": (
                settlement_bound_failures
            ),
            "no_price_clipping": True,
        },
        "primary_observations_per_date": numeric_distribution(primary_counts),
        "composition": {
            "validated_v2_ce_rows": base_ce,
            "validated_v2_pe_rows": base_pe,
            "primary_ce_rows": primary_ce,
            "primary_pe_rows": primary_pe,
            "validated_v2_ce_fraction": base_ce / len(synchronized),
            "primary_ce_fraction": primary_ce / len(primary),
            "primary_maturity_days": numeric_distribution(
                primary["days_to_expiry"]
            ),
            "primary_maturity_buckets": {
                str(key): int(value)
                for key, value in maturity_buckets.items()
            },
            "primary_log_forward_moneyness": numeric_distribution(
                primary["log_forward_moneyness_futures_close"]
            ),
            "primary_volume": numeric_distribution(primary["volume"]),
            "primary_open_interest": numeric_distribution(
                primary["open_interest"]
            ),
        },
        "rolling_feasibility": {
            "dates_with_at_least_10_primary_rows": int(
                date_coverage["primary_at_least_10"].sum()
            ),
            "dates_with_valid_lag1_rv20": int(
                date_coverage["valid_lag1_rv20"].sum()
            ),
            "comparison_eligible_dates": int(
                date_coverage["comparison_date_eligible"].sum()
            ),
            "feasible_test_dates_with_60_preceding_eligible_dates": int(
                len(feasible)
            ),
            "earliest_feasible_test_date": (
                pd.Timestamp(feasible.min()).date().isoformat()
            ),
            "latest_feasible_test_date": (
                pd.Timestamp(feasible.max()).date().isoformat()
            ),
            "previous_v2_full_test_date_count": int(len(previous_test_dates)),
            "previous_v2_full_test_dates_all_feasible": not previous_missing,
            "previous_v2_full_test_dates_not_feasible": [
                pd.Timestamp(value).date().isoformat()
                for value in previous_missing
            ],
        },
        "market_coherence": {
            "matched_pair_overall": pair_overall,
            "matched_pair_liquid_both_legs_100": pair_liquid,
            "date_expiry_summary_rows": int(len(date_expiry)),
            "march_22_2024": {
                "primary_rows": int(len(march_primary)),
                "settlement_robustness_rows": int(len(march_robustness)),
                "all_pairs": summarise_pairs(march_pairs),
                "liquid_pairs": summarise_pairs(march_liquid),
                "outlier_label_applied": False,
            },
            "interpretation": (
                "Rate-implied forward misalignment reflects non-synchronous "
                "spot measurement and market basis; it is not identified as a "
                "pure covered-interest-parity violation."
            ),
        },
        "weights": {
            "raw_formula": "log1p(volume) + log1p(open_interest)",
            "primary_pooled_sum": float(
                primary["pooled_liquidity_weight_v3"].sum()
            ),
            "primary_date_balanced_sum": float(
                primary["date_balanced_liquidity_weight_v3"].sum()
            ),
            "primary_minimum_weight": float(
                primary[
                    [
                        "pooled_liquidity_weight_v3",
                        "date_balanced_liquidity_weight_v3",
                    ]
                ].min().min()
            ),
            "settlement_pooled_sum": float(
                robustness["pooled_liquidity_weight_v3"].sum()
            ),
            "settlement_date_balanced_sum": float(
                robustness["date_balanced_liquidity_weight_v3"].sum()
            ),
            "calibration_sample_created": False,
        },
        "estimated_later_experiment_size": {
            "first_three_2024_feasible_dates": [
                value.date().isoformat() for value in pilot_dates
            ],
            "pilot_test_contract_rows": int(len(pilot_rows)),
            "pilot_max_date_balanced_training_rows": int(
                60 * 10 * len(pilot_dates)
            ),
            "all_2024_feasible_test_dates": int(len(feasible_2024_dates)),
            "all_2024_test_contract_rows": int(len(full_2024_rows)),
            "all_2024_max_date_balanced_training_rows": int(
                60 * 10 * len(feasible_2024_dates)
            ),
            "previous_59_test_date_primary_rows": int(len(previous_primary)),
            "full_history_feasible_test_dates": int(len(feasible)),
            "full_history_test_contract_rows": int(
                len(primary.loc[primary["trade_date"].isin(feasible_set)])
            ),
        },
        "information_timing": {
            "india_rate_availability_after_trade_rows": int(
                (
                    pd.to_datetime(
                        synchronized["india_rate_availability_date"]
                    )
                    > synchronized["trade_date"]
                ).sum()
            ),
            "us_rate_availability_after_trade_rows": int(
                (
                    pd.to_datetime(
                        synchronized["us_rate_assumed_availability_date"]
                    )
                    > synchronized["trade_date"]
                ).sum()
            ),
            "state_spot_is_frozen_fbil": True,
            "lagged_state_recalculated": False,
            "futures_is_contemporaneous_valuation_input": True,
        },
    }
    return summary


def _fmt(value: Any, digits: int = 6) -> str:
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.{digits}f}"
    return str(value)


def build_report(
    summary: dict[str, Any],
    filter_counts: pd.DataFrame,
) -> str:
    """Render a concise human-readable validation report."""

    coverage = summary["coverage"]
    rolling = summary["rolling_feasibility"]
    composition = summary["composition"]
    coherence = summary["market_coherence"]
    march = coherence["march_22_2024"]
    overall = coherence["matched_pair_overall"]
    liquid = coherence["matched_pair_liquid_both_legs_100"]
    estimates = summary["estimated_later_experiment_size"]
    bounds = summary["bounds"]
    primary_filter_rows = filter_counts.loc[
        filter_counts["universe"].eq("primary_close")
    ]
    filter_lines = [
        (
            f"| `{row.filter_column}` | {row.failed_individually} | "
            f"{row.rows_after_sequential_filter} |"
        )
        for row in primary_filter_rows.itertuples(index=False)
    ]
    return "\n".join(
        [
            "# Validated-v3 forward-synchronised data report",
            "",
            "## Verdict",
            "",
            "**PASS.** The immutable validated-v3 data foundation was built "
            "from frozen validated-v2 inputs and exact local NSE USD/INR "
            "futures records. No model calibration was run.",
            "",
            "FBIL remains the state-variable spot. The primary option-pricing "
            "forward is the exact same-date, same-expiry NSE futures close; "
            "futures settlement is robustness-only. The rate-implied forward "
            "remains diagnostic.",
            "",
            "## Coverage",
            "",
            f"- Frozen validated-v2 input: {coverage['validated_v2_rows']:,} "
            f"rows, {coverage['validated_v2_dates']} dates and "
            f"{coverage['validated_v2_date_expiry_keys']:,} date-expiry keys.",
            f"- Exact futures matches: "
            f"{coverage['exact_futures_matched_rows']:,} rows "
            f"({coverage['unmatched_option_rows']} unmatched), "
            f"{coverage['duplicate_futures_keys_after_audited_parser']} "
            "post-parser duplicate keys and "
            f"{coverage['ambiguous_futures_keys']} ambiguous keys.",
            f"- Primary liquid-OTM close universe: "
            f"{coverage['primary_rows']:,} rows across "
            f"{coverage['primary_dates']} dates.",
            f"- Settlement robustness universe: "
            f"{coverage['settlement_robustness_rows']:,} rows across "
            f"{coverage['settlement_robustness_dates']} dates.",
            f"- Primary lost {coverage['dates_lost_primary']} dates and "
            f"{coverage['date_expiry_keys_lost_primary']} date-expiry keys; "
            "the date-expiry coverage CSV identifies every loss.",
            "",
            "Primary observations per date: "
            f"min {summary['primary_observations_per_date']['minimum']:.0f}, "
            f"Q1 {summary['primary_observations_per_date']['q25']:.0f}, "
            f"median {summary['primary_observations_per_date']['median']:.0f}, "
            f"mean {summary['primary_observations_per_date']['mean']:.3f}, "
            f"Q3 {summary['primary_observations_per_date']['q75']:.0f}, "
            f"max {summary['primary_observations_per_date']['maximum']:.0f}.",
            "",
            "## Deterministic primary filters",
            "",
            "| Filter | Failed individually | Rows after sequential filter |",
            "| --- | ---: | ---: |",
            *filter_lines,
            "",
            f"Across the complete synchronized panel, "
            f"{bounds['close_forward_bound_failure_rows']:,} close rows and "
            f"{bounds['settlement_forward_bound_failure_rows']:,} settlement "
            "rows fail their corresponding futures-forward bounds with the "
            f"explicit INR {bounds['tolerance_inr']:.4f} tolerance. Prices "
            "were not clipped.",
            "",
            "## Formulas and timing",
            "",
            "- India discount factor: `D_d = exp(-r_india*T)`.",
            "- Primary parity identity: `C - P = D_d*(F-K)`.",
            "- Diagnostic rate forward: "
            "`S_fbil*exp((r_india-r_us)*T)`.",
            "- Primary OTM rule: PE when `K < F_close`; CE when "
            "`K >= F_close`.",
            "- Robustness OTM rule uses the exact futures settlement and "
            "option settlement consistently.",
            "- Test-date futures and discount factors are contemporaneous "
            "valuation inputs. Frozen lagged state variables were copied "
            "without recalculation.",
            "",
            "No India or US selected rate has an assumed availability date "
            "after its option trade date.",
            "",
            "## Rolling feasibility",
            "",
            f"- Dates with at least 10 primary rows: "
            f"{rolling['dates_with_at_least_10_primary_rows']}.",
            f"- Dates with valid lagged RV20: "
            f"{rolling['dates_with_valid_lag1_rv20']}.",
            f"- Comparison-eligible dates: "
            f"{rolling['comparison_eligible_dates']}.",
            f"- Feasible dates with 60 preceding eligible dates: "
            f"{rolling['feasible_test_dates_with_60_preceding_eligible_dates']} "
            f"from {rolling['earliest_feasible_test_date']} through "
            f"{rolling['latest_feasible_test_date']}.",
            f"- All prior {rolling['previous_v2_full_test_date_count']} "
            "Standard VG v2 test dates remain feasible: "
            f"{rolling['previous_v2_full_test_dates_all_feasible']}.",
            "",
            "## Full-history market coherence",
            "",
            f"There are {overall['pair_count']:,} matched call-put pairs, "
            f"including {liquid['pair_count']:,} pairs with both legs meeting "
            "the 100-volume and 100-open-interest rule.",
            "",
            "All pairs:",
            "",
            f"- Close option-forward versus futures-close MAE: "
            f"{overall['close_forward_vs_futures_close_mae']:.6f} INR.",
            f"- Close option-forward versus rate-forward MAE: "
            f"{overall['close_forward_vs_rate_mae']:.6f} INR.",
            f"- Close parity residual versus futures MAE: "
            f"{overall['close_parity_vs_futures_inr_mae']:.6f} INR.",
            "",
            "Liquid pairs:",
            "",
            f"- Close option-forward versus futures-close MAE: "
            f"{liquid['close_forward_vs_futures_close_mae']:.6f} INR.",
            f"- Close option-forward versus rate-forward MAE: "
            f"{liquid['close_forward_vs_rate_mae']:.6f} INR.",
            "",
            "The evidence is described as **rate-implied forward misalignment "
            "reflecting non-synchronous spot measurement and market basis**. "
            "It does not establish a pure covered-interest-parity violation.",
            "",
            "## 2024-03-22",
            "",
            f"The date is retained without an outlier label. It has "
            f"{march['primary_rows']} primary rows, "
            f"{march['settlement_robustness_rows']} robustness rows, "
            f"{march['all_pairs']['pair_count']} matched pairs and "
            f"{march['liquid_pairs']['pair_count']} liquid matched pairs. "
            "For liquid pairs, close option-forward versus futures-close MAE "
            f"is "
            f"{march['liquid_pairs']['close_forward_vs_futures_close_mae']:.6f} "
            "INR, versus "
            f"{march['liquid_pairs']['close_forward_vs_rate_mae']:.6f} INR "
            "against the rate-implied forward.",
            "",
            "## Sample-selection effects",
            "",
            f"The CE share changes from "
            f"{composition['validated_v2_ce_fraction']:.3%} in the synchronized "
            f"v2 parent to {composition['primary_ce_fraction']:.3%} in the "
            "primary universe. The primary filter deliberately removes the "
            "ITM leg, low-volume rows, low-open-interest rows and forward-bound "
            "failures. This narrows strike-side and liquidity coverage and "
            "must be held identical across future models; it was not chosen "
            "using model errors.",
            "",
            "Primary log-forward-moneyness has median "
            f"{composition['primary_log_forward_moneyness']['median']:.6f} "
            "and range "
            f"[{composition['primary_log_forward_moneyness']['minimum']:.6f}, "
            f"{composition['primary_log_forward_moneyness']['maximum']:.6f}].",
            "",
            "## Later-run size estimate (no calibration performed)",
            "",
            f"- Three-date 2024 pilot dates: "
            f"{', '.join(estimates['first_three_2024_feasible_dates'])}; "
            f"{estimates['pilot_test_contract_rows']} test rows and at most "
            f"{estimates['pilot_max_date_balanced_training_rows']:,} total "
            "date-balanced training-row evaluations across three windows.",
            f"- 2024 full run: {estimates['all_2024_feasible_test_dates']} "
            f"dates, {estimates['all_2024_test_contract_rows']:,} test rows "
            f"and at most "
            f"{estimates['all_2024_max_date_balanced_training_rows']:,} "
            "training-row evaluations across windows.",
            f"- Full-history rolling design: "
            f"{estimates['full_history_feasible_test_dates']} feasible dates "
            f"and {estimates['full_history_test_contract_rows']:,} test rows.",
            "",
            "## Limitations",
            "",
            "- Futures and option closes are same-date and same-expiry, but "
            "individual security closes can still be asynchronous or stale.",
            "- The v3 parent inherits the 7-90 day and other validated-v2 "
            "parent-universe restrictions; it does not reconstruct excluded "
            "raw options.",
            "- OTM and liquidity filters create an intentional, documented "
            "selection effect. Settlement is robustness-only.",
            "- No nearest-date, nearest-expiry, interpolation, forward fill, "
            "price clipping or future information was used.",
            "",
            "Validated-v3 supersedes validated-v2 for the next forward-based "
            "pricing experiment, while validated-v2 and all earlier results "
            "remain immutable evidence.",
            "",
        ]
    )


def verify_output_hashes(
    manifest: dict[str, Any],
    *,
    data_directory: Path = DATA_OUTPUT_DIRECTORY,
    result_directory: Path = RESULT_OUTPUT_DIRECTORY,
) -> None:
    """Verify every non-manifest output recorded in a v3 manifest."""

    for relative, expected in manifest["outputs"].items():
        path = PROJECT_ROOT / relative
        if path == data_directory / DATA_OUTPUT_NAMES["manifest"]:
            continue
        if not path.is_file() or sha256_file(path) != expected:
            raise ValidatedV3Error(f"output hash mismatch: {relative}")


def assert_output_directories_absent(
    data_directory: Path = DATA_OUTPUT_DIRECTORY,
    result_directory: Path = RESULT_OUTPUT_DIRECTORY,
) -> None:
    """Raise if any output directory already exists."""

    existing = [
        path for path in (data_directory, result_directory) if path.exists()
    ]
    if existing:
        labels = [
            (
                project_relative(path)
                if path.is_relative_to(PROJECT_ROOT)
                else path.as_posix()
            )
            for path in existing
        ]
        raise ValidatedV3Error(
            "refusing to overwrite existing validated-v3 publication: "
            + ", ".join(labels)
        )


def build() -> dict[str, Any]:
    """Build outputs in staging, validate them, and publish without overwriting."""

    assert_output_directories_absent()
    branch = git_output("branch", "--show-current")
    if branch != "research/sdc-vg-v2":
        raise ValidatedV3Error(f"unexpected branch: {branch}")
    revision = git_output("rev-parse", "HEAD")
    protected_before = protected_tree_snapshot()
    verify_expected_protected_hashes(protected_before)
    started = time.perf_counter()

    panel_v2, daily_v2, futures, archive_paths = load_inputs()
    synchronized, rejections = build_forward_synchronised_panel(
        panel_v2,
        futures,
    )
    primary = add_universe_weights(
        synchronized.loc[synchronized["is_primary_eligible_v3"]].copy()
    )
    robustness = add_universe_weights(
        synchronized.loc[
            synchronized["is_settlement_robustness_eligible_v3"]
        ].copy()
    )
    daily_v3 = build_daily_state_v3(daily_v2)
    filter_counts = build_filter_counts(rejections)
    date_coverage = build_date_coverage(
        panel_v2,
        synchronized,
        primary,
        robustness,
        daily_v3,
    )
    date_expiry = date_expiry_coverage(
        panel_v2,
        synchronized,
        primary,
        robustness,
    )
    pairs = build_matched_pair_diagnostics(synchronized)
    coherence = build_date_expiry_coherence(pairs)
    dictionary = build_data_dictionary()

    used_keys = panel_v2[FUTURES_KEY].drop_duplicates()
    futures_matches = futures.merge(
        used_keys,
        on=FUTURES_KEY,
        how="inner",
        validate="one_to_one",
    ).sort_values(FUTURES_KEY, kind="stable").reset_index(drop=True)
    if len(futures_matches) != len(used_keys):
        raise ValidatedV3Error("exact futures match table is incomplete")
    previous_parameters = pd.read_csv(
        FULL_V2_PARAMETERS,
        usecols=["test_date"],
        parse_dates=["test_date"],
    )
    previous_dates = pd.DatetimeIndex(
        previous_parameters["test_date"].drop_duplicates().sort_values()
    )
    summary = build_summary(
        panel_v2,
        synchronized,
        primary,
        robustness,
        rejections,
        futures_matches,
        date_coverage,
        coherence,
        pairs,
        previous_dates,
    )
    report = build_report(summary, filter_counts)

    if synchronized[OPTION_KEY].duplicated().any():
        raise ValidatedV3Error("complete v3 option keys are not unique")
    if primary[OPTION_KEY].duplicated().any():
        raise ValidatedV3Error("primary v3 option keys are not unique")
    if robustness[OPTION_KEY].duplicated().any():
        raise ValidatedV3Error("robustness v3 option keys are not unique")
    if daily_v3["trade_date"].duplicated().any():
        raise ValidatedV3Error("v3 daily state has duplicate dates")
    if summary["information_timing"][
        "india_rate_availability_after_trade_rows"
    ]:
        raise ValidatedV3Error("future-aligned India rates remain")
    if summary["information_timing"][
        "us_rate_availability_after_trade_rows"
    ]:
        raise ValidatedV3Error("future-aligned US rates remain")

    with tempfile.TemporaryDirectory(
        dir=PROJECT_ROOT,
        prefix=".validated_v3_staging_",
    ) as temporary:
        staging = Path(temporary)
        staged_data = staging / "processed"
        staged_results = staging / "results"
        staged_data.mkdir()
        staged_results.mkdir()
        data_frames = {
            "complete_panel": synchronized,
            "primary_panel": primary,
            "robustness_panel": robustness,
            "daily_state": daily_v3,
            "futures_matches": futures_matches,
            "dictionary": dictionary,
        }
        result_frames = {
            "filter_counts": filter_counts,
            "rejections": rejections,
            "date_coverage": date_coverage,
            "date_expiry_coverage": date_expiry,
            "pair_diagnostics": pairs,
            "date_expiry_coherence": coherence,
        }
        staged_paths: dict[Path, Path] = {}
        for key, frame in data_frames.items():
            final = DATA_OUTPUT_DIRECTORY / DATA_OUTPUT_NAMES[key]
            staged = staged_data / DATA_OUTPUT_NAMES[key]
            write_bytes(staged, csv_bytes(frame))
            staged_paths[final] = staged
        for key, frame in result_frames.items():
            final = RESULT_OUTPUT_DIRECTORY / RESULT_OUTPUT_NAMES[key]
            staged = staged_results / RESULT_OUTPUT_NAMES[key]
            write_bytes(staged, csv_bytes(frame))
            staged_paths[final] = staged
        summary_path = (
            staged_results / RESULT_OUTPUT_NAMES["validation_summary"]
        )
        write_bytes(summary_path, json_bytes(summary))
        staged_paths[
            RESULT_OUTPUT_DIRECTORY
            / RESULT_OUTPUT_NAMES["validation_summary"]
        ] = summary_path
        report_path = staged_results / RESULT_OUTPUT_NAMES["report"]
        write_bytes(report_path, report.encode("utf-8"))
        staged_paths[
            RESULT_OUTPUT_DIRECTORY / RESULT_OUTPUT_NAMES["report"]
        ] = report_path

        protected_after_staging = protected_tree_snapshot()
        if protected_after_staging != protected_before:
            raise ValidatedV3Error("a protected tree changed during v3 build")
        verify_expected_protected_hashes(protected_after_staging)
        output_hashes = {
            project_relative(final): sha256_file(staged)
            for final, staged in sorted(
                staged_paths.items(), key=lambda item: item[0].as_posix()
            )
        }
        direct_input_paths = (
            V2_PANEL,
            V2_DAILY_STATE,
            V2_DICTIONARY,
            V2_MANIFEST,
            FULL_V2_PARAMETERS,
            MARKET_AUDIT_CONFIG,
            MARKET_AUDIT_REPORT,
        )
        manifest: dict[str, Any] = {
            "schema_version": 3,
            "build_timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "git": {
                "revision": revision,
                "branch": branch,
                "status_short_during_build": git_output("status", "--short"),
                "remote_interaction": "none",
                "commit_created": False,
            },
            "runtime": {
                "python": platform.python_version(),
                "implementation": platform.python_implementation(),
                "dependencies": installed_versions(),
                "elapsed_seconds_before_publication": (
                    time.perf_counter() - started
                ),
                "randomness": "none",
            },
            "implementation_hashes": {
                project_relative(path): sha256_file(path)
                for path in IMPLEMENTATION_PATHS
            },
            "inputs": {
                "direct_files": {
                    project_relative(path): sha256_file(path)
                    for path in direct_input_paths
                },
                "nse_futures_archives": {
                    project_relative(path): sha256_file(path)
                    for path in archive_paths
                },
            },
            "outputs": output_hashes,
            "output_manifest_hash_policy": (
                "The manifest omits its own hash because a self-hash is "
                "self-referential. Verify all recorded outputs, then hash the "
                "manifest externally."
            ),
            "publication": {
                "write_once": True,
                "overwrite_policy": (
                    "Fail if either final v3 directory already exists."
                ),
                "raw_archives_duplicated": False,
                "normal_build_command": (
                    ".venv/bin/python scripts/build_validated_panel_v3.py"
                ),
            },
            "data_source_and_matching": {
                "futures_archive_directory": project_relative(
                    FUTURES_ARCHIVE_DIRECTORY
                ),
                "parser_reused": (
                    "options_study.analysis.market_coherence."
                    "parse_usdinr_futures_archive"
                ),
                "matching_key": FUTURES_KEY,
                "matching_rule": (
                    "Exact same trade date and expiry only; no nearest date, "
                    "nearest expiry, interpolation or filling."
                ),
                "source_archive_hash_attached_per_match": True,
                "futures_close_role": "primary pricing forward",
                "futures_settlement_role": "robustness pricing forward only",
                "fbil_role": "frozen state spot and diagnostic provenance",
                "us_rate_role": "diagnostic rate-implied forward only",
            },
            "formulas": {
                "india_discount_factor": "exp(-r_india * T)",
                "rate_implied_forward": (
                    "state_spot_fbil * exp((r_india-r_us) * T)"
                ),
                "forward_parity": "C - P = D_d * (F - K)",
                "call_bounds": "max(D_d*(F-K),0) <= C <= D_d*F",
                "put_bounds": "max(D_d*(K-F),0) <= P <= D_d*K",
                "primary_otm": "PE when K < F_close; CE when K >= F_close",
                "robustness_otm": (
                    "PE when K < F_settlement; CE when K >= F_settlement"
                ),
                "bound_tolerance_inr": OPTION_TICK_INR,
                "raw_liquidity_weight": (
                    "log1p(volume) + log1p(open_interest)"
                ),
                "date_balanced_weight": (
                    "within-date normalized liquidity weight / number of dates"
                ),
            },
            "filters": {
                "primary": list(PRIMARY_FILTERS),
                "settlement_robustness": list(ROBUSTNESS_FILTERS),
                "option_volume_minimum": 100,
                "option_open_interest_minimum": 100,
                "price_clipping": "never",
                "pair_required_for_universe": False,
            },
            "timing": {
                "state_variables": (
                    "Copied unchanged from frozen validated-v2; lagged state "
                    "contains only prior FBIL observations."
                ),
                "futures_and_discount": (
                    "Contemporaneous test-date valuation inputs."
                ),
                "india_rate_availability_rule": (
                    "availability_date <= trade_date"
                ),
                "us_rate_availability_rule": (
                    "assumed_availability_date <= trade_date"
                ),
                "future_information_used": False,
            },
            "row_counts_and_validation": summary,
            "protected_tree_hash_policy": (
                "SHA-256 over sorted project-relative paths and each raw file "
                "SHA-256; paths are length-prefixed with eight big-endian bytes."
            ),
            "protected_tree_hashes_before": protected_before,
            "protected_tree_hashes_after_staging": protected_after_staging,
            "warnings_and_assumptions": [
                (
                    "Rate-implied forward misalignment reflects "
                    "non-synchronous spot measurement and market basis; this "
                    "does not prove a pure covered-interest-parity violation."
                ),
                (
                    "Same-date option and futures closes can remain "
                    "security-level asynchronous or stale."
                ),
                (
                    "The v3 parent inherits the validated-v2 7-90 day and "
                    "other parent-universe restrictions."
                ),
                (
                    "OTM and liquidity filters create documented sample "
                    "selection; no model errors informed selection."
                ),
            ],
        }
        manifest_path = staged_data / DATA_OUTPUT_NAMES["manifest"]
        write_bytes(manifest_path, json_bytes(manifest))

        os.replace(staged_results, RESULT_OUTPUT_DIRECTORY)
        os.replace(staged_data, DATA_OUTPUT_DIRECTORY)

    published_manifest = json.loads(
        (DATA_OUTPUT_DIRECTORY / DATA_OUTPUT_NAMES["manifest"]).read_text(
            encoding="utf-8"
        )
    )
    verify_output_hashes(published_manifest)
    protected_after_publication = protected_tree_snapshot()
    if protected_after_publication != protected_before:
        raise ValidatedV3Error("a protected tree changed during publication")
    verify_expected_protected_hashes(protected_after_publication)
    return published_manifest


def main() -> int:
    try:
        manifest = build()
    except (
        FileNotFoundError,
        OSError,
        subprocess.CalledProcessError,
        ValidatedV3Error,
        ValueError,
    ) as exc:
        print(f"validated-v3 build failed: {exc}", file=sys.stderr)
        return 1
    counts = manifest["row_counts_and_validation"]["coverage"]
    rolling = manifest["row_counts_and_validation"]["rolling_feasibility"]
    print(
        "validated-v3 PASS: "
        f"{counts['exact_futures_matched_rows']} synchronized rows, "
        f"{counts['primary_rows']} primary rows, "
        f"{counts['settlement_robustness_rows']} robustness rows, "
        f"{rolling['feasible_test_dates_with_60_preceding_eligible_dates']} "
        "feasible rolling dates"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
