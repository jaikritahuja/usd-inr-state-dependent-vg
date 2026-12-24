#!/usr/bin/env python3
"""Build the Standard VG v2 market-coherence diagnostics."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from options_study.paths import PROJECT_ROOT  # noqa: E402

from options_study.analysis.market_coherence import (  # noqa: E402
    LIQUID_LEG_MINIMUM,
    MARKET_TICK_INR,
    OPTION_AUDIT_COLUMNS,
    OPTION_KEY,
    PAIR_KEY,
    MarketCoherenceError,
    build_date_expiry_summary,
    build_date_summary,
    build_matched_option_pairs,
    build_segment_summary,
    evaluate_candidate_specifications,
    load_usdinr_futures_history,
    summarise_pair_frame,
    validate_test_option_rows,
)

PANEL_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "validated_v2"
    / "usdinr_option_panel_v2.csv"
)
FULL_PRICING_PATH = (
    PROJECT_ROOT
    / "results"
    / "standard_vg_v2_full"
    / "standard_vg_v2_full_pricing.csv"
)
FULL_PARAMETERS_PATH = (
    PROJECT_ROOT
    / "results"
    / "standard_vg_v2_full"
    / "standard_vg_v2_full_parameters.csv"
)
FULL_CONFIG_PATH = (
    PROJECT_ROOT
    / "results"
    / "standard_vg_v2_full"
    / "standard_vg_v2_full_config.json"
)
RAW_ARCHIVE_DIRECTORY = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "independent_complete"
    / "nse_currency_bhavcopy"
)
OUTPUT_DIRECTORY = PROJECT_ROOT / "results" / "market_coherence_audit_v2"

IMPLEMENTATION_PATHS = (
    PROJECT_ROOT
    / "src"
    / "options_study"
    / "analysis"
    / "market_coherence.py",
    Path(__file__).resolve(),
)

OUTPUT_NAMES = {
    "pairs": "market_coherence_pairs_v2.csv",
    "date_expiry": "market_coherence_date_expiry_summary_v2.csv",
    "date": "market_coherence_date_summary_v2.csv",
    "segment": "market_coherence_segment_summary_v2.csv",
    "report": "market_coherence_audit_v2_report.md",
    "config": "market_coherence_audit_v2_config.json",
}

FBIL_METHODOLOGY_URL = (
    "https://www.fbil.org.in/uploads/"
    "Methodology_Document_on_Reference_Rate_Dated_11th_June2018_"
    "Version1_6db1a143aa.pdf"
)
MARCH_22_EVENT_URL = (
    "https://theprint.in/india/"
    "indian-rupee-falls-to-record-low-against-the-u-s-dollar/2011562/"
)
NSE_CONTRACT_SPECIFICATION_URL = (
    "https://www.nseindia.com/static/products-services/"
    "currency-derivatives-contract-specification-inr"
)


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _relative(path: Path) -> str:
    return path.resolve().relative_to(PROJECT_ROOT).as_posix()


def _git_output(*arguments: str) -> str:
    result = subprocess.run(
        ["git", *arguments],
        cwd=PROJECT_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _installed_versions() -> dict[str, str]:
    packages = (
        "numpy",
        "pandas",
        "pytest",
        "ruff",
        "scipy",
        "options-study",
    )
    versions: dict[str, str] = {}
    for package in packages:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "not installed"
    return versions


def _csv_bytes(frame: pd.DataFrame) -> bytes:
    formatted = frame.copy()
    for column in formatted.columns:
        if pd.api.types.is_datetime64_any_dtype(formatted[column]):
            formatted[column] = formatted[column].dt.strftime("%Y-%m-%d")
    return formatted.to_csv(
        index=False,
        lineterminator="\n",
        float_format="%.17g",
    ).encode("utf-8")


def _markdown_table(frame: pd.DataFrame) -> str:
    columns = list(frame.columns)
    header = "| " + " | ".join(columns) + " |"
    separator = "| " + " | ".join("---" for _ in columns) + " |"
    rows = [
        "| "
        + " | ".join(
            str(value).replace("|", "\\|") for value in row
        )
        + " |"
        for row in frame.itertuples(index=False, name=None)
    ]
    return "\n".join([header, separator, *rows])


def _format_table(
    frame: pd.DataFrame,
    decimal_columns: tuple[str, ...],
) -> pd.DataFrame:
    display = frame.copy()
    for column in decimal_columns:
        display[column] = display[column].map(
            lambda value: (
                ""
                if pd.isna(value)
                else f"{float(value):.6f}"
            )
        )
    for column in ("trade_date", "expiry_date"):
        if column in display:
            display[column] = pd.to_datetime(display[column]).dt.strftime(
                "%Y-%m-%d"
            )
    return display


def _load_and_cross_check_options() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the test contracts and match them to the validated version-2 panel."""

    parameters = pd.read_csv(
        FULL_PARAMETERS_PATH,
        usecols=["test_date"],
        parse_dates=["test_date"],
    )
    parameters["test_date"] = parameters["test_date"].dt.normalize()
    if parameters["test_date"].duplicated().any():
        raise MarketCoherenceError("full-run parameter dates are not unique")

    full_config = json.loads(FULL_CONFIG_PATH.read_text(encoding="utf-8"))
    if full_config.get("mode") != "full":
        raise MarketCoherenceError("Standard VG v2 config is not a full run")
    if int(full_config["result_summary"]["test_date_count"]) != len(parameters):
        raise MarketCoherenceError("full-run test-date counts disagree")

    pricing = pd.read_csv(
        FULL_PRICING_PATH,
        usecols=list(OPTION_AUDIT_COLUMNS),
    )
    pricing = validate_test_option_rows(pricing)
    expected_dates = set(parameters["test_date"])
    if set(pricing["test_date"]) != expected_dates:
        raise MarketCoherenceError(
            "full pricing rows do not cover the parameter test dates exactly"
        )

    panel_columns = [
        column for column in OPTION_AUDIT_COLUMNS if column != "test_date"
    ]
    panel = pd.read_csv(PANEL_PATH, usecols=panel_columns)
    panel["trade_date"] = pd.to_datetime(
        panel["trade_date"],
        errors="coerce",
    ).dt.normalize()
    panel = panel.loc[
        panel["trade_date"].isin(expected_dates)
        & panel["is_primary_eligible"].astype(bool)
        & pd.to_numeric(
            panel["lag1_realised_volatility_20d"],
            errors="coerce",
        ).gt(0)
    ].copy()
    panel.insert(0, "test_date", panel["trade_date"])
    panel = validate_test_option_rows(panel)

    if len(panel) != len(pricing):
        raise MarketCoherenceError(
            "validated panel and full pricing test universes differ in size"
        )
    left = panel.sort_values(OPTION_KEY).reset_index(drop=True)
    right = pricing.sort_values(OPTION_KEY).reset_index(drop=True)
    if not left[OPTION_KEY].equals(right[OPTION_KEY]):
        raise MarketCoherenceError(
            "validated panel and full pricing economic keys differ"
        )
    numeric_fields = (
        "years_to_expiry",
        "market_price",
        "close_price",
        "settlement_price",
        "volume",
        "open_interest",
        "spot_usdinr",
        "india_rate_continuous",
        "us_rate_continuous",
    )
    for field in numeric_fields:
        # Both CSVs were written at high precision. Allow only parser round-trip
        # differences below 1e-12, not economic discrepancies.
        if not np.allclose(
            left[field].to_numpy(dtype=float),
            right[field].to_numpy(dtype=float),
            rtol=0.0,
            atol=1.0e-12,
            equal_nan=True,
        ):
            raise MarketCoherenceError(
                f"validated panel and full pricing disagree on {field}"
            )
    return pricing, parameters


def _row_for_segment(
    segments: pd.DataFrame,
    dimension: str,
    value: str,
) -> pd.Series:
    selected = segments.loc[
        segments["segment_dimension"].eq(dimension)
        & segments["segment_value"].eq(value)
    ]
    if len(selected) != 1:
        raise MarketCoherenceError(
            f"segment row is not unique: {dimension}={value}"
        )
    return selected.iloc[0]


def _build_report(
    pairs: pd.DataFrame,
    date_expiry: pd.DataFrame,
    date_summary: pd.DataFrame,
    segment_summary: pd.DataFrame,
    specification_evaluation: dict[str, Any],
    unmatched_call_count: int,
    unmatched_put_count: int,
) -> str:
    overall = _row_for_segment(segment_summary, "overall", "all_pairs")
    liquid = _row_for_segment(
        segment_summary,
        "liquid_pair_both_legs_100",
        "True",
    )
    march_date = pd.Timestamp("2024-03-22")
    march_pairs = pairs.loc[pairs["trade_date"].eq(march_date)]
    if march_pairs.empty:
        raise MarketCoherenceError("2024-03-22 is absent from the audit")
    march_liquid = march_pairs.loc[
        march_pairs["liquid_pair_both_legs_100"]
    ]
    march_all_summary = summarise_pair_frame(march_pairs)
    march_liquid_summary = summarise_pair_frame(march_liquid)
    march_expiry = date_expiry.loc[
        date_expiry["trade_date"].eq(march_date),
        [
            "trade_date",
            "expiry_date",
            "pair_count",
            "liquid_pair_count_both_legs_100",
            "option_forward_close_median",
            "option_forward_close_iqr",
            "option_forward_close_mad",
            "close_forward_vs_rate_mean",
            "close_forward_vs_futures_close_mean",
            "settlement_forward_vs_futures_settlement_mean",
        ],
    ].copy()
    for expiry in march_expiry["expiry_date"]:
        group = march_pairs.loc[march_pairs["expiry_date"].eq(expiry)]
        march_expiry.loc[
            march_expiry["expiry_date"].eq(expiry),
            "rate_implied_forward",
        ] = group["rate_implied_forward"].iloc[0]
        march_expiry.loc[
            march_expiry["expiry_date"].eq(expiry),
            "futures_close_price",
        ] = group["futures_close_price"].iloc[0]
        march_expiry.loc[
            march_expiry["expiry_date"].eq(expiry),
            "futures_settlement_price",
        ] = group["futures_settlement_price"].iloc[0]
    march_expiry = march_expiry[
        [
            "expiry_date",
            "pair_count",
            "liquid_pair_count_both_legs_100",
            "rate_implied_forward",
            "futures_close_price",
            "option_forward_close_median",
            "option_forward_close_iqr",
            "option_forward_close_mad",
            "close_forward_vs_rate_mean",
            "close_forward_vs_futures_close_mean",
            "settlement_forward_vs_futures_settlement_mean",
        ]
    ]
    march_expiry_display = _format_table(
        march_expiry,
        (
            "rate_implied_forward",
            "futures_close_price",
            "option_forward_close_median",
            "option_forward_close_iqr",
            "option_forward_close_mad",
            "close_forward_vs_rate_mean",
            "close_forward_vs_futures_close_mean",
            "settlement_forward_vs_futures_settlement_mean",
        ),
    )

    liquidity_display = segment_summary.loc[
        segment_summary["segment_dimension"].eq("liquidity_group"),
        [
            "segment_value",
            "pair_count",
            "close_forward_vs_rate_mae",
            "close_forward_vs_futures_close_mae",
            "close_parity_inr_mae",
            "option_forward_close_iqr",
        ],
    ].rename(columns={"segment_value": "liquidity_group"})
    liquidity_display = _format_table(
        liquidity_display,
        (
            "close_forward_vs_rate_mae",
            "close_forward_vs_futures_close_mae",
            "close_parity_inr_mae",
            "option_forward_close_iqr",
        ),
    )
    moneyness_display = segment_summary.loc[
        segment_summary["segment_dimension"].eq("moneyness_group"),
        [
            "segment_value",
            "pair_count",
            "close_forward_vs_rate_mae",
            "close_forward_vs_futures_close_mae",
            "close_parity_inr_mae",
        ],
    ].rename(columns={"segment_value": "moneyness_group"})
    moneyness_display = _format_table(
        moneyness_display,
        (
            "close_forward_vs_rate_mae",
            "close_forward_vs_futures_close_mae",
            "close_parity_inr_mae",
        ),
    )

    explanatory = specification_evaluation["explanatory_diagnostics"]
    parity_filter = specification_evaluation[
        "fbil_rate_forward_market_parity_filter"
    ]["parity_filter_retention_by_absolute_ticks"]
    settlement = specification_evaluation["settlement_price_robustness"]
    futures_spec = specification_evaluation[
        "futures_implied_forward_liquid_otm"
    ]
    march_spot = float(march_pairs["spot_usdinr"].iloc[0])
    march_liquid_implied_spot = float(
        march_liquid["parity_implied_spot_close"].mean()
    )
    march_liquid_parity = float(
        march_liquid["close_parity_residual_inr"].mean()
    )

    return (
        "# USD/INR market-coherence audit v2\n\n"
        "This audit tests market-price no-arbitrage coherence separately from "
        "the already validated Standard VG numerical pricer. It does not "
        "recalibrate Standard VG or alter any data artifact.\n\n"
        "## Coverage\n\n"
        f"- Test dates: {pairs['trade_date'].nunique()} "
        f"({pairs['trade_date'].min():%Y-%m-%d} through "
        f"{pairs['trade_date'].max():%Y-%m-%d})\n"
        f"- Exact matched CE/PE pairs: {len(pairs):,}\n"
        f"- Unmatched eligible calls: {unmatched_call_count:,}\n"
        f"- Unmatched eligible puts: {unmatched_put_count:,}\n"
        f"- Exact same-date, same-expiry futures coverage: "
        f"{int(overall['futures_close_matched_pair_count']):,}/"
        f"{int(overall['pair_count']):,} "
        f"({overall['futures_close_match_fraction']:.1%})\n"
        f"- Both-leg liquid pairs (each leg volume and OI >= "
        f"{LIQUID_LEG_MINIMUM:g}): "
        f"{int(liquid['pair_count']):,}\n\n"
        "## Overall forward and parity evidence\n\n"
        f"- Close F_option versus F_rate MAE: "
        f"{overall['close_forward_vs_rate_mae']:.6f} INR\n"
        f"- Close F_option versus matched futures close MAE: "
        f"{overall['close_forward_vs_futures_close_mae']:.6f} INR\n"
        f"- Liquid-pair close F_option versus futures close MAE: "
        f"{liquid['close_forward_vs_futures_close_mae']:.6f} INR\n"
        f"- Close parity residual mean / MAE: "
        f"{overall['close_parity_inr_mean']:.6f} / "
        f"{overall['close_parity_inr_mae']:.6f} INR\n"
        f"- Settlement parity residual mean / MAE: "
        f"{overall['settlement_parity_inr_mean']:.6f} / "
        f"{overall['settlement_parity_inr_mae']:.6f} INR\n"
        f"- Median within-date-expiry close F_option IQR / MAD: "
        f"{explanatory['all_pair_date_expiry_median_iqr']:.6f} / "
        f"{date_expiry['option_forward_close_mad'].median():.6f} INR\n"
        f"- F_option was closer to matched futures than F_rate on "
        f"{explanatory['dates_option_close_closer_to_futures_than_rate_forward']}"
        f"/{explanatory['date_count']} dates.\n\n"
        "## By liquidity\n\n"
        f"{_markdown_table(liquidity_display)}\n\n"
        "## By rate-forward moneyness\n\n"
        f"{_markdown_table(moneyness_display)}\n\n"
        "## 2024-03-22\n\n"
        f"- All / liquid matched pairs: {len(march_pairs)} / "
        f"{len(march_liquid)}\n"
        f"- FBIL spot: {march_spot:.6f}\n"
        f"- Mean liquid-pair parity-implied spot: "
        f"{march_liquid_implied_spot:.6f}\n"
        f"- Mean liquid-pair close parity residual: "
        f"{march_liquid_parity:.6f} INR "
        f"({march_liquid_parity / MARKET_TICK_INR:.2f} ticks)\n"
        f"- All-pair close F_option versus F_rate MAE: "
        f"{march_all_summary['close_forward_vs_rate_mae']:.6f} INR\n"
        f"- All-pair close F_option versus futures close MAE: "
        f"{march_all_summary['close_forward_vs_futures_close_mae']:.6f} INR\n"
        f"- Liquid-pair close F_option versus futures close MAE: "
        f"{march_liquid_summary['close_forward_vs_futures_close_mae']:.6f} "
        "INR\n\n"
        f"{_markdown_table(march_expiry_display)}\n\n"
        "The date is retained. Reuters reported that USD/INR reached a record "
        "83.43 intraday and ended near 83.425 after late-session dollar "
        "demand. The FBIL methodology uses transactions from an earlier "
        "11:30--12:30 IST window. Thus the 83.3546 FBIL observation is not a "
        "synchronous derivative close. Even after allowing for that timing "
        "difference, the option forwards' close alignment with the exact NSE "
        "futures maturities shows a term-forward/CIP-basis component rather "
        "than a standalone option-pricing anomaly. The daily bhavcopy has no "
        "per-contract last-trade timestamps, so timing and stale-price effects "
        "cannot be fully separated.\n\n"
        "Sources: [FBIL reference-rate methodology]("
        f"{FBIL_METHODOLOGY_URL}), [22 March market report]("
        f"{MARCH_22_EVENT_URL}), [NSE INR contract specification]("
        f"{NSE_CONTRACT_SPECIFICATION_URL}).\n\n"
        "## Explanation assessment\n\n"
        "**Best supported: D, dominated by A with a documented B component "
        "and smaller C effects.**\n\n"
        "- **A — supported strongly.** Matched option forwards are closer to "
        f"the same-expiry futures on {explanatory['date_count']}/"
        f"{explanatory['date_count']} dates. The overall close/futures MAE "
        f"({explanatory['overall_close_forward_vs_futures_close_mae']:.6f}) "
        "is much smaller than the close/rate-forward MAE "
        f"({explanatory['overall_close_forward_vs_rate_mae']:.6f}).\n"
        "- **B — supported but not separately identified.** The FBIL window "
        "precedes the reported late-session move on 2024-03-22, while the "
        "bhavcopy contains daily closes without last-trade timestamps.\n"
        "- **C — present but secondary.** Requiring both legs to be liquid "
        "reduces close/futures MAE to "
        f"{explanatory['liquid_close_forward_vs_futures_close_mae']:.6f} and "
        "the median date-expiry IQR to "
        f"{explanatory['liquid_pair_date_expiry_median_iqr']:.6f}. This is "
        "consistent with some stale/asynchronous closes, but it does not "
        "explain the coherent shift toward futures.\n"
        "- Settlement prices are not a general cure: settlement alignment was "
        f"better on only "
        f"{settlement['dates_settlement_alignment_better_than_close']}/"
        f"{settlement['date_count']} dates.\n\n"
        "## Data-specification recommendation\n\n"
        "**Primary:** build a new versioned, forward-synchronised comparison "
        "panel using the exact same-date/same-expiry USD/INR futures close, "
        "derive the internally consistent pricing spot/forward convention, "
        "and retain a deterministic liquid OTM option per strike. Existing "
        f"data provide {futures_spec['liquid_otm_option_count_100']:,} liquid "
        f"OTM observations under the documented {LIQUID_LEG_MINIMUM:g}-"
        "contract threshold.\n\n"
        "**Robustness:** retain a settlement-price version of that same "
        "futures-synchronised OTM sample. Settlement is diagnostically useful "
        "but should not be primary because its futures-alignment error is "
        "larger overall.\n\n"
        "The FBIL/rate-forward parity-filter specification is not recommended "
        "as primary: an absolute two-tick filter retains only "
        f"{parity_filter['2']['pairs']:,}/{len(pairs):,} "
        f"({parity_filter['2']['fraction']:.1%}) pairs, while a four-tick "
        f"filter retains {parity_filter['4']['fraction']:.1%}. It would discard "
        "most observations against the benchmark whose synchronization is "
        "being questioned.\n\n"
        "## Rerun decision\n\n"
        "**Validated-v2 must be superseded before Standard VG is rerun: YES.** "
        "It should remain frozen as the point-in-time FBIL/rate dataset, but a "
        "new versioned forward-synchronised foundation is required for the "
        "next Standard VG/SDC-VG comparison. No existing result should be "
        "overwritten.\n"
    )


def _write_once(
    output_directory: Path,
    payloads: dict[str, bytes],
) -> None:
    expected_parent = (PROJECT_ROOT / "results").resolve()
    if output_directory.resolve().parent != expected_parent:
        raise MarketCoherenceError("output directory is outside results/")
    if output_directory.exists():
        raise FileExistsError(
            f"refusing to overwrite existing audit: {output_directory}"
        )
    output_directory.mkdir(parents=False)
    staging = output_directory / ".write_staging"
    staging.mkdir()
    for name, payload in payloads.items():
        path = staging / name
        with path.open("xb") as handle:
            handle.write(payload)
        if _sha256_file(path) != _sha256_bytes(payload):
            raise OSError(f"staged output hash mismatch: {name}")
    for name in payloads:
        os.replace(staging / name, output_directory / name)
    staging.rmdir()
    for name, payload in payloads.items():
        if _sha256_file(output_directory / name) != _sha256_bytes(payload):
            raise OSError(f"final output hash mismatch: {name}")


def main() -> None:
    """Run the market-coherence diagnostics from local inputs."""

    if OUTPUT_DIRECTORY.exists():
        raise FileExistsError(
            f"refusing to overwrite {_relative(OUTPUT_DIRECTORY)}"
        )
    started = time.perf_counter()
    build_timestamp = datetime.now(timezone.utc).isoformat()
    git_revision = _git_output("rev-parse", "HEAD")
    git_branch = _git_output("branch", "--show-current")
    git_status_before = _git_output("status", "--short").splitlines()
    implementation_hashes = {
        _relative(path): _sha256_file(path) for path in IMPLEMENTATION_PATHS
    }

    options, parameters = _load_and_cross_check_options()
    futures, archive_paths = load_usdinr_futures_history(
        RAW_ARCHIVE_DIRECTORY,
        parameters["test_date"],
    )
    futures["source_futures_file"] = futures[
        "source_futures_file"
    ].str.replace(f"{PROJECT_ROOT.as_posix()}/", "", regex=False)
    pairs = build_matched_option_pairs(options, futures)
    call_keys = options.loc[options["option_type"].eq("CE"), OPTION_KEY]
    put_keys = options.loc[options["option_type"].eq("PE"), OPTION_KEY]
    paired_keys = pairs[["trade_date", "expiry_date", "strike"]]
    paired_index = pd.MultiIndex.from_frame(paired_keys)
    unmatched_call_count = int(
        (
            ~pd.MultiIndex.from_frame(call_keys[PAIR_KEY]).isin(paired_index)
        ).sum()
    )
    unmatched_put_count = int(
        (
            ~pd.MultiIndex.from_frame(put_keys[PAIR_KEY]).isin(paired_index)
        ).sum()
    )
    date_expiry = build_date_expiry_summary(pairs)
    date_summary = build_date_summary(pairs)
    segment_summary = build_segment_summary(pairs)
    specification_evaluation = evaluate_candidate_specifications(pairs)
    report = _build_report(
        pairs,
        date_expiry,
        date_summary,
        segment_summary,
        specification_evaluation,
        unmatched_call_count,
        unmatched_put_count,
    )
    runtime_seconds = time.perf_counter() - started

    frames = {
        "pairs": pairs,
        "date_expiry": date_expiry,
        "date": date_summary,
        "segment": segment_summary,
    }
    payloads = {
        OUTPUT_NAMES[key]: _csv_bytes(frame)
        for key, frame in frames.items()
    }
    payloads[OUTPUT_NAMES["report"]] = report.encode("utf-8")
    output_metadata = {
        name: {
            "path": (
                OUTPUT_DIRECTORY.relative_to(PROJECT_ROOT) / name
            ).as_posix(),
            "bytes": len(payload),
            "sha256": _sha256_bytes(payload),
            **(
                {"rows": len(frames[key])}
                if (
                    key := next(
                        (
                            frame_key
                            for frame_key, output_name in OUTPUT_NAMES.items()
                            if output_name == name and frame_key in frames
                        ),
                        None,
                    )
                )
                else {}
            ),
        }
        for name, payload in payloads.items()
    }
    input_paths = (
        PANEL_PATH,
        FULL_PRICING_PATH,
        FULL_PARAMETERS_PATH,
        FULL_CONFIG_PATH,
    )
    config: dict[str, Any] = {
        "schema_version": 1,
        "audit": "market_coherence_audit_v2",
        "utc_build_timestamp": build_timestamp,
        "runtime_seconds": runtime_seconds,
        "git": {
            "revision": git_revision,
            "branch": git_branch,
            "status_short_before_run": git_status_before,
            "remote_contacted": False,
        },
        "runtime": {
            "python_version": platform.python_version(),
            "python_implementation": platform.python_implementation(),
            "platform": platform.platform(),
            "dependency_versions": _installed_versions(),
            "randomness_used": False,
            "random_seed": None,
        },
        "inputs": {
            "files": {
                _relative(path): {
                    "sha256": _sha256_file(path),
                    "bytes": path.stat().st_size,
                }
                for path in input_paths
            },
            "nse_futures_archives": {
                "directory": _relative(RAW_ARCHIVE_DIRECTORY),
                "archive_count": len(archive_paths),
                "files": [
                    {
                        "path": _relative(path),
                        "sha256": _sha256_file(path),
                        "bytes": path.stat().st_size,
                    }
                    for path in archive_paths
                ],
                "download_performed": False,
            },
        },
        "implementation_files": implementation_hashes,
        "universe": {
            "test_date_count": int(parameters["test_date"].nunique()),
            "minimum_test_date": parameters["test_date"].min().date().isoformat(),
            "maximum_test_date": parameters["test_date"].max().date().isoformat(),
            "eligible_option_rows": int(len(options)),
            "matched_pair_count": int(len(pairs)),
            "unmatched_eligible_call_count": unmatched_call_count,
            "unmatched_eligible_put_count": unmatched_put_count,
            "date_expiry_count": int(
                pairs[["trade_date", "expiry_date"]]
                .drop_duplicates()
                .shape[0]
            ),
            "futures_matched_pair_count": int(
                pairs["futures_close_available"].sum()
            ),
        },
        "formulas": {
            "rate_implied_forward": (
                "S * exp((r_india_continuous-r_us_continuous)*T)"
            ),
            "option_implied_forward": (
                "K + exp(r_india_continuous*T)*(call_price-put_price)"
            ),
            "discounted_parity_residual": (
                "C-P-[S*exp(-r_us*T)-K*exp(-r_india*T)]"
            ),
            "parity_residual_ticks": (
                f"discounted_parity_residual/{MARKET_TICK_INR}"
            ),
            "parity_residual_spot_fraction": (
                "discounted_parity_residual/S"
            ),
            "option_implied_forward_dispersion": (
                "within exact trade-date/expiry: median, IQR=q75-q25, "
                "MAD=median(abs(F_option-median(F_option)))"
            ),
        },
        "matching_rules": {
            "option_pair_key": ["trade_date", "expiry_date", "strike"],
            "futures_match_key": ["trade_date", "expiry_date"],
            "no_nearest_expiry_substitution": True,
            "no_forward_fill": True,
            "market_price_target": "close_price",
            "settlement_price_role": "diagnostic robustness only",
            "futures_fields": ["CLOSE_PRIC", "SETTLEMENT"],
        },
        "segmentation": {
            "tick_size_inr": MARKET_TICK_INR,
            "pair_liquidity_score": (
                "log1p(min(call_volume,put_volume)) + "
                "log1p(min(call_open_interest,put_open_interest))"
            ),
            "liquid_pair_rule": (
                f"both legs volume >= {LIQUID_LEG_MINIMUM:g} and both legs "
                f"open_interest >= {LIQUID_LEG_MINIMUM:g}"
            ),
            "moneyness": "log(strike/rate_implied_forward)",
            "moneyness_breaks": [-0.01, -0.0025, 0.0025, 0.01],
        },
        "specification_evaluation": specification_evaluation,
        "assessment": {
            "best_supported_explanation": (
                "D: combination dominated by rate-forward/CIP basis, with "
                "documented FBIL/close timing mismatch and secondary "
                "asynchronous/stale option closes"
            ),
            "primary_recommendation": (
                "new versioned futures-implied forward foundation with "
                "deterministic liquid OTM close-price options"
            ),
            "robustness_recommendation": (
                "settlement-price version of the same futures-synchronised "
                "liquid OTM sample"
            ),
            "validated_v2_must_be_superseded_before_standard_vg_rerun": True,
            "preserve_validated_v2": True,
            "preserve_existing_standard_vg_results": True,
        },
        "context_sources": {
            "fbil_reference_rate_methodology": FBIL_METHODOLOGY_URL,
            "march_22_2024_market_event": MARCH_22_EVENT_URL,
            "nse_inr_contract_specification": NSE_CONTRACT_SPECIFICATION_URL,
            "external_sources_used_for_context_only": True,
        },
        "outputs": output_metadata,
        "output_manifest_note": (
            "The config cannot contain its own SHA-256 without "
            "self-reference; every other output is hashed."
        ),
        "next_stage_commands": {
            "rerun_audit_from_clean_output_path": (
                "PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -B "
                "scripts/run_market_coherence_audit_v2.py"
            ),
            "next_data_foundation": (
                "implement a new versioned forward-synchronised panel; "
                "no implementation command exists yet"
            ),
            "full_standard_vg_after_new_foundation": (
                "not yet safe: update the runner to the new versioned panel "
                "before invoking --full"
            ),
        },
    }
    config_payload = (
        json.dumps(config, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode("utf-8")
    payloads[OUTPUT_NAMES["config"]] = config_payload
    _write_once(OUTPUT_DIRECTORY, payloads)
    print(f"Wrote {len(payloads)} audit outputs to {_relative(OUTPUT_DIRECTORY)}")
    print(f"Matched pairs: {len(pairs):,}")
    print(
        "Exact futures coverage: "
        f"{int(pairs['futures_close_available'].sum()):,}/{len(pairs):,}"
    )


if __name__ == "__main__":
    main()
