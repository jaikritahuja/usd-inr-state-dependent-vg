#!/usr/bin/env python3
"""Run the Standard VG v2 rolling experiment.

With no arguments the script runs the first three eligible 2024 test dates.
``--full`` runs the complete 2024 period. In both modes the pricer
validation must pass before calibration starts, every rolling window must
contain exactly 60 preceding eligible dates, and an existing result
directory is never overwritten.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import subprocess
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from options_study.paths import PROJECT_ROOT  # noqa: E402

from options_study.models.standard_vg_v2 import (  # noqa: E402
    CalibrationConfig,
    ParameterBounds,
    SIGNED_ERROR_CONVENTION,
    StandardVGV2Error,
    VGParameters,
    add_calibration_weights,
    calculate_error_metrics,
    calibrate_standard_vg_v2,
    deterministic_multistarts,
    eligible_comparison_dates,
    first_pilot_test_dates,
    load_validated_v2_panel,
    price_standard_vg_v2,
    select_date_balanced_sample,
    select_training_dates,
)
from options_study.models.vg_pricing import (  # noqa: E402
    COSConfig,
    OracleConfig,
    VGPricingError,
    carr_madan_vg_price,
    cos_vg_prices,
)
from options_study.models.vg_validation import (  # noqa: E402
    BOUND_TOLERANCE,
    CANDIDATE_TERM_COUNTS,
    CANDIDATE_TRUNCATION_LEVELS,
    COS_ORACLE_ABSOLUTE_TOLERANCE,
    HIGHER_ORDER_COS_CONFIG,
    PARITY_TOLERANCE,
    PRODUCTION_COS_CONFIG,
    PRODUCTION_CHANGE_TOLERANCE,
    WIDER_INTERVAL_COS_CONFIG,
    run_vg_pricer_validation,
)

PANEL_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "validated_v2"
    / "usdinr_option_panel_v2.csv"
)
PILOT_OUTPUT_DIRECTORY = (
    PROJECT_ROOT / "results" / "standard_vg_v2_pilot"
)
FULL_OUTPUT_DIRECTORY = PROJECT_ROOT / "results" / "standard_vg_v2_full"
IMPLEMENTATION_PATHS = (
    PROJECT_ROOT / "src" / "options_study" / "models" / "vg_pricing.py",
    PROJECT_ROOT / "src" / "options_study" / "models" / "vg_validation.py",
    PROJECT_ROOT
    / "src"
    / "options_study"
    / "models"
    / "standard_vg_v2.py",
    Path(__file__).resolve(),
)

WINDOW_SIZE = 60
MAX_CONTRACTS_PER_TRAINING_DATE = 10
PILOT_DATE_COUNT = 3
EXPERIMENT_YEAR = 2024
ORACLE_CONTRACTS_PER_TEST_DATE = 3
COS_ORACLE_SIGNED_DIFFERENCE_CONVENTION = (
    "COS price - adaptive-oracle price; positive means COS exceeds the oracle "
    "and negative means COS is below the oracle"
)
PILOT_IDENTIFICATION_CONCLUSION = (
    "No material identification instability was found on the three pilot "
    "dates; this conclusion does not extend to the full 2024 period."
)


def parse_arguments() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(
        description=(
            "Run the validated three-date Standard VG v2 pilot. Use --full "
            "only for the later complete 2024 experiment."
        )
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help=(
            "Run every eligible 2024 date instead of the default three-date "
            "pilot and write to results/standard_vg_v2_full/."
        ),
    )
    return parser.parse_args()


def _git_output(*arguments: str) -> str:
    """Return the output of a local Git command."""

    result = subprocess.run(
        ["git", *arguments],
        cwd=PROJECT_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _project_relative(path: Path) -> str:
    return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()


def _installed_versions() -> dict[str, str]:
    names = (
        "beautifulsoup4",
        "matplotlib",
        "numpy",
        "pandas",
        "requests",
        "scipy",
        "pytest",
        "ruff",
        "options-study",
    )
    versions: dict[str, str] = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "not-installed"
    return versions


def _iso_date(value: Any) -> str:
    return pd.Timestamp(value).date().isoformat()


def _all_full_test_dates(
    panel: pd.DataFrame,
    eligible_dates: pd.DatetimeIndex,
) -> tuple[pd.Timestamp, ...]:
    """Return every 2024 universe date with a complete preceding window."""

    available = set(panel["trade_date"].unique())
    selected: list[pd.Timestamp] = []
    for candidate in eligible_dates[eligible_dates.year == EXPERIMENT_YEAR]:
        try:
            select_training_dates(
                eligible_dates,
                candidate,
                window_size=WINDOW_SIZE,
            )
        except StandardVGV2Error:
            continue
        if candidate.to_datetime64() in available:
            selected.append(pd.Timestamp(candidate))
    if not selected:
        raise StandardVGV2Error(
            f"no eligible {EXPERIMENT_YEAR} dates have complete windows"
        )
    return tuple(selected)


def _assert_window(
    panel: pd.DataFrame,
    test_date: pd.Timestamp,
    training_dates: tuple[pd.Timestamp, ...],
) -> None:
    """Raise if a rolling split uses information after the test date."""

    if len(training_dates) != WINDOW_SIZE:
        raise StandardVGV2Error("rolling window does not contain 60 dates")
    if len(set(training_dates)) != WINDOW_SIZE:
        raise StandardVGV2Error("rolling training dates are not unique")
    if any(date >= test_date for date in training_dates):
        raise StandardVGV2Error("test or future date entered calibration")
    training_rows = panel.loc[panel["trade_date"].isin(training_dates)]
    test_rows = panel.loc[panel["trade_date"].eq(test_date)]
    if training_rows.empty or test_rows.empty:
        raise StandardVGV2Error("rolling split has no training or test rows")
    overlap = set(training_rows["validated_panel_row_number"]).intersection(
        test_rows["validated_panel_row_number"]
    )
    if overlap:
        raise StandardVGV2Error(
            "the same validated-panel observation entered training and test"
        )


def _normalised_option_types(values: pd.Series) -> np.ndarray:
    labels = values.astype(str).str.strip().str.upper()
    normalised = labels.map(
        {
            "C": "call",
            "CALL": "call",
            "CE": "call",
            "P": "put",
            "PUT": "put",
            "PE": "put",
        }
    )
    if normalised.isna().any():
        raise StandardVGV2Error("invalid option type in priced output")
    return normalised.to_numpy()


def _add_price_validation(
    priced: pd.DataFrame,
    parameters: VGParameters,
    cos_config: COSConfig,
) -> pd.DataFrame:
    """Append bound and parity checks for every priced row."""

    checked = priced.copy()
    spot = checked["spot_usdinr"].to_numpy(dtype=float)
    strike = checked["strike"].to_numpy(dtype=float)
    maturity = checked["years_to_expiry"].to_numpy(dtype=float)
    domestic = checked["india_rate_continuous"].to_numpy(dtype=float)
    foreign = checked["us_rate_continuous"].to_numpy(dtype=float)
    kinds = _normalised_option_types(checked["option_type"])
    discounted_spot = spot * np.exp(-foreign * maturity)
    discounted_strike = strike * np.exp(-domestic * maturity)
    parity = discounted_spot - discounted_strike
    lower = np.where(
        kinds == "call",
        np.maximum(parity, 0.0),
        np.maximum(-parity, 0.0),
    )
    upper = np.where(kinds == "call", discounted_spot, discounted_strike)
    prices = checked["model_price"].to_numpy(dtype=float)
    bound_violation = np.maximum.reduce(
        [lower - prices, prices - upper, np.zeros(len(checked))]
    )

    market_arguments = (spot, strike, maturity, domestic, foreign)
    calls = np.asarray(
        cos_vg_prices(
            *market_arguments,
            np.repeat("call", len(checked)),
            parameters.sigma,
            parameters.theta,
            parameters.nu,
            config=cos_config,
        ),
        dtype=float,
    )
    puts = np.asarray(
        cos_vg_prices(
            *market_arguments,
            np.repeat("put", len(checked)),
            parameters.sigma,
            parameters.theta,
            parameters.nu,
            config=cos_config,
        ),
        dtype=float,
    )
    parity_residual = np.abs(calls - puts - parity)
    matching_side = np.where(kinds == "call", calls, puts)
    side_difference = np.abs(matching_side - prices)

    checked["model_price_lower_bound"] = lower
    checked["model_price_upper_bound"] = upper
    checked["model_price_bound_violation"] = bound_violation
    checked["model_call_price_parity_check"] = calls
    checked["model_put_price_parity_check"] = puts
    checked["put_call_parity_value"] = parity
    checked["put_call_parity_residual"] = parity_residual
    checked["selected_side_repricing_difference"] = side_difference

    numerical = np.column_stack(
        (
            prices,
            lower,
            upper,
            bound_violation,
            calls,
            puts,
            parity,
            parity_residual,
            side_difference,
        )
    )
    if not np.isfinite(numerical).all():
        raise StandardVGV2Error("test pricing checks contain non-finite values")
    if float(bound_violation.max(initial=0.0)) > BOUND_TOLERANCE:
        raise StandardVGV2Error("test price violates an option bound")
    if float(parity_residual.max(initial=0.0)) > PARITY_TOLERANCE:
        raise StandardVGV2Error("test price fails put-call parity")
    if float(side_difference.max(initial=0.0)) > 1.0e-12:
        raise StandardVGV2Error("test price is not reproducible by option side")
    return checked


def _oracle_subset_indices(
    frame: pd.DataFrame,
    count: int,
) -> list[Any]:
    """Select deterministic low/middle/high forward-moneyness observations."""

    forward = frame["spot_usdinr"] * np.exp(
        (
            frame["india_rate_continuous"]
            - frame["us_rate_continuous"]
        )
        * frame["years_to_expiry"]
    )
    ranked = frame.assign(
        _oracle_log_forward_moneyness=np.log(frame["strike"] / forward),
        _oracle_option_type=_normalised_option_types(frame["option_type"]),
    ).sort_values(
        [
            "_oracle_log_forward_moneyness",
            "_oracle_option_type",
            "expiry_date",
            "strike",
            "source_contract_id",
        ],
        kind="mergesort",
    )
    number = min(count, len(ranked))
    positions = np.linspace(0, len(ranked) - 1, number, dtype=int)
    return list(ranked.iloc[np.unique(positions)].index)


def _add_oracle_validation(
    priced: pd.DataFrame,
    parameters: VGParameters,
    oracle_config: OracleConfig,
) -> pd.DataFrame:
    """Validate a deterministic subset of test contracts with the Carr--Madan pricer."""

    checked = priced.copy()
    checked["oracle_selected"] = False
    checked["oracle_selection_rank"] = pd.array(
        [pd.NA] * len(checked),
        dtype="Int64",
    )
    checked["oracle_price"] = np.nan
    checked["cos_oracle_signed_difference"] = np.nan
    checked["cos_oracle_absolute_difference"] = np.nan
    checked["oracle_success"] = pd.array(
        [pd.NA] * len(checked),
        dtype="boolean",
    )
    checked["oracle_failure"] = ""
    diagnostic_names = (
        "alpha",
        "damping_moment_order",
        "damping_moment_margin",
        "directly_integrated_side",
        "integration_mode",
        "estimated_integral_error",
        "function_evaluations",
        "subintervals",
        "fourier_cycles",
        "bound_correction",
    )
    for name in diagnostic_names:
        checked[f"oracle_{name}"] = (
            ""
            if name in {"directly_integrated_side", "integration_mode"}
            else np.nan
        )

    selected_indices = _oracle_subset_indices(
        checked,
        ORACLE_CONTRACTS_PER_TEST_DATE,
    )
    for rank, index in enumerate(selected_indices, start=1):
        row = checked.loc[index]
        try:
            oracle_price, diagnostics = carr_madan_vg_price(
                float(row["spot_usdinr"]),
                float(row["strike"]),
                float(row["years_to_expiry"]),
                float(row["india_rate_continuous"]),
                float(row["us_rate_continuous"]),
                row["option_type"],
                parameters.sigma,
                parameters.theta,
                parameters.nu,
                config=oracle_config,
                return_diagnostics=True,
            )
        except (VGPricingError, ValueError) as exc:
            checked.at[index, "oracle_selected"] = True
            checked.at[index, "oracle_selection_rank"] = rank
            checked.at[index, "oracle_success"] = False
            checked.at[index, "oracle_failure"] = str(exc)
            raise StandardVGV2Error(
                "adaptive oracle failed on selected contract "
                f"{row['source_contract_id']} at "
                f"sigma={parameters.sigma:.17g}, "
                f"theta={parameters.theta:.17g}, "
                f"nu={parameters.nu:.17g}: {exc}"
            ) from exc
        difference = float(row["model_price"]) - float(oracle_price)
        checked.at[index, "oracle_selected"] = True
        checked.at[index, "oracle_selection_rank"] = rank
        checked.at[index, "oracle_price"] = float(oracle_price)
        checked.at[index, "cos_oracle_signed_difference"] = difference
        checked.at[index, "cos_oracle_absolute_difference"] = abs(difference)
        checked.at[index, "oracle_success"] = True
        for name, value in diagnostics.to_dict().items():
            checked.at[index, f"oracle_{name}"] = value

    selected = checked.loc[checked["oracle_selected"]]
    if len(selected) != min(ORACLE_CONTRACTS_PER_TEST_DATE, len(checked)):
        raise StandardVGV2Error("oracle subset does not have the expected size")
    if not selected["oracle_success"].astype(bool).all():
        raise StandardVGV2Error("adaptive oracle subset contains a failure")
    oracle_numerical_columns = (
        "oracle_price",
        "cos_oracle_signed_difference",
        "cos_oracle_absolute_difference",
        "oracle_alpha",
        "oracle_damping_moment_order",
        "oracle_damping_moment_margin",
        "oracle_estimated_integral_error",
        "oracle_function_evaluations",
        "oracle_subintervals",
        "oracle_fourier_cycles",
        "oracle_bound_correction",
    )
    if not np.isfinite(
        selected[list(oracle_numerical_columns)].to_numpy(dtype=float)
    ).all():
        raise StandardVGV2Error(
            "adaptive oracle subset contains non-finite diagnostics"
        )
    if selected["oracle_directly_integrated_side"].eq("").any():
        raise StandardVGV2Error(
            "adaptive oracle omitted its directly integrated option side"
        )
    maximum_difference = float(
        selected["cos_oracle_absolute_difference"].max()
    )
    if (
        not math.isfinite(maximum_difference)
        or maximum_difference > COS_ORACLE_ABSOLUTE_TOLERANCE
    ):
        raise StandardVGV2Error(
            "production COS and adaptive oracle disagree on pilot contracts: "
            f"maximum absolute difference={maximum_difference:.16g}"
        )
    return checked


def _assert_training_sample(
    sample: pd.DataFrame,
    training_dates: tuple[pd.Timestamp, ...],
) -> None:
    represented = pd.DatetimeIndex(
        sample["trade_date"].drop_duplicates().sort_values()
    )
    expected = pd.DatetimeIndex(training_dates)
    if not represented.equals(expected):
        raise StandardVGV2Error(
            "calibration sample omits or adds a training date"
        )
    counts = sample.groupby("trade_date").size()
    if counts.gt(MAX_CONTRACTS_PER_TRAINING_DATE).any():
        raise StandardVGV2Error(
            "calibration sample exceeds per-date contract maximum"
        )
    if len(sample) > WINDOW_SIZE * MAX_CONTRACTS_PER_TRAINING_DATE:
        raise StandardVGV2Error("calibration sample exceeds 600 rows")
    per_date_weight = sample.groupby("trade_date")[
        "date_balanced_weight"
    ].sum()
    if not np.allclose(
        per_date_weight.to_numpy(dtype=float),
        1.0 / WINDOW_SIZE,
        rtol=0.0,
        atol=1.0e-12,
    ):
        raise StandardVGV2Error(
            "calibration dates do not have equal objective weight"
        )


def _assert_no_infinity(frames: dict[str, pd.DataFrame]) -> None:
    for name, frame in frames.items():
        numeric = frame.select_dtypes(include=[np.number])
        if numeric.empty:
            continue
        if np.isinf(numeric.to_numpy(dtype=float, na_value=np.nan)).any():
            raise StandardVGV2Error(
                f"{name} contains an infinite numerical value"
            )


def _parameter_record(
    test_date: pd.Timestamp,
    training_dates: tuple[pd.Timestamp, ...],
    test_observations: int,
    result: Any,
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "test_date": test_date,
        **result.parameters.to_dict(),
        "convergence": True,
        "training_start_date": training_dates[0],
        "training_end_date": training_dates[-1],
        "training_unique_dates": len(training_dates),
        "training_observations": result.metrics.observations,
        "test_observations": test_observations,
        "selected_start_index": result.selected_start_index,
        "optimizer_message": result.optimiser_message,
        "iterations": result.iterations,
        "function_evaluations": result.function_evaluations,
        "runtime_seconds": result.runtime_seconds,
        "admissibility_margin": result.admissibility_margin,
        "calibration_date_balanced_lwrmse": (
            result.metrics.date_balanced_lwrmse
        ),
        "calibration_pooled_lwrmse": result.metrics.pooled_lwrmse,
        "calibration_rmse": result.metrics.rmse,
        "calibration_mae": result.metrics.mae,
        "calibration_mean_signed_error": result.metrics.mean_signed_error,
        "maximum_calibration_bound_violation": (
            result.maximum_bound_violation
        ),
        "maximum_calibration_parity_residual": (
            result.maximum_parity_residual
        ),
        **result.parameter_boundary_flags,
    }
    record.update(
        {
            f"cos_{key}": value
            for key, value in result.pricing_diagnostics.to_dict().items()
        }
    )
    return record


def _daily_metric_record(
    test_date: pd.Timestamp,
    metrics: Any,
    priced: pd.DataFrame,
) -> dict[str, Any]:
    selected_oracle = priced.loc[priced["oracle_selected"]]
    return {
        "test_date": test_date,
        "convergence": True,
        **metrics.to_dict(),
        "maximum_bound_violation": float(
            priced["model_price_bound_violation"].max()
        ),
        "maximum_parity_residual": float(
            priced["put_call_parity_residual"].max()
        ),
        "oracle_contracts": int(len(selected_oracle)),
        "maximum_cos_oracle_absolute_error": float(
            selected_oracle["cos_oracle_absolute_difference"].max()
        ),
    }


def _format_frame_for_csv(frame: pd.DataFrame) -> pd.DataFrame:
    output = frame.copy()
    date_names = {
        name
        for name in output.columns
        if name.endswith("_date")
        or name
        in {
            "trade_date",
            "expiry_date",
            "test_date",
            "training_date",
            "training_start_date",
            "training_end_date",
        }
    }
    for name in sorted(date_names):
        if name not in output:
            continue
        parsed = pd.to_datetime(output[name], errors="coerce")
        output[name] = parsed.dt.strftime("%Y-%m-%d").where(parsed.notna(), "")
    return output


def _csv_bytes(frame: pd.DataFrame) -> bytes:
    formatted = _format_frame_for_csv(frame)
    return formatted.to_csv(
        index=False,
        lineterminator="\n",
        float_format="%.17g",
    ).encode("utf-8")


def _markdown_table(frame: pd.DataFrame) -> str:
    """Render a compact table without requiring the optional tabulate package."""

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


def _build_report(
    mode: str,
    validation_summary: dict[str, Any],
    parameters: pd.DataFrame,
    daily_metrics: pd.DataFrame,
    warnings: list[str],
    runtime_seconds: float,
) -> str:
    table = parameters[
        [
            "test_date",
            "sigma",
            "theta",
            "nu",
            "convergence",
            "training_observations",
            "test_observations",
        ]
    ].merge(
        daily_metrics[
            [
                "test_date",
                "date_balanced_lwrmse",
                "pooled_lwrmse",
                "rmse",
                "mae",
                "mean_signed_error",
            ]
        ],
        on="test_date",
        validate="one_to_one",
    )
    display = _format_frame_for_csv(table)
    for column in (
        "sigma",
        "theta",
        "nu",
        "date_balanced_lwrmse",
        "pooled_lwrmse",
        "rmse",
        "mae",
        "mean_signed_error",
    ):
        display[column] = display[column].map(lambda value: f"{value:.10g}")

    warning_lines = (
        "\n".join(f"- {warning}" for warning in warnings)
        if warnings
        else "- None."
    )
    command = (
        "PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -B "
        "scripts/run_standard_vg_v2.py --full"
    )
    candidate_terms = ", ".join(map(str, CANDIDATE_TERM_COUNTS))
    candidate_levels = ", ".join(
        f"{level:g}" for level in CANDIDATE_TRUNCATION_LEVELS
    )
    identification_conclusion = (
        PILOT_IDENTIFICATION_CONCLUSION
        if mode == "pilot"
        else (
            "Identification must be assessed from the completed full-period "
            "diagnostics; the three-date pilot conclusion is not generalised."
        )
    )
    return (
        "# Standard VG v2 rolling experiment report\n\n"
        f"Mode: `{mode}`\n\n"
        "The production COS pricer and independent adaptive Carr--Madan "
        "oracle passed the deterministic validation gate before any "
        "calibration was run. The model target is validated-v2 "
        "`market_price = close_price`.\n\n"
        "## Numerical validation\n\n"
        f"- Requested candidate grid: N in {{{candidate_terms}}}; "
        f"L in {{{candidate_levels}}}\n"
        "- Candidate-grid worst-case COS/oracle absolute-error tolerance: "
        f"{COS_ORACLE_ABSOLUTE_TOLERANCE:.12g}\n"
        "- Candidate configurations with numerical execution failures: "
        f"{validation_summary['candidate_configuration_failures']}\n"
        "- Candidate configurations meeting the accuracy tolerance: "
        f"{validation_summary['candidate_configurations_meeting_tolerance']}"
        f"/{validation_summary['candidate_configurations_evaluated']}\n"
        "- Best requested-candidate maximum absolute error: "
        f"{validation_summary['best_candidate_maximum_absolute_error']:.12g}\n"
        "- Selection rationale: none of the requested N<=1024 candidates met "
        "the worst-case oracle-error gate, so N=8192, L=10 was evaluated "
        "separately as an escalated production candidate.\n"
        f"- Production COS configuration: N={PRODUCTION_COS_CONFIG.terms}, "
        f"L={PRODUCTION_COS_CONFIG.truncation_l:g}\n"
        "- Production COS/oracle acceptance tolerance: "
        f"{COS_ORACLE_ABSOLUTE_TOLERANCE:.12g}\n"
        "- Production maximum COS/oracle absolute error: "
        f"{validation_summary['maximum_cos_oracle_absolute_error']:.12g}\n"
        f"- Higher-N check: N={HIGHER_ORDER_COS_CONFIG.terms}, "
        f"L={HIGHER_ORDER_COS_CONFIG.truncation_l:g}; maximum change "
        f"{validation_summary['maximum_higher_n_difference']:.12g}\n"
        f"- Wider-L check: N={WIDER_INTERVAL_COS_CONFIG.terms}, "
        f"L={WIDER_INTERVAL_COS_CONFIG.truncation_l:g}; maximum change "
        f"{validation_summary['maximum_wider_l_difference']:.12g}\n"
        "- Production higher-N/wider-L change tolerance: "
        f"{PRODUCTION_CHANGE_TOLERANCE:.12g}\n"
        "- Maximum parity residual: "
        f"{validation_summary['maximum_parity_residual']:.12g}\n"
        "- Maximum bound violation: "
        f"{validation_summary['maximum_bound_violation']:.12g}\n"
        "- Brownian-limit errors strictly decrease: "
        f"{validation_summary['brownian_errors_strictly_decrease']}\n\n"
        "## Rolling results\n\n"
        f"{_markdown_table(display)}\n\n"
        f"Signed market errors use `{SIGNED_ERROR_CONVENTION}`.\n\n"
        "Every test date used exactly the preceding 60 eligible unique "
        "dates. Each calibration date had equal total objective weight, "
        "and no test or future observation entered calibration.\n\n"
        "## Warnings and identification notes\n\n"
        f"{warning_lines}\n\n"
        f"{identification_conclusion}\n\n"
        "## Later full-run command\n\n"
        f"```sh\n{command}\n```\n\n"
        f"Computation runtime recorded before output writing: "
        f"{runtime_seconds:.3f} seconds.\n"
    )


def _artifact_names(mode: str) -> dict[str, str]:
    prefix = (
        "standard_vg_v2_pilot"
        if mode == "pilot"
        else "standard_vg_v2_full"
    )
    return {
        "parameters": f"{prefix}_parameters.csv",
        "pricing": f"{prefix}_pricing.csv",
        "daily_metrics": f"{prefix}_daily_metrics.csv",
        "training_dates": f"{prefix}_training_dates.csv",
        "calibration_sample": f"{prefix}_calibration_sample.csv",
        "multistart": f"{prefix}_multistart_diagnostics.csv",
        "validation_grid": "vg_pricer_validation_grid.csv",
        "convergence": "vg_pricer_convergence.csv",
        "config": f"{prefix}_config.json",
        "report": f"{prefix}_report.md",
    }


def _write_outputs(
    output_directory: Path,
    payloads: dict[str, bytes],
) -> None:
    """Write outputs under the result directory without overwriting files."""

    expected_parent = (PROJECT_ROOT / "results").resolve()
    if output_directory.resolve().parent != expected_parent:
        raise StandardVGV2Error("result directory is outside results/")
    if output_directory.exists():
        raise FileExistsError(
            "refusing to overwrite an existing Standard VG v2 result "
            f"directory: {output_directory}"
        )
    output_directory.mkdir(parents=False)
    staging = output_directory / ".write_staging"
    staging.mkdir()
    for filename, payload in payloads.items():
        staged = staging / filename
        with staged.open("xb") as handle:
            handle.write(payload)
        if _sha256_file(staged) != _sha256_bytes(payload):
            raise OSError(f"staged output hash mismatch: {filename}")
    for filename in payloads:
        os.replace(staging / filename, output_directory / filename)
    staging.rmdir()
    for filename, payload in payloads.items():
        if _sha256_file(output_directory / filename) != _sha256_bytes(payload):
            raise OSError(f"final output hash mismatch: {filename}")


def main() -> None:
    """Run pricer validation, rolling calibration and output writing."""

    arguments = parse_arguments()
    mode = "full" if arguments.full else "pilot"
    output_directory = (
        FULL_OUTPUT_DIRECTORY if arguments.full else PILOT_OUTPUT_DIRECTORY
    )
    if output_directory.exists():
        raise FileExistsError(
            "refusing to overwrite existing results: "
            f"{_project_relative(output_directory)}"
        )
    if not PANEL_PATH.is_file():
        raise FileNotFoundError(PANEL_PATH)

    run_started = time.perf_counter()
    build_timestamp = datetime.now(timezone.utc).isoformat()
    git_revision = _git_output("rev-parse", "HEAD")
    git_branch = _git_output("branch", "--show-current")
    git_status_before = _git_output("status", "--short")
    input_panel_hash = _sha256_file(PANEL_PATH)
    implementation_hashes = {
        _project_relative(path): _sha256_file(path)
        for path in IMPLEMENTATION_PATHS
    }

    validation = run_vg_pricer_validation(
        cos_config=PRODUCTION_COS_CONFIG,
        oracle_config=OracleConfig(),
    )
    if not validation.summary["overall_validation_pass"]:
        raise StandardVGV2Error(
            "VG pricer validation gate failed; calibration was not started"
        )

    panel = load_validated_v2_panel(PANEL_PATH)
    panel["validated_panel_row_number"] = np.arange(
        1,
        len(panel) + 1,
        dtype=int,
    )
    eligible_dates = eligible_comparison_dates(panel)
    if arguments.full:
        test_dates = _all_full_test_dates(panel, eligible_dates)
    else:
        test_dates = first_pilot_test_dates(
            panel,
            year=EXPERIMENT_YEAR,
            count=PILOT_DATE_COUNT,
            window_size=WINDOW_SIZE,
        )
    if not arguments.full and len(test_dates) != PILOT_DATE_COUNT:
        raise StandardVGV2Error("default run is not exactly three dates")

    parameter_bounds = ParameterBounds()
    multistarts = deterministic_multistarts(bounds=parameter_bounds)
    calibration_config = CalibrationConfig(
        cos_config=PRODUCTION_COS_CONFIG,
        parameter_bounds=parameter_bounds,
        multistarts=multistarts,
        pricing_configuration_validated=bool(
            validation.summary["overall_validation_pass"]
        ),
    )
    oracle_config = OracleConfig()

    parameter_records: list[dict[str, Any]] = []
    daily_metric_records: list[dict[str, Any]] = []
    training_date_records: list[dict[str, Any]] = []
    pricing_frames: list[pd.DataFrame] = []
    calibration_frames: list[pd.DataFrame] = []
    multistart_frames: list[pd.DataFrame] = []
    previous_parameters: VGParameters | None = None
    exact_windows: dict[str, list[str]] = {}

    for test_order, test_date in enumerate(test_dates, start=1):
        training_dates = select_training_dates(
            eligible_dates,
            test_date,
            window_size=WINDOW_SIZE,
        )
        _assert_window(panel, test_date, training_dates)
        exact_windows[_iso_date(test_date)] = [
            _iso_date(date) for date in training_dates
        ]
        for window_position, training_date in enumerate(
            training_dates,
            start=1,
        ):
            training_date_records.append(
                {
                    "test_date": test_date,
                    "test_date_order": test_order,
                    "training_date": training_date,
                    "training_date_position": window_position,
                    "calendar_days_before_test": (
                        test_date - training_date
                    ).days,
                }
            )

        sample = select_date_balanced_sample(
            panel,
            training_dates,
            max_contracts_per_date=MAX_CONTRACTS_PER_TRAINING_DATE,
        )
        _assert_training_sample(sample, training_dates)
        result = calibrate_standard_vg_v2(
            sample,
            config=calibration_config,
            previous=previous_parameters,
        )
        previous_parameters = result.parameters
        print(
            "Calibrated "
            f"{_iso_date(test_date)}: "
            f"sigma={result.parameters.sigma:.12g}, "
            f"theta={result.parameters.theta:.12g}, "
            f"nu={result.parameters.nu:.12g}, "
            f"objective={result.metrics.date_balanced_lwrmse:.12g}, "
            f"runtime={result.runtime_seconds:.3f}s",
            flush=True,
        )

        date_rank = {
            date: rank
            for rank, date in enumerate(training_dates, start=1)
        }
        fitted_sample = result.fitted_sample.copy()
        fitted_sample.insert(0, "test_date", test_date)
        fitted_sample.insert(1, "test_date_order", test_order)
        fitted_sample["training_date_position"] = fitted_sample[
            "trade_date"
        ].map(date_rank)
        if fitted_sample["training_date_position"].isna().any():
            raise StandardVGV2Error(
                "fitted calibration sample contains an absent training date"
            )
        calibration_frames.append(fitted_sample)

        diagnostics = result.multistart_diagnostics.copy()
        diagnostics.insert(0, "test_date", test_date)
        diagnostics.insert(1, "test_date_order", test_order)
        multistart_frames.append(diagnostics)

        test_frame = panel.loc[panel["trade_date"].eq(test_date)].copy()
        if test_frame.empty:
            raise StandardVGV2Error("test date has no eligible contracts")
        test_frame = add_calibration_weights(test_frame, (test_date,))
        priced = price_standard_vg_v2(
            test_frame,
            result.parameters,
            cos_config=PRODUCTION_COS_CONFIG,
        )
        priced = _add_price_validation(
            priced,
            result.parameters,
            PRODUCTION_COS_CONFIG,
        )
        priced = _add_oracle_validation(
            priced,
            result.parameters,
            oracle_config,
        )
        priced.insert(0, "test_date", test_date)
        priced.insert(1, "test_date_order", test_order)
        if set(priced["validated_panel_row_number"]).intersection(
            fitted_sample["validated_panel_row_number"]
        ):
            raise StandardVGV2Error(
                "a test observation is also in the calibration sample"
            )
        pricing_frames.append(priced)
        test_metrics = calculate_error_metrics(priced)
        parameter_records.append(
            _parameter_record(
                test_date,
                training_dates,
                len(priced),
                result,
            )
        )
        daily_metric_records.append(
            _daily_metric_record(test_date, test_metrics, priced)
        )

    parameters = pd.DataFrame.from_records(parameter_records)
    pricing = pd.concat(pricing_frames, ignore_index=True)
    daily_metrics = pd.DataFrame.from_records(daily_metric_records)
    training_date_frame = pd.DataFrame.from_records(training_date_records)
    calibration_sample = pd.concat(calibration_frames, ignore_index=True)
    multistart_diagnostics = pd.concat(
        multistart_frames,
        ignore_index=True,
    )

    if parameters["convergence"].ne(True).any():
        raise StandardVGV2Error("a rolling calibration did not converge")
    if parameters["admissibility_margin"].le(
        parameter_bounds.admissibility_buffer
    ).any():
        raise StandardVGV2Error("an accepted parameter set is inadmissible")
    if training_date_frame.groupby("test_date").size().ne(WINDOW_SIZE).any():
        raise StandardVGV2Error("a saved rolling window is not 60 dates")
    if (
        training_date_frame["training_date"]
        >= training_date_frame["test_date"]
    ).any():
        raise StandardVGV2Error("saved training windows contain future dates")
    if pricing.groupby("test_date").size().ne(
        parameters.set_index("test_date")["test_observations"]
    ).any():
        raise StandardVGV2Error("saved test observation counts do not match")
    if pricing["validated_panel_row_number"].duplicated().any():
        raise StandardVGV2Error("a test observation was priced more than once")
    if not np.array_equal(
        pricing["market_price"].to_numpy(dtype=float),
        pricing["close_price"].to_numpy(dtype=float),
    ):
        raise StandardVGV2Error("test pricing target is not close_price")
    if not (
        np.isfinite(
            pricing["lag1_realised_volatility_20d"].to_numpy(dtype=float)
        )
        & pricing["lag1_realised_volatility_20d"].gt(0).to_numpy()
    ).all():
        raise StandardVGV2Error(
            "test pricing includes a date without valid lagged RV20"
        )
    if not np.allclose(
        pricing["pricing_error"].to_numpy(dtype=float),
        (
            pricing["model_price"] - pricing["market_price"]
        ).to_numpy(dtype=float),
        rtol=0.0,
        atol=0.0,
    ):
        raise StandardVGV2Error("saved pricing errors are inconsistent")
    multistart_counts = multistart_diagnostics.groupby("test_date").size()
    if multistart_counts.lt(len(multistarts)).any():
        raise StandardVGV2Error("not every deterministic start was recorded")
    chosen_per_date = multistart_diagnostics.groupby("test_date")[
        "chosen"
    ].sum()
    if chosen_per_date.ne(1).any():
        raise StandardVGV2Error(
            "each test date must have exactly one chosen multistart outcome"
        )
    if not multistart_diagnostics.loc[
        multistart_diagnostics["chosen"],
        "accepted",
    ].astype(bool).all():
        raise StandardVGV2Error("a chosen multistart outcome was not accepted")

    frames = {
        "parameters": parameters,
        "pricing": pricing,
        "daily_metrics": daily_metrics,
        "training_dates": training_date_frame,
        "calibration_sample": calibration_sample,
        "multistart": multistart_diagnostics,
        "validation_grid": validation.validation_grid,
        "convergence": validation.convergence,
    }
    _assert_no_infinity(frames)
    for name, required_columns in {
        "parameters": (
            "sigma",
            "theta",
            "nu",
            "admissibility_margin",
        ),
        "pricing": (
            "market_price",
            "model_price",
            "pricing_error",
            "model_price_bound_violation",
            "put_call_parity_residual",
        ),
        "daily_metrics": (
            "date_balanced_lwrmse",
            "pooled_lwrmse",
            "rmse",
            "mae",
            "mean_signed_error",
        ),
        "calibration_sample": (
            "market_price",
            "model_price",
            "date_balanced_weight",
        ),
    }.items():
        values = frames[name][list(required_columns)].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise StandardVGV2Error(
                f"{name} contains non-finite required values"
            )

    warnings: list[str] = []
    boundary_columns = [
        name
        for name in parameters.columns
        if name.endswith("_at_lower_bound")
        or name.endswith("_at_upper_bound")
    ]
    boundary_hits = int(parameters[boundary_columns].sum().sum())
    if boundary_hits:
        warnings.append(
            f"{boundary_hits} parameter-boundary flags were raised; "
            "inspect identification before a full run."
        )
    failed_start_count = int(
        (~multistart_diagnostics["accepted"].astype(bool)).sum()
    )
    if failed_start_count:
        warnings.append(
            f"{failed_start_count} multistart outcomes were not accepted; "
            "all are retained in the diagnostics."
        )
    candidate_failures = int(
        validation.summary["candidate_configuration_failures"]
    )
    if candidate_failures:
        warnings.append(
            f"{candidate_failures} deliberately low-order candidate COS "
            "grid rows failed; production and tighter checks passed."
        )
    candidate_count = int(
        validation.summary["candidate_configurations_evaluated"]
    )
    candidate_tolerance_passes = int(
        validation.summary["candidate_configurations_meeting_tolerance"]
    )
    if candidate_tolerance_passes < candidate_count:
        warnings.append(
            f"Only {candidate_tolerance_passes}/{candidate_count} requested "
            "N/L candidates met the COS/oracle target; "
            f"N={PRODUCTION_COS_CONFIG.terms}, "
            f"L={PRODUCTION_COS_CONFIG.truncation_l:g} was therefore "
            "evaluated separately as an escalated production configuration."
        )

    computation_runtime = time.perf_counter() - run_started
    report = _build_report(
        mode,
        validation.summary,
        parameters,
        daily_metrics,
        warnings,
        computation_runtime,
    )
    if _sha256_file(PANEL_PATH) != input_panel_hash:
        raise StandardVGV2Error(
            "validated input panel changed while the experiment was running"
        )
    final_implementation_hashes = {
        _project_relative(path): _sha256_file(path)
        for path in IMPLEMENTATION_PATHS
    }
    if final_implementation_hashes != implementation_hashes:
        raise StandardVGV2Error(
            "pricing or calibration implementation changed during the run"
        )
    names = _artifact_names(mode)
    data_payloads = {
        names[name]: _csv_bytes(frame) for name, frame in frames.items()
    }
    data_payloads[names["report"]] = report.encode("utf-8")
    output_metadata = {
        filename: {
            "path": (
                output_directory.relative_to(PROJECT_ROOT) / filename
            ).as_posix(),
            "sha256": _sha256_bytes(payload),
            "bytes": len(payload),
            **(
                {"rows": len(frames[key])}
                if (
                    key := next(
                        (
                            frame_key
                            for frame_key, artifact_name in names.items()
                            if artifact_name == filename
                            and frame_key in frames
                        ),
                        None,
                    )
                )
                else {}
            ),
        }
        for filename, payload in data_payloads.items()
    }

    config: dict[str, Any] = {
        "schema_version": 1,
        "experiment": f"standard_vg_v2_{mode}",
        "mode": mode,
        "utc_build_timestamp": build_timestamp,
        "computation_runtime_seconds": computation_runtime,
        "git": {
            "revision": git_revision,
            "branch": git_branch,
            "status_short_before_run": git_status_before.splitlines(),
            "remote_contacted": False,
        },
        "runtime": {
            "python_version": platform.python_version(),
            "python_implementation": platform.python_implementation(),
            "platform": platform.platform(),
            "dependency_versions": _installed_versions(),
        },
        "inputs": {
            "validated_option_panel": {
                "path": _project_relative(PANEL_PATH),
                "sha256": input_panel_hash,
                "rows": len(panel),
                "unique_dates": panel["trade_date"].nunique(),
                "minimum_date": _iso_date(panel["trade_date"].min()),
                "maximum_date": _iso_date(panel["trade_date"].max()),
                "target": "market_price = close_price",
            }
        },
        "implementation_files": implementation_hashes,
        "model_specification": {
            "model": "risk-neutral FX Variance Gamma",
            "parameters": ["sigma", "theta", "nu"],
            "martingale_correction": (
                "omega=log(1-theta*nu-0.5*sigma^2*nu)/nu"
            ),
            "admissibility": (
                "1-theta*nu-0.5*sigma^2*nu > admissibility_buffer"
            ),
            "domestic_rate_column": "india_rate_continuous",
            "foreign_rate_column": "us_rate_continuous",
            "maturity_column": "years_to_expiry (ACT/365)",
        },
        "error_conventions": {
            "market_pricing_error_and_mean_signed_error": (
                SIGNED_ERROR_CONVENTION
            ),
            "cos_oracle_signed_difference": (
                COS_ORACLE_SIGNED_DIFFERENCE_CONVENTION
            ),
        },
        "pricing": {
            "production_method": "Fang-Oosterlee COS",
            "method_references": {
                "cos": "https://ir.cwi.nl/pub/13283/13283B.pdf",
                "carr_madan": (
                    "https://engineering.nyu.edu/sites/default/files/"
                    "2018-08/CarrMadan2_0.pdf"
                ),
            },
            "cos_configuration": asdict(PRODUCTION_COS_CONFIG),
            "adaptive_oracle_method": (
                "adaptive Carr-Madan damped Fourier integration"
            ),
            "oracle_configuration": asdict(oracle_config),
            "oracle_contract_selection": (
                "deterministic lowest/middle/highest log-forward-moneyness "
                f"subset, at most {ORACLE_CONTRACTS_PER_TEST_DATE} per date"
            ),
            "candidate_grid": {
                "term_counts": list(CANDIDATE_TERM_COUNTS),
                "truncation_levels": list(CANDIDATE_TRUNCATION_LEVELS),
                "configurations_evaluated": candidate_count,
                "configurations_meeting_tolerance": (
                    candidate_tolerance_passes
                ),
                "maximum_absolute_cos_oracle_error_tolerance": (
                    COS_ORACLE_ABSOLUTE_TOLERANCE
                ),
            },
            "production_acceptance": {
                "separately_escalated_outside_candidate_grid": True,
                "selection_rationale": (
                    "No requested N<=1024 configuration met the worst-case "
                    "COS/oracle gate; N=8192, L=10 was evaluated separately."
                ),
                "configuration": asdict(PRODUCTION_COS_CONFIG),
                "maximum_cos_oracle_absolute_error": (
                    validation.summary[
                        "maximum_cos_oracle_absolute_error"
                    ]
                ),
                "cos_oracle_absolute_error_tolerance": (
                    COS_ORACLE_ABSOLUTE_TOLERANCE
                ),
                "higher_n_configuration": asdict(
                    HIGHER_ORDER_COS_CONFIG
                ),
                "maximum_higher_n_difference": validation.summary[
                    "maximum_higher_n_difference"
                ],
                "wider_l_configuration": asdict(
                    WIDER_INTERVAL_COS_CONFIG
                ),
                "maximum_wider_l_difference": validation.summary[
                    "maximum_wider_l_difference"
                ],
                "configuration_change_tolerance": (
                    PRODUCTION_CHANGE_TOLERANCE
                ),
            },
            "validation_tolerances": {
                "cos_oracle_maximum_absolute_error": (
                    COS_ORACLE_ABSOLUTE_TOLERANCE
                ),
                "production_configuration_change": (
                    PRODUCTION_CHANGE_TOLERANCE
                ),
                "put_call_parity": PARITY_TOLERANCE,
                "option_bound": BOUND_TOLERANCE,
            },
            "validation_summary": validation.summary,
        },
        "calibration": {
            "parameter_bounds": asdict(parameter_bounds),
            "multistart_points": [
                parameters.to_dict() for parameters in multistarts
            ],
            "previous_successful_estimate_added_as_warm_start": True,
            "optimizer_method": calibration_config.optimizer_method,
            "maximum_iterations": calibration_config.maximum_iterations,
            "function_tolerance": calibration_config.function_tolerance,
            "objective_failure_value": (
                calibration_config.objective_failure_value
            ),
            "success_criteria": [
                "optimizer success",
                "finite objective and fitted prices",
                "strict VG admissibility",
                "option-bound checks",
                "put-call parity check",
                "validated production COS configuration",
                "no clipped material price",
            ],
            "objective": (
                "date-balanced liquidity-weighted RMSE; each date has equal "
                "total weight and within-date weights are proportional to "
                "log1p(volume)+log1p(open_interest)"
            ),
        },
        "randomness": {
            "used": False,
            "seed": None,
            "multistart_generation": (
                "fixed ordered start tuple; the preceding date's accepted "
                "estimate is appended deterministically as an optional warm "
                "start"
            ),
        },
        "comparison_universe": {
            "required_state": (
                "finite positive lag1_realised_volatility_20d"
            ),
            "eligible_unique_dates": len(eligible_dates),
            "training_window_unique_dates": WINDOW_SIZE,
            "test_date_excluded": True,
            "future_dates_excluded": True,
            "experiment_year": EXPERIMENT_YEAR,
            "test_dates": [_iso_date(date) for date in test_dates],
            "exact_training_dates": exact_windows,
        },
        "contract_selection": {
            "maximum_contracts_per_training_date": (
                MAX_CONTRACTS_PER_TRAINING_DATE
            ),
            "maximum_contracts_per_window": (
                WINDOW_SIZE * MAX_CONTRACTS_PER_TRAINING_DATE
            ),
            "ranking_variable": (
                "log(K/F), F=S*exp((r_d-r_f)*T)"
            ),
            "rule": (
                "deterministic option-type quotas; ordered moneyness groups; "
                "most liquid contract per group"
            ),
            "liquidity_score": (
                "log1p(volume)+log1p(open_interest)"
            ),
            "model_errors_used_for_selection": False,
        },
        "result_summary": {
            "test_date_count": len(test_dates),
            "priced_contracts": len(pricing),
            "calibration_observations": len(calibration_sample),
            "all_calibrations_converged": True,
            "parameter_boundary_flag_count": boundary_hits,
            "unaccepted_multistart_outcome_count": failed_start_count,
            "maximum_pilot_cos_oracle_absolute_error": float(
                pricing.loc[
                    pricing["oracle_selected"],
                    "cos_oracle_absolute_difference",
                ].max()
            ),
            "maximum_test_parity_residual": float(
                pricing["put_call_parity_residual"].max()
            ),
            "maximum_test_bound_violation": float(
                pricing["model_price_bound_violation"].max()
            ),
            "missing_model_price_count": int(
                pricing["model_price"].isna().sum()
            ),
            "nonfinite_model_price_count": int(
                (~np.isfinite(pricing["model_price"].to_numpy(dtype=float)))
                .sum()
            ),
            "oracle_checked_contract_count": int(
                pricing["oracle_selected"].sum()
            ),
            "oracle_unchecked_contract_count": int(
                (~pricing["oracle_selected"]).sum()
            ),
            "identification_conclusion": (
                PILOT_IDENTIFICATION_CONCLUSION
                if mode == "pilot"
                else (
                    "Identification must be assessed from the completed "
                    "full-period diagnostics; the three-date pilot "
                    "conclusion is not generalised."
                )
            ),
            "warnings": warnings,
        },
        "outputs": output_metadata,
        "output_manifest_note": (
            "The config file cannot contain its own SHA-256 without a "
            "self-reference. Every other required output is hashed here."
        ),
        "full_run_command": (
            "PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -B "
            "scripts/run_standard_vg_v2.py --full"
        ),
    }
    config_payload = (
        json.dumps(config, indent=2, sort_keys=True, allow_nan=False)
        + "\n"
    ).encode("utf-8")
    payloads = {**data_payloads, names["config"]: config_payload}
    _write_outputs(output_directory, payloads)

    print(
        f"Wrote {len(payloads)} validated {mode} outputs to "
        f"{_project_relative(output_directory)}"
    )
    print(f"Test dates: {', '.join(map(_iso_date, test_dates))}")
    print(f"Priced contracts: {len(pricing)}")


if __name__ == "__main__":
    main()
