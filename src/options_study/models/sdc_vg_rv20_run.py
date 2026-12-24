"""Two-stage calibration and checkpointing for the full SDC-VG-RV20 run.

The model is unchanged. Multistart exploration uses COS prices with
N=16384, at most two distinct optimised endpoints are kept, and those
endpoints are refined with the anchored production price.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from options_study.models.experiment_design_v3 import (
    ExperimentDesignV3Error,
    ValidatedV3Columns,
    add_objective_weights,
)
from options_study.models.sdc_vg_rv20 import (
    RV20ClockWindow,
    SDCCalibrationConfig,
    SDCCalibrationResult,
    SDCPriceDiagnostics,
    SDCVGRV20CalibrationError,
    SDCVGRV20Error,
    SDCVGParameters,
    add_sdc_price_identity_checks,
    cos_normalised_sdc_vg_prices,
    cos_sdc_vg_prices,
    deterministic_sdc_starts,
    price_sdc_vg_rv20,
    verify_nested_standard_vg,
)
from options_study.models.standard_vg_v2 import VGParameters
from options_study.models.standard_vg_v3 import (
    ErrorMetricsV3,
    calculate_error_metrics_v3,
)
from options_study.models.standard_vg_v3_run import (
    FullRunPlanEntry,
    canonical_json_bytes,
    canonical_json_value,
    load_contiguous_checkpoint_prefix,
    run_fingerprint,
    sha256_bytes,
    sha256_file,
    validate_final_output_manifest,
)
from options_study.models.vg_forward_pricing import (
    VGPricingError,
    validate_vg_parameters,
    vg_admissibility_margin,
)

SDC_CHECKPOINT_SCHEMA_VERSION = "sdc-vg-rv20-date-checkpoint-1"
SDC_RUN_SCHEMA_VERSION = "sdc-vg-rv20-full-run-1"
SDC_FINAL_SCHEMA_VERSION = "sdc-vg-rv20-full-results-1"
MAX_RETAINED_OPTIMISED_BASINS = 2
ENDPOINT_CLUSTER_ABSOLUTE_TOLERANCE = 1.0e-6
ENDPOINT_CLUSTER_RELATIVE_TOLERANCE = 1.0e-5
PILOT_PRODUCTION_OBJECTIVE_TOLERANCE = 1.0e-8

SDC_CHECKPOINT_PAYLOAD_NAMES = (
    "parameters.csv",
    "pricing.csv",
    "daily_metrics.csv",
    "training_dates.csv",
    "calibration_sample.csv",
    "multistart_diagnostics.csv",
    "basin_diagnostics.csv",
    "clock_diagnostics.csv",
    "nested_standard_candidate.csv",
    "oracle_diagnostics.csv",
    "comparison.csv",
    "date_runtime.csv",
)


@dataclass(frozen=True)
class TwoStageCalibrationResult:
    """Production calibration with the exploration and basin diagnostics."""

    calibration: SDCCalibrationResult
    basin_diagnostics: pd.DataFrame
    stage1_runtime_seconds: float
    stage2_runtime_seconds: float


@dataclass(frozen=True)
class VerifiedSDCCheckpoint:
    """An SDC date checkpoint whose hashes and warm-start chain have been verified."""

    order: int
    test_date: pd.Timestamp
    parameters: SDCVGParameters
    previous_parameters: SDCVGParameters | None
    directory: Path
    manifest: dict[str, Any]


@dataclass(frozen=True)
class VerifiedStandardDependency:
    """The Standard VG results and matching rolling samples used as the benchmark."""

    run_fingerprint: str
    final_manifest_sha256: str
    complete_results_sha256: str
    checkpoint_manifest_hashes_sha256: dict[str, str]
    dates: tuple[pd.Timestamp, ...]
    test_contracts: int
    calibration_contracts: int
    training_date_records: int


def _tree_content_hash(root: Path) -> str:
    """Hash relative names and bytes for every file in a result tree."""

    entries = [path for path in root.rglob("*") if path.is_file()]
    identity = {
        path.relative_to(root).as_posix(): {
            "sha256": sha256_file(path),
            "bytes": path.stat().st_size,
        }
        for path in sorted(entries)
    }
    return sha256_bytes(canonical_json_bytes(identity))


def _exact_numeric_equal(left: pd.Series, right: pd.Series) -> bool:
    return np.array_equal(
        pd.to_numeric(left, errors="raise").to_numpy(dtype=float),
        pd.to_numeric(right, errors="raise").to_numpy(dtype=float),
        equal_nan=True,
    )


def verify_standard_full_dependency(
    *,
    final_directory: Path,
    checkpoint_root: Path,
    panel: pd.DataFrame,
    plan: Sequence[FullRunPlanEntry],
    design_builder: Callable[[pd.DataFrame, pd.Timestamp], Any],
    expected_date_count: int = 243,
    expected_test_contracts: int = 13_544,
    training_dates_per_date: int = 60,
    calibration_contracts_per_date: int = 600,
) -> VerifiedStandardDependency:
    """Verify the full Standard result and every matched rolling sample."""

    validate_final_output_manifest(final_directory)
    final_manifest_path = (
        final_directory / "standard_vg_v3_full_manifest.json"
    )
    final_manifest = json.loads(final_manifest_path.read_text(encoding="utf-8"))
    run_manifest_path = checkpoint_root / "run_manifest.json"
    try:
        run_manifest = json.loads(run_manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SDCVGRV20Error("Standard checkpoint run manifest is invalid") from exc
    fingerprint = str(run_manifest.get("run_fingerprint", ""))
    if not fingerprint or final_manifest.get("run_fingerprint") != fingerprint:
        raise SDCVGRV20Error("Standard final/checkpoint fingerprints differ")
    dates = tuple(entry.test_date for entry in plan)
    checkpoints = load_contiguous_checkpoint_prefix(
        checkpoint_root, dates, fingerprint
    )
    if len(checkpoints) != len(plan) or len(plan) != expected_date_count:
        raise SDCVGRV20Error("Standard dependency date count is incomplete")
    observed_checkpoint_hashes = {
        item.directory.name: sha256_file(
            item.directory / "checkpoint_manifest.json"
        )
        for item in checkpoints
    }
    if observed_checkpoint_hashes != final_manifest.get(
        "checkpoint_manifest_hashes_sha256"
    ):
        raise SDCVGRV20Error("Standard checkpoint-manifest hashes differ")
    if run_manifest.get("run_identity", {}).get("expected_test_dates") != [
        entry.to_dict() for entry in plan
    ]:
        raise SDCVGRV20Error("Standard experiment-design identity differs")

    prefix = final_directory / "standard_vg_v3_full_"
    paths = {
        "parameters": Path(f"{prefix}parameters.csv"),
        "pricing": Path(f"{prefix}pricing.csv"),
        "training": Path(f"{prefix}training_dates.csv"),
        "calibration": Path(f"{prefix}calibration_samples.csv"),
    }
    frames = {
        name: pd.read_csv(
            path, low_memory=False, float_precision="round_trip"
        )
        for name, path in paths.items()
    }
    if (
        len(frames["parameters"]) != expected_date_count
        or len(frames["pricing"]) != expected_test_contracts
        or len(frames["training"])
        != expected_date_count * training_dates_per_date
        or len(frames["calibration"])
        != expected_date_count * calibration_contracts_per_date
    ):
        raise SDCVGRV20Error("Standard aggregate row counts are invalid")
    parameter_dates = tuple(
        pd.to_datetime(frames["parameters"]["test_date"], errors="raise")
        .dt.normalize()
        .tolist()
    )
    if parameter_dates != dates or len(set(parameter_dates)) != expected_date_count:
        raise SDCVGRV20Error("Standard dates are missing, duplicated, or reordered")

    identity = "validated_v3_panel_row_number"
    exact_columns = (
        "market_price",
        "raw_liquidity_weight",
        "within_date_liquidity_weight",
        "date_balanced_weight",
        "pooled_liquidity_weight",
    )
    for entry in plan:
        date = entry.test_date
        design = design_builder(panel, date)
        saved_training = frames["training"].loc[
            pd.to_datetime(frames["training"]["test_date"]).dt.normalize().eq(date)
        ]
        saved_calibration = frames["calibration"].loc[
            pd.to_datetime(frames["calibration"]["test_date"]).dt.normalize().eq(date)
        ]
        saved_test = frames["pricing"].loc[
            pd.to_datetime(frames["pricing"]["test_date"]).dt.normalize().eq(date)
        ]
        expected_training_dates = tuple(
            pd.to_datetime(saved_training["training_date"], errors="raise")
            .dt.normalize()
            .tolist()
        )
        if expected_training_dates != tuple(design.training_dates):
            raise SDCVGRV20Error(
                f"Standard training dates differ on {date.date()}"
            )
        for observed, expected, role in (
            (saved_calibration, design.calibration_sample, "calibration"),
            (saved_test, design.test_contracts, "test"),
        ):
            if not np.array_equal(
                observed[identity].to_numpy(), expected[identity].to_numpy()
            ):
                raise SDCVGRV20Error(
                    f"Standard {role} sample identity differs on {date.date()}"
                )
            for column in exact_columns:
                if column in observed and column in expected and not _exact_numeric_equal(
                    observed[column], expected[column]
                ):
                    raise SDCVGRV20Error(
                        f"Standard {role} {column} differs on {date.date()}"
                    )
    return VerifiedStandardDependency(
        run_fingerprint=fingerprint,
        final_manifest_sha256=sha256_file(final_manifest_path),
        complete_results_sha256=_tree_content_hash(final_directory),
        checkpoint_manifest_hashes_sha256=observed_checkpoint_hashes,
        dates=dates,
        test_contracts=len(frames["pricing"]),
        calibration_contracts=len(frames["calibration"]),
        training_date_records=len(frames["training"]),
    )


def _production_validate(
    sample: pd.DataFrame,
    parameters: SDCVGParameters,
    window: RV20ClockWindow,
    config: SDCCalibrationConfig,
    columns: ValidatedV3Columns,
) -> tuple[pd.DataFrame, ErrorMetricsV3, SDCPriceDiagnostics, float, float]:
    if not config.parameter_bounds.contains(parameters):
        raise SDCVGRV20Error("candidate is outside parameter bounds")
    validate_vg_parameters(
        parameters.sigma,
        parameters.theta,
        parameters.nu,
        admissibility_buffer=config.parameter_bounds.vg.admissibility_buffer,
    )
    fitted, price_diagnostics = price_sdc_vg_rv20(
        sample,
        parameters,
        window,
        cos_config=config.cos_config,
        standard_anchor_cos_config=config.standard_anchor_cos_config,
        columns=columns,
        return_diagnostics=True,
    )
    fitted = add_sdc_price_identity_checks(
        fitted,
        parameters,
        window,
        cos_config=config.cos_config,
        standard_anchor_cos_config=config.standard_anchor_cos_config,
        parity_tolerance=config.parity_tolerance,
        columns=columns,
    )
    metrics = calculate_error_metrics_v3(fitted, columns=columns)
    return (
        fitted,
        metrics,
        price_diagnostics,
        float(fitted["model_price_bound_violation"].max()),
        float(fitted["put_call_parity_residual"].max()),
    )


def _objective_function(
    sample: pd.DataFrame,
    window: RV20ClockWindow,
    config: SDCCalibrationConfig,
    columns: ValidatedV3Columns,
    *,
    anchored: bool,
    counters: dict[str, Any],
) -> Callable[[np.ndarray], float]:
    weights = sample["date_balanced_weight"].to_numpy(dtype=float)
    market = sample[columns.market_price].to_numpy(dtype=float)
    forward = sample[columns.forward].to_numpy(dtype=float)
    strike = sample[columns.strike].to_numpy(dtype=float)
    maturity = sample[columns.maturity].to_numpy(dtype=float)
    rate = sample[columns.domestic_rate].to_numpy(dtype=float)
    option_type = sample[columns.option_type].to_numpy()

    def objective(values: np.ndarray) -> float:
        counters["evaluations"] += 1
        try:
            parameters = SDCVGParameters.from_array(values)
            if not config.parameter_bounds.contains(parameters):
                raise VGPricingError("objective outside bounds")
            validate_vg_parameters(
                parameters.sigma,
                parameters.theta,
                parameters.nu,
                admissibility_buffer=(
                    config.parameter_bounds.vg.admissibility_buffer
                ),
            )
            speeds = window.clock_speed(
                sample[columns.lagged_rv20].to_numpy(dtype=float),
                parameters.beta,
            )
            if anchored:
                prices = cos_normalised_sdc_vg_prices(
                    forward,
                    strike,
                    maturity,
                    rate,
                    option_type,
                    speeds,
                    parameters.sigma,
                    parameters.theta,
                    parameters.nu,
                    increment_config=config.cos_config,
                    standard_anchor_config=config.standard_anchor_cos_config,
                )
            else:
                prices = cos_sdc_vg_prices(
                    forward,
                    strike,
                    maturity,
                    rate,
                    option_type,
                    speeds,
                    parameters.sigma,
                    parameters.theta,
                    parameters.nu,
                    config=config.cos_config,
                )
            value = float(
                np.sqrt(
                    np.dot(
                        weights,
                        (np.asarray(prices, dtype=float) - market) ** 2,
                    )
                )
            )
            if not math.isfinite(value):
                raise VGPricingError("objective is non-finite")
            return value
        except (
            ExperimentDesignV3Error,
            SDCVGRV20Error,
            VGPricingError,
            ValueError,
            FloatingPointError,
        ) as exc:
            counters["failures"] += 1
            counters["last_failure"] = str(exc)
            margin = vg_admissibility_margin(*values[:3])
            shortfall = (
                config.parameter_bounds.vg.admissibility_buffer - margin
                if math.isfinite(margin)
                else 1.0
            )
            return float(
                config.objective_failure_value + max(shortfall, 0.0) ** 2
            )

    return objective


def _admissibility_constraint(
    values: np.ndarray,
    config: SDCCalibrationConfig,
) -> float:
    margin = vg_admissibility_margin(*values[:3])
    if not math.isfinite(margin):
        return -1.0
    return float(
        margin - config.parameter_bounds.vg.admissibility_buffer
    )


def _optimise_endpoint(
    sample: pd.DataFrame,
    window: RV20ClockWindow,
    config: SDCCalibrationConfig,
    columns: ValidatedV3Columns,
    start: SDCVGParameters,
    *,
    anchored: bool,
) -> dict[str, Any]:
    counters: dict[str, Any] = {
        "evaluations": 0,
        "failures": 0,
        "last_failure": "",
    }
    objective = _objective_function(
        sample,
        window,
        config,
        columns,
        anchored=anchored,
        counters=counters,
    )
    started = time.perf_counter()
    exception = ""
    try:
        result = minimize(
            objective,
            start.as_array(),
            method=config.optimizer_method,
            bounds=config.parameter_bounds.scipy_bounds(),
            constraints=(
                {
                    "type": "ineq",
                    "fun": lambda values: _admissibility_constraint(
                        values, config
                    ),
                },
            ),
            options={
                "maxiter": config.maximum_iterations,
                "ftol": config.function_tolerance,
                "disp": False,
            },
        )
        final = SDCVGParameters.from_array(result.x)
        success = bool(result.success)
        message = str(result.message)
        reported = float(result.fun)
        iterations = int(getattr(result, "nit", 0))
        evaluations = int(getattr(result, "nfev", counters["evaluations"]))
    except Exception as exc:  # pragma: no cover - SciPy boundary case
        exception = f"{type(exc).__name__}: {exc}"
        final = start
        success = False
        message = exception
        reported = math.nan
        iterations = 0
        evaluations = int(counters["evaluations"])
    return {
        "start": start,
        "final": final,
        "optimizer_success": success,
        "optimizer_message": message,
        "reported_objective": reported,
        "iterations": iterations,
        "function_evaluations": evaluations,
        "objective_evaluations": int(counters["evaluations"]),
        "failed_objective_evaluations": int(counters["failures"]),
        "last_objective_failure": str(counters["last_failure"]),
        "runtime_seconds": time.perf_counter() - started,
        "exception": exception,
    }


def cluster_optimised_endpoints(
    endpoints: Sequence[dict[str, Any]],
    *,
    maximum: int = MAX_RETAINED_OPTIMISED_BASINS,
) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    """Cluster valid optimised endpoints and retain the best two basins."""

    ordered = sorted(
        endpoints,
        key=lambda item: (
            float(item["validated_objective"]),
            int(item["start_index"]),
        ),
    )
    representatives: list[dict[str, Any]] = []
    assignments: list[dict[str, Any]] = []
    for item in ordered:
        values = item["final"].as_array()
        basin_index = next(
            (
                index
                for index, representative in enumerate(representatives, start=1)
                if np.allclose(
                    values,
                    representative["final"].as_array(),
                    rtol=ENDPOINT_CLUSTER_RELATIVE_TOLERANCE,
                    atol=ENDPOINT_CLUSTER_ABSOLUTE_TOLERANCE,
                )
            ),
            None,
        )
        if basin_index is None:
            representatives.append(item)
            basin_index = len(representatives)
        assignments.append(
            {
                "stage1_start_index": int(item["start_index"]),
                "stage1_candidate_kind": str(item["candidate_kind"]),
                "basin_id": basin_index,
                "basin_representative": representatives[basin_index - 1]
                is item,
                "retained_for_stage2": (
                    basin_index <= maximum
                    and representatives[basin_index - 1] is item
                ),
                "stage1_validated_objective": float(
                    item["validated_objective"]
                ),
                **{
                    f"stage1_final_{name}": value
                    for name, value in item["final"].to_dict().items()
                },
            }
        )
    return representatives[:maximum], pd.DataFrame.from_records(assignments)


def select_production_candidate(
    candidates: Sequence[dict[str, Any]],
    *,
    nested_objective: float,
    tolerance: float,
) -> dict[str, Any]:
    """Select the best endpoint and require it to be no worse than the nested Standard VG fit."""

    if not candidates:
        raise SDCVGRV20Error("no valid production endpoint candidates")
    chosen = min(
        candidates,
        key=lambda item: (
            float(item["metrics"].date_balanced_lwrmse),
            int(item["diagnostic_index"]),
        ),
    )
    if (
        float(chosen["metrics"].date_balanced_lwrmse)
        > nested_objective + tolerance
    ):
        raise SDCVGRV20Error(
            "selected production endpoint is worse than nested Standard"
        )
    return chosen


def calibrate_sdc_vg_rv20_two_stage(
    sample: pd.DataFrame,
    *,
    saved_standard: VGParameters,
    config: SDCCalibrationConfig,
    previous: SDCVGParameters | None = None,
    columns: ValidatedV3Columns | None = None,
) -> TwoStageCalibrationResult:
    """Run the multistart exploration, then refine the retained endpoints."""

    columns = columns or ValidatedV3Columns()
    config.validate()
    if not config.pricing_configuration_validated:
        raise SDCVGRV20Error("SDC COS configuration is not marked validated")
    calibration_sample = add_objective_weights(sample, columns=columns)
    if (
        len(calibration_sample) != 600
        or calibration_sample[columns.trade_date].nunique() != 60
    ):
        raise SDCVGRV20Error(
            "SDC calibration requires 60 dates and 600 rows"
        )
    window = RV20ClockWindow.from_frame(calibration_sample, columns)
    nested = SDCVGParameters.from_standard(saved_standard, 0.0)
    nesting = verify_nested_standard_vg(
        calibration_sample,
        saved_standard,
        window,
        cos_config=config.cos_config,
        standard_anchor_cos_config=config.standard_anchor_cos_config,
        columns=columns,
    )
    (
        nested_fitted,
        nested_metrics,
        nested_price_diagnostics,
        nested_bound,
        nested_parity,
    ) = _production_validate(
        calibration_sample, nested, window, config, columns
    )
    nested_objective = nested_metrics.date_balanced_lwrmse
    if abs(
        nested_objective
        - float(nesting["standard_metrics"]["date_balanced_lwrmse"])
    ) > config.nested_objective_tolerance:
        raise SDCVGRV20Error(
            "production beta-zero candidate does not reproduce Standard VG"
        )

    diagnostics: list[dict[str, Any]] = [
        {
            "stage": "production_baseline",
            "stage_candidate_index": 0,
            "candidate_kind": "nested_saved_standard_beta_0",
            "optimizer_run": False,
            "start_index": 0,
            **{f"start_{k}": v for k, v in nested.to_dict().items()},
            **{f"final_{k}": v for k, v in nested.to_dict().items()},
            "reported_objective": nested_objective,
            "validated_objective": nested_objective,
            "optimizer_success": True,
            "accepted": True,
            "chosen": False,
            "optimizer_message": "saved Standard parameters evaluated at beta=0",
            "iterations": 0,
            "function_evaluations": 0,
            "objective_evaluations": 0,
            "failed_objective_evaluations": 0,
            "last_objective_failure": "",
            "validation_failure": "",
            "runtime_seconds": 0.0,
            "basin_id": 0,
            "retained_for_stage2": False,
        }
    ]

    stage1_start = time.perf_counter()
    valid_exploration: list[dict[str, Any]] = []
    starts = deterministic_sdc_starts(
        saved_standard, config=config, previous=previous
    )
    for start_index, (kind, start) in enumerate(starts, start=1):
        item = _optimise_endpoint(
            calibration_sample,
            window,
            config,
            columns,
            start,
            anchored=False,
        )
        accepted = False
        validation_failure = ""
        validated_objective = math.nan
        if item["optimizer_success"] and math.isfinite(
            item["reported_objective"]
        ):
            try:
                counters = {"evaluations": 0, "failures": 0, "last_failure": ""}
                raw_objective = _objective_function(
                    calibration_sample,
                    window,
                    config,
                    columns,
                    anchored=False,
                    counters=counters,
                )
                validated_objective = raw_objective(item["final"].as_array())
                difference = abs(
                    validated_objective - item["reported_objective"]
                )
                tolerance = max(10.0 * config.function_tolerance, 1.0e-9)
                if difference > tolerance:
                    raise SDCVGRV20Error(
                        "raw reported and validated objectives differ"
                    )
                if validated_objective >= config.objective_failure_value:
                    raise SDCVGRV20Error("raw endpoint is a failure objective")
                accepted = True
            except (SDCVGRV20Error, VGPricingError, ValueError) as exc:
                validation_failure = str(exc)
        else:
            validation_failure = (
                item["exception"] or "optimizer did not report finite success"
            )
        endpoint = {
            **item,
            "start_index": start_index,
            "candidate_kind": kind,
            "validated_objective": validated_objective,
        }
        if accepted:
            valid_exploration.append(endpoint)
        diagnostics.append(
            {
                "stage": "raw_exploration",
                "stage_candidate_index": start_index,
                "candidate_kind": kind,
                "optimizer_run": True,
                "start_index": start_index,
                **{f"start_{k}": v for k, v in start.to_dict().items()},
                **{
                    f"final_{k}": v
                    for k, v in item["final"].to_dict().items()
                },
                "reported_objective": item["reported_objective"],
                "validated_objective": validated_objective,
                "optimizer_success": item["optimizer_success"],
                "accepted": accepted,
                "chosen": False,
                "optimizer_message": item["optimizer_message"],
                "iterations": item["iterations"],
                "function_evaluations": item["function_evaluations"],
                "objective_evaluations": item["objective_evaluations"],
                "failed_objective_evaluations": item[
                    "failed_objective_evaluations"
                ],
                "last_objective_failure": item["last_objective_failure"],
                "validation_failure": validation_failure,
                "runtime_seconds": item["runtime_seconds"],
                "basin_id": math.nan,
                "retained_for_stage2": False,
            }
        )
    stage1_seconds = time.perf_counter() - stage1_start
    if not valid_exploration:
        raise SDCVGRV20CalibrationError(
            "no raw exploration endpoint passed",
            pd.DataFrame.from_records(diagnostics),
        )
    retained, basin_diagnostics = cluster_optimised_endpoints(
        valid_exploration
    )
    assignments = {
        int(row.stage1_start_index): (int(row.basin_id), bool(row.retained_for_stage2))
        for row in basin_diagnostics.itertuples(index=False)
    }
    for row in diagnostics:
        if row["stage"] == "raw_exploration" and row["accepted"]:
            row["basin_id"], row["retained_for_stage2"] = assignments[
                int(row["start_index"])
            ]

    stage2_start = time.perf_counter()
    production_candidates: list[dict[str, Any]] = [
        {
            "diagnostic_index": 0,
            "parameters": nested,
            "fitted": nested_fitted,
            "metrics": nested_metrics,
            "price_diagnostics": nested_price_diagnostics,
            "bound": nested_bound,
            "parity": nested_parity,
            "message": "mandatory saved Standard VG beta=0 candidate",
            "iterations": 0,
            "evaluations": 0,
        }
    ]
    for refinement_index, endpoint in enumerate(retained, start=1):
        item = _optimise_endpoint(
            calibration_sample,
            window,
            config,
            columns,
            endpoint["final"],
            anchored=True,
        )
        accepted = False
        validation_failure = ""
        fitted: pd.DataFrame | None = None
        metrics: ErrorMetricsV3 | None = None
        price_diagnostics: SDCPriceDiagnostics | None = None
        bound = math.nan
        parity = math.nan
        if item["optimizer_success"] and math.isfinite(
            item["reported_objective"]
        ):
            try:
                fitted, metrics, price_diagnostics, bound, parity = (
                    _production_validate(
                        calibration_sample,
                        item["final"],
                        window,
                        config,
                        columns,
                    )
                )
                difference = abs(
                    metrics.date_balanced_lwrmse
                    - item["reported_objective"]
                )
                if difference > max(10.0 * config.function_tolerance, 1.0e-9):
                    raise SDCVGRV20Error(
                        "anchored reported and validated objectives differ"
                    )
                accepted = True
            except (SDCVGRV20Error, VGPricingError, ValueError) as exc:
                validation_failure = str(exc)
        else:
            validation_failure = (
                item["exception"] or "optimizer did not report finite success"
            )
        diagnostic_index = len(diagnostics)
        basin_id = next(
            int(row.basin_id)
            for row in basin_diagnostics.itertuples(index=False)
            if int(row.stage1_start_index) == int(endpoint["start_index"])
        )
        diagnostics.append(
            {
                "stage": "anchored_refinement",
                "stage_candidate_index": refinement_index,
                "candidate_kind": f"optimised_basin_{basin_id}",
                "optimizer_run": True,
                "start_index": int(endpoint["start_index"]),
                **{
                    f"start_{k}": v
                    for k, v in endpoint["final"].to_dict().items()
                },
                **{
                    f"final_{k}": v
                    for k, v in item["final"].to_dict().items()
                },
                "reported_objective": item["reported_objective"],
                "validated_objective": (
                    metrics.date_balanced_lwrmse
                    if metrics is not None
                    else math.nan
                ),
                "optimizer_success": item["optimizer_success"],
                "accepted": accepted,
                "chosen": False,
                "optimizer_message": item["optimizer_message"],
                "iterations": item["iterations"],
                "function_evaluations": item["function_evaluations"],
                "objective_evaluations": item["objective_evaluations"],
                "failed_objective_evaluations": item[
                    "failed_objective_evaluations"
                ],
                "last_objective_failure": item["last_objective_failure"],
                "validation_failure": validation_failure,
                "runtime_seconds": item["runtime_seconds"],
                "basin_id": basin_id,
                "retained_for_stage2": True,
            }
        )
        if accepted:
            production_candidates.append(
                {
                    "diagnostic_index": diagnostic_index,
                    "parameters": item["final"],
                    "fitted": fitted,
                    "metrics": metrics,
                    "price_diagnostics": price_diagnostics,
                    "bound": bound,
                    "parity": parity,
                    "message": item["optimizer_message"],
                    "iterations": item["iterations"],
                    "evaluations": item["function_evaluations"],
                }
            )
    stage2_seconds = time.perf_counter() - stage2_start
    chosen = select_production_candidate(
        production_candidates,
        nested_objective=nested_objective,
        tolerance=config.nested_objective_tolerance,
    )
    chosen_objective = float(chosen["metrics"].date_balanced_lwrmse)
    diagnostics[chosen["diagnostic_index"]]["chosen"] = True
    diagnostic_frame = pd.DataFrame.from_records(diagnostics)
    parameters = chosen["parameters"]
    calibration = SDCCalibrationResult(
        parameters=parameters,
        metrics=chosen["metrics"],
        fitted_sample=chosen["fitted"],
        multistart_diagnostics=diagnostic_frame,
        selected_start_index=int(chosen["diagnostic_index"]),
        optimiser_message=str(chosen["message"]),
        iterations=int(chosen["iterations"]),
        function_evaluations=int(chosen["evaluations"]),
        runtime_seconds=stage1_seconds + stage2_seconds,
        admissibility_margin=vg_admissibility_margin(
            parameters.sigma, parameters.theta, parameters.nu
        ),
        parameter_boundary_flags=(
            config.parameter_bounds.boundary_flags(parameters)
        ),
        nested_baseline_objective=nested_objective,
        objective_improvement_vs_nested=nested_objective - chosen_objective,
        price_diagnostics=chosen["price_diagnostics"],
        clock_window=window,
    )
    return TwoStageCalibrationResult(
        calibration=calibration,
        basin_diagnostics=basin_diagnostics,
        stage1_runtime_seconds=stage1_seconds,
        stage2_runtime_seconds=stage2_seconds,
    )


def checkpoint_directory_name(order: int, test_date: Any) -> str:
    """Return the canonical ordered SDC checkpoint directory name."""

    return f"date_{order:03d}_{pd.Timestamp(test_date).date().isoformat()}"


def write_sdc_checkpoint_atomic(
    root: Path,
    *,
    order: int,
    test_date: pd.Timestamp,
    fingerprint: str,
    parameters: SDCVGParameters,
    previous_parameters: SDCVGParameters | None,
    payloads: dict[str, bytes],
    metadata: dict[str, Any],
) -> Path:
    """Write a complete date checkpoint and atomically expose it."""

    if set(payloads) != set(SDC_CHECKPOINT_PAYLOAD_NAMES):
        raise SDCVGRV20Error("SDC checkpoint payload set is incomplete")
    target = root / checkpoint_directory_name(order, test_date)
    if target.exists():
        raise SDCVGRV20Error(f"refusing to overwrite checkpoint: {target}")
    temporary = Path(
        tempfile.mkdtemp(prefix=f".{target.name}.tmp-", dir=root)
    )
    try:
        for name, payload in sorted(payloads.items()):
            path = temporary / name
            with path.open("xb") as handle:
                handle.write(payload)
        manifest = {
            "schema_version": SDC_CHECKPOINT_SCHEMA_VERSION,
            "run_fingerprint": fingerprint,
            "test_date_order": order,
            "test_date": pd.Timestamp(test_date).date().isoformat(),
            "previous_parameters": (
                previous_parameters.to_dict()
                if previous_parameters is not None
                else None
            ),
            "selected_parameters": parameters.to_dict(),
            "payload_hashes_sha256": {
                name: sha256_bytes(payload)
                for name, payload in sorted(payloads.items())
            },
            "payload_sizes_bytes": {
                name: len(payload) for name, payload in sorted(payloads.items())
            },
            "metadata": metadata,
        }
        (temporary / "checkpoint_manifest.json").write_bytes(
            canonical_json_bytes(manifest)
        )
        if target.exists():
            raise SDCVGRV20Error("checkpoint appeared concurrently")
        os.rename(temporary, target)
    except Exception:
        if temporary.exists():
            for path in temporary.iterdir():
                path.unlink()
            temporary.rmdir()
        raise
    return target


def _parameters(value: dict[str, Any] | None) -> SDCVGParameters | None:
    if value is None:
        return None
    if set(value) != {"sigma", "theta", "nu", "beta"}:
        raise SDCVGRV20Error("checkpoint parameter schema mismatch")
    return SDCVGParameters(
        float(value["sigma"]),
        float(value["theta"]),
        float(value["nu"]),
        float(value["beta"]),
    )


def load_sdc_contiguous_checkpoint_prefix(
    root: Path,
    dates: Sequence[pd.Timestamp],
    fingerprint: str,
) -> list[VerifiedSDCCheckpoint]:
    """Verify directory order, payloads, run identity and warm-start chain."""

    expected_names = [
        checkpoint_directory_name(index, date)
        for index, date in enumerate(dates, start=1)
    ]
    observed = sorted(
        path.name for path in root.iterdir() if path.name.startswith("date_")
    )
    prefix_length = 0
    while (
        prefix_length < len(expected_names)
        and expected_names[prefix_length] in observed
    ):
        prefix_length += 1
    if observed != expected_names[:prefix_length]:
        raise SDCVGRV20Error(
            "SDC checkpoints are not an exact contiguous ordered prefix"
        )
    verified: list[VerifiedSDCCheckpoint] = []
    prior: SDCVGParameters | None = None
    for index, name in enumerate(observed, start=1):
        directory = root / name
        try:
            manifest = json.loads(
                (directory / "checkpoint_manifest.json").read_text(
                    encoding="utf-8"
                )
            )
        except (OSError, json.JSONDecodeError) as exc:
            raise SDCVGRV20Error("SDC checkpoint manifest is corrupt") from exc
        if (
            manifest.get("schema_version") != SDC_CHECKPOINT_SCHEMA_VERSION
            or manifest.get("run_fingerprint") != fingerprint
            or manifest.get("test_date_order") != index
            or manifest.get("test_date")
            != pd.Timestamp(dates[index - 1]).date().isoformat()
        ):
            raise SDCVGRV20Error("SDC checkpoint identity mismatch")
        if set(manifest.get("payload_hashes_sha256", {})) != set(
            SDC_CHECKPOINT_PAYLOAD_NAMES
        ):
            raise SDCVGRV20Error("SDC checkpoint payload manifest mismatch")
        for payload_name, expected_hash in manifest[
            "payload_hashes_sha256"
        ].items():
            path = directory / payload_name
            if not path.is_file() or sha256_file(path) != expected_hash:
                raise SDCVGRV20Error(
                    f"SDC checkpoint payload hash mismatch: {payload_name}"
                )
        parameters = _parameters(manifest.get("selected_parameters"))
        previous = _parameters(manifest.get("previous_parameters"))
        if parameters is None or previous != prior:
            raise SDCVGRV20Error("SDC checkpoint warm-start chain mismatch")
        verified.append(
            VerifiedSDCCheckpoint(
                order=index,
                test_date=pd.Timestamp(dates[index - 1]),
                parameters=parameters,
                previous_parameters=previous,
                directory=directory,
                manifest=manifest,
            )
        )
        prior = parameters
    return verified


def initialise_sdc_checkpoint_run(
    root: Path,
    run_identity: dict[str, Any],
) -> dict[str, Any]:
    """Create an empty run directory with its manifest."""

    if root.exists():
        raise SDCVGRV20Error(f"checkpoint root already exists: {root}")
    canonical = canonical_json_value(run_identity)
    if not isinstance(canonical, dict):
        raise SDCVGRV20Error("run identity must be a JSON object")
    root.mkdir(parents=False)
    manifest = {
        "schema_version": SDC_RUN_SCHEMA_VERSION,
        "run_fingerprint": run_fingerprint(canonical),
        "run_identity": canonical,
    }
    (root / "run_manifest.json").write_bytes(canonical_json_bytes(manifest))
    return manifest


def verify_sdc_checkpoint_run(
    root: Path,
    run_identity: dict[str, Any],
) -> dict[str, Any]:
    """Check that the run identity and fingerprint match."""

    canonical = canonical_json_value(run_identity)
    try:
        manifest = json.loads(
            (root / "run_manifest.json").read_text(encoding="utf-8")
        )
    except (OSError, json.JSONDecodeError) as exc:
        raise SDCVGRV20Error("SDC run manifest is missing or corrupt") from exc
    fingerprint = run_fingerprint(canonical)
    if (
        manifest.get("schema_version") != SDC_RUN_SCHEMA_VERSION
        or manifest.get("run_fingerprint") != fingerprint
        or manifest.get("run_identity") != canonical
    ):
        raise SDCVGRV20Error(
            "SDC run manifest does not match current inputs/configuration/code"
        )
    return manifest


def concatenate_sdc_checkpoint_csvs(
    checkpoints: Sequence[VerifiedSDCCheckpoint],
    name: str,
) -> bytes:
    """Concatenate identically headed checkpoint CSVs deterministically."""

    if name not in SDC_CHECKPOINT_PAYLOAD_NAMES:
        raise SDCVGRV20Error(f"unknown SDC checkpoint payload: {name}")
    lines: list[bytes] = []
    header: bytes | None = None
    for checkpoint in checkpoints:
        payload = (checkpoint.directory / name).read_bytes()
        current_header, separator, body = payload.partition(b"\n")
        if not separator:
            raise SDCVGRV20Error(f"invalid checkpoint CSV: {name}")
        if header is None:
            header = current_header
            lines.append(current_header + b"\n")
        elif current_header != header:
            raise SDCVGRV20Error(f"checkpoint CSV schema changed: {name}")
        lines.append(body)
    return b"".join(lines)


def finalise_sdc_results_atomic(
    checkpoint_root: Path,
    final_output: Path,
    checkpoints: Sequence[VerifiedSDCCheckpoint],
    *,
    run_manifest: dict[str, Any],
    expected_dates: int,
    expected_contracts: int,
    extra_payloads: dict[str, bytes] | None = None,
) -> None:
    """Combine all verified checkpoints and write the final outputs atomically."""

    if final_output.exists():
        raise SDCVGRV20Error(f"refusing to overwrite final output: {final_output}")
    if len(checkpoints) != expected_dates:
        raise SDCVGRV20Error("finalisation requires every planned checkpoint")
    mapping = {
        f"sdc_vg_rv20_full_{name}": name
        for name in SDC_CHECKPOINT_PAYLOAD_NAMES
    }
    payloads = {
        output: concatenate_sdc_checkpoint_csvs(checkpoints, source)
        for output, source in mapping.items()
    }
    for name, payload in (extra_payloads or {}).items():
        if name in payloads or not name:
            raise SDCVGRV20Error("invalid duplicate final extra payload")
        payloads[name] = payload
    pricing_name = "sdc_vg_rv20_full_pricing.csv"
    pricing = pd.read_csv(
        pd.io.common.BytesIO(payloads[pricing_name]), low_memory=False
    )
    if len(pricing) != expected_contracts:
        raise SDCVGRV20Error("final SDC test-contract count mismatch")
    payloads["sdc_vg_rv20_full_config.json"] = canonical_json_bytes(
        {
            "schema_version": SDC_FINAL_SCHEMA_VERSION,
            "run_fingerprint": run_manifest["run_fingerprint"],
            "run_identity": run_manifest["run_identity"],
            "completed_test_dates": [
                checkpoint.test_date.date().isoformat()
                for checkpoint in checkpoints
            ],
            "checkpoint_directory_retained": str(checkpoint_root),
        }
    )
    manifest = {
        "schema_version": SDC_FINAL_SCHEMA_VERSION,
        "run_fingerprint": run_manifest["run_fingerprint"],
        "output_hashes_sha256": {
            name: sha256_bytes(payload)
            for name, payload in sorted(payloads.items())
        },
        "checkpoint_manifest_hashes_sha256": {
            checkpoint.directory.name: sha256_file(
                checkpoint.directory / "checkpoint_manifest.json"
            )
            for checkpoint in checkpoints
        },
    }
    temporary = Path(
        tempfile.mkdtemp(prefix=f".{final_output.name}.tmp-", dir=final_output.parent)
    )
    try:
        for name, payload in sorted(payloads.items()):
            (temporary / name).write_bytes(payload)
        (temporary / "sdc_vg_rv20_full_manifest.json").write_bytes(
            canonical_json_bytes(manifest)
        )
        if final_output.exists():
            raise SDCVGRV20Error("final SDC output appeared concurrently")
        os.rename(temporary, final_output)
    except Exception:
        if temporary.exists():
            for path in temporary.iterdir():
                path.unlink()
            temporary.rmdir()
        raise


__all__ = [
    "ENDPOINT_CLUSTER_ABSOLUTE_TOLERANCE",
    "ENDPOINT_CLUSTER_RELATIVE_TOLERANCE",
    "MAX_RETAINED_OPTIMISED_BASINS",
    "PILOT_PRODUCTION_OBJECTIVE_TOLERANCE",
    "SDC_CHECKPOINT_PAYLOAD_NAMES",
    "SDC_CHECKPOINT_SCHEMA_VERSION",
    "SDC_FINAL_SCHEMA_VERSION",
    "SDC_RUN_SCHEMA_VERSION",
    "TwoStageCalibrationResult",
    "VerifiedSDCCheckpoint",
    "calibrate_sdc_vg_rv20_two_stage",
    "checkpoint_directory_name",
    "cluster_optimised_endpoints",
    "concatenate_sdc_checkpoint_csvs",
    "finalise_sdc_results_atomic",
    "initialise_sdc_checkpoint_run",
    "load_sdc_contiguous_checkpoint_prefix",
    "select_production_candidate",
    "verify_standard_full_dependency",
    "verify_sdc_checkpoint_run",
    "write_sdc_checkpoint_atomic",
]
