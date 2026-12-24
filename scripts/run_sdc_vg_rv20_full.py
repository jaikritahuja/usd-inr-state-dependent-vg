#!/usr/bin/env python3
"""Run or validate the 243-date Normalised SDC-VG-RV20 experiment."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import subprocess
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from options_study.paths import PROJECT_ROOT  # noqa: E402

from options_study.models.experiment_design_v3 import (  # noqa: E402
    SIGNED_ERROR_CONVENTION,
    build_rolling_design,
    load_primary_v3_panel,
)
from options_study.models.sdc_vg_rv20 import (  # noqa: E402
    DEFAULT_BETA_BOUNDS,
    DEFAULT_BETA_STARTS,
    SDCCalibrationConfig,
    SDCParameterBounds,
    SDCVGRV20Error,
    SDCVGParameters,
    add_sdc_price_identity_checks,
    price_sdc_vg_rv20,
)
from options_study.models.sdc_vg_rv20_run import (  # noqa: E402
    ENDPOINT_CLUSTER_ABSOLUTE_TOLERANCE,
    ENDPOINT_CLUSTER_RELATIVE_TOLERANCE,
    MAX_RETAINED_OPTIMISED_BASINS,
    PILOT_PRODUCTION_OBJECTIVE_TOLERANCE,
    SDC_CHECKPOINT_PAYLOAD_NAMES,
    SDC_CHECKPOINT_SCHEMA_VERSION,
    SDC_FINAL_SCHEMA_VERSION,
    SDC_RUN_SCHEMA_VERSION,
    VerifiedStandardDependency,
    calibrate_sdc_vg_rv20_two_stage,
    finalise_sdc_results_atomic,
    initialise_sdc_checkpoint_run,
    load_sdc_contiguous_checkpoint_prefix,
    verify_sdc_checkpoint_run,
    verify_standard_full_dependency,
    write_sdc_checkpoint_atomic,
)
from options_study.models.sdc_vg_rv20_validation import (  # noqa: E402
    COS_ORACLE_TOLERANCE,
    validate_fitted_clock_oracle,
)
from options_study.models.standard_vg_v2 import (  # noqa: E402
    ParameterBounds,
    VGParameters,
)
from options_study.models.standard_vg_v3 import (  # noqa: E402
    calculate_error_metrics_v3,
)
from options_study.models.standard_vg_v3_run import (  # noqa: E402
    EXPECTED_FIRST_DATE,
    EXPECTED_FULL_DATE_COUNT,
    EXPECTED_FULL_TEST_CONTRACTS,
    EXPECTED_LAST_DATE,
    build_full_history_plan,
    calibration_sample_identity_sha256,
    canonical_json_bytes,
    canonical_json_value,
    csv_bytes,
    run_fingerprint,
    sha256_file,
)
from options_study.models.vg_forward_pricing import (  # noqa: E402
    COSConfig,
    OracleConfig,
)

EXPECTED_BRANCH = "research/sdc-vg-v2"
VALIDATION_DATES = (
    pd.Timestamp("2024-01-01"),
    pd.Timestamp("2024-01-02"),
    pd.Timestamp("2024-01-03"),
)
PANEL_PATH = (
    PROJECT_ROOT
    / "data/processed/validated_v3/usdinr_option_primary_liquid_otm_v3.csv"
)
DAILY_STATE_PATH = (
    PROJECT_ROOT / "data/processed/validated_v3/daily_market_state_v3.csv"
)
VALIDATED_MANIFEST_PATH = (
    PROJECT_ROOT / "data/processed/validated_v3/build_manifest_v3.json"
)
STANDARD_FINAL_DIRECTORY = PROJECT_ROOT / "results/standard_vg_v3_full"
STANDARD_CHECKPOINT_ROOT = (
    PROJECT_ROOT / "results/checkpoints/standard_vg_v3_full"
)
STANDARD_PARAMETERS_PATH = (
    STANDARD_FINAL_DIRECTORY / "standard_vg_v3_full_parameters.csv"
)
STANDARD_PRICING_PATH = (
    STANDARD_FINAL_DIRECTORY / "standard_vg_v3_full_pricing.csv"
)
CHECKPOINT_ROOT = PROJECT_ROOT / "results/checkpoints/sdc_vg_rv20_full"
FINAL_OUTPUT_DIRECTORY = PROJECT_ROOT / "results/sdc_vg_rv20_full"
VALIDATION_CHECKPOINT_ROOT = (
    PROJECT_ROOT / "results/checkpoints/sdc_vg_rv20_full_validation_3date"
)
VALIDATION_OUTPUT_DIRECTORY = (
    PROJECT_ROOT / "results/sdc_vg_rv20_full_validation_3date"
)
PILOT_DIRECTORY = PROJECT_ROOT / "results/sdc_vg_rv20_pilot"
RAW_EXPLORATION_CONFIG = COSConfig(
    terms=16384, truncation_l=10.0, bound_tolerance=1.0e-9
)
PRODUCTION_INCREMENT_CONFIG = RAW_EXPLORATION_CONFIG
PRODUCTION_ANCHOR_CONFIG = COSConfig(
    terms=8192, truncation_l=10.0, bound_tolerance=1.0e-9
)
ORACLE_CONFIG = OracleConfig()
IMPLEMENTATION_PATHS = (
    Path(__file__).resolve(),
    PROJECT_ROOT / "src/options_study/models/sdc_vg_rv20_run.py",
    PROJECT_ROOT / "src/options_study/models/sdc_vg_rv20.py",
    PROJECT_ROOT / "src/options_study/models/sdc_vg_rv20_validation.py",
    PROJECT_ROOT / "src/options_study/models/vg_forward_pricing.py",
    PROJECT_ROOT / "src/options_study/models/standard_vg_v3.py",
    PROJECT_ROOT / "src/options_study/models/standard_vg_v3_run.py",
    PROJECT_ROOT / "src/options_study/models/experiment_design_v3.py",
)
REVIEW_PATHS = {
    "scripts/run_sdc_vg_rv20_full.py",
    "src/options_study/models/sdc_vg_rv20_run.py",
    "tests/test_sdc_vg_rv20_runner.py",
}


def parse_arguments(arguments: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--resume", action="store_true")
    modes.add_argument("--dry-run", action="store_true")
    modes.add_argument("--validate-three-date", action="store_true")
    parser.add_argument("--allow-review-worktree", action="store_true", help=argparse.SUPPRESS)
    parsed = parser.parse_args(arguments)
    if parsed.allow_review_worktree and not (
        parsed.dry_run or parsed.validate_three_date
    ):
        parser.error("review worktree is limited to dry-run/three-date validation")
    return parsed


def _git(*arguments: str) -> str:
    return subprocess.run(
        ["git", *arguments],
        cwd=PROJECT_ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _relative(path: Path) -> str:
    return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()


def _iso(value: Any) -> str:
    return pd.Timestamp(value).date().isoformat()


def _versions() -> dict[str, str]:
    result: dict[str, str] = {}
    for name in ("numpy", "pandas", "scipy", "pytest", "ruff", "options-study"):
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = "not-installed"
    return result


def require_worktree(*, allow_review: bool) -> tuple[str, ...]:
    status = tuple(
        line
        for line in _git(
            "status", "--porcelain=v1", "--untracked-files=all"
        ).splitlines()
        if line
    )
    if not status:
        return status
    if not allow_review:
        raise SDCVGRV20Error("production execution requires a clean worktree")
    observed = {line[3:] for line in status if line[:2] in {"??", " M"}}
    if len(observed) != len(status) or not observed.issubset(REVIEW_PATHS):
        raise SDCVGRV20Error("review worktree contains unrelated changes")
    return status


def _standard_frames() -> tuple[pd.DataFrame, pd.DataFrame]:
    return (
        pd.read_csv(
            STANDARD_PARAMETERS_PATH,
            low_memory=False,
            float_precision="round_trip",
        ),
        pd.read_csv(
            STANDARD_PRICING_PATH,
            low_memory=False,
            float_precision="round_trip",
        ),
    )


def _date_slice(frame: pd.DataFrame, test_date: pd.Timestamp) -> pd.DataFrame:
    dates = pd.to_datetime(frame["test_date"], errors="raise").dt.normalize()
    return frame.loc[dates.eq(test_date)].copy().reset_index(drop=True)


def _build_identity(
    *,
    branch: str,
    revision: str,
    plan: Sequence[Any],
    dependency: VerifiedStandardDependency,
    checkpoint_root: Path,
    final_output: Path,
    mode: str,
) -> dict[str, Any]:
    bounds = SDCParameterBounds(
        vg=ParameterBounds(), beta=DEFAULT_BETA_BOUNDS
    )
    identity = {
        "schema_version": "sdc-vg-rv20-full-identity-1",
        "branch": branch,
        "git_revision": revision,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "dependency_versions": _versions(),
        "mode": mode,
        "input_files": {
            _relative(path): {
                "sha256": sha256_file(path),
                "bytes": path.stat().st_size,
            }
            for path in (PANEL_PATH, DAILY_STATE_PATH, VALIDATED_MANIFEST_PATH)
        },
        "implementation_files": {
            _relative(path): sha256_file(path) for path in IMPLEMENTATION_PATHS
        },
        "standard_dependency": {
            "final_directory": _relative(STANDARD_FINAL_DIRECTORY),
            "checkpoint_root": _relative(STANDARD_CHECKPOINT_ROOT),
            "run_fingerprint": dependency.run_fingerprint,
            "final_manifest_sha256": dependency.final_manifest_sha256,
            "complete_results_sha256": dependency.complete_results_sha256,
            "checkpoint_manifest_hashes_sha256": (
                dependency.checkpoint_manifest_hashes_sha256
            ),
            "dates": len(dependency.dates),
            "test_contracts": dependency.test_contracts,
            "calibration_contracts": dependency.calibration_contracts,
            "training_date_records": dependency.training_date_records,
        },
        "model_protocol": {
            "model": "Normalised SDC-VG-RV20",
            "state": "lag1_realised_volatility_20d",
            "state_transformation": "training-only log, population z-score",
            "normaliser": "unweighted mean training clock equals one",
            "process_time": "clock_speed * calendar_maturity",
            "discount_time": "calendar_maturity",
            "beta_zero": "exact Standard VG production endpoint",
            "market_price": "close_price",
            "signed_error": SIGNED_ERROR_CONVENTION,
            "no_clipping": True,
            "randomness_used": False,
        },
        "calibration": {
            "stage1": {
                "purpose": "deterministic multistart exploration",
                "pricing": "raw COS",
                "cos": asdict(RAW_EXPLORATION_CONFIG),
                "starts": list(DEFAULT_BETA_STARTS),
                "previous_date_warm_start": True,
            },
            "clustering": {
                "maximum_retained_optimised_basins": (
                    MAX_RETAINED_OPTIMISED_BASINS
                ),
                "absolute_parameter_tolerance": (
                    ENDPOINT_CLUSTER_ABSOLUTE_TOLERANCE
                ),
                "relative_parameter_tolerance": (
                    ENDPOINT_CLUSTER_RELATIVE_TOLERANCE
                ),
                "baseline_is_not_an_optimised_basin": True,
            },
            "stage2": {
                "purpose": "production endpoint refinement",
                "price_formula": "P8192(1)+[P16384(a)-P16384(1)]",
                "anchor_cos": asdict(PRODUCTION_ANCHOR_CONFIG),
                "increment_cos": asdict(PRODUCTION_INCREMENT_CONFIG),
                "nested_objective_tolerance": 1.0e-12,
            },
            "bounds": asdict(bounds),
            "optimizer": "SLSQP",
            "maximum_iterations": 300,
            "function_tolerance": 1.0e-10,
            "objective_failure_value": 1.0e12,
            "invalid_evaluations": "penalised and recorded; never clipped",
        },
        "oracle": {
            "method": "adaptive Carr-Madan",
            "configuration": asdict(ORACLE_CONFIG),
            "tolerance": COS_ORACLE_TOLERANCE,
            "final_test_prices": True,
        },
        "full_plan": [entry.to_dict() for entry in plan],
        "expected_counts": {
            "dates": EXPECTED_FULL_DATE_COUNT,
            "first_date": _iso(EXPECTED_FIRST_DATE),
            "last_date": _iso(EXPECTED_LAST_DATE),
            "test_contracts": EXPECTED_FULL_TEST_CONTRACTS,
            "training_rows_per_date": 600,
            "training_dates_per_date": 60,
        },
        "checkpointing": {
            "checkpoint_schema": SDC_CHECKPOINT_SCHEMA_VERSION,
            "run_schema": SDC_RUN_SCHEMA_VERSION,
            "final_schema": SDC_FINAL_SCHEMA_VERSION,
            "root": _relative(checkpoint_root),
            "final_output": _relative(final_output),
            "atomic_date_rename": True,
            "exact_contiguous_prefix": True,
            "retained_after_finalisation": True,
            "overwrite": False,
        },
    }
    canonical = canonical_json_value(identity)
    if not isinstance(canonical, dict):
        raise SDCVGRV20Error("run identity must be a JSON object")
    return canonical


def _calibration_config() -> SDCCalibrationConfig:
    config = SDCCalibrationConfig(
        cos_config=PRODUCTION_INCREMENT_CONFIG,
        standard_anchor_cos_config=PRODUCTION_ANCHOR_CONFIG,
        parameter_bounds=SDCParameterBounds(
            vg=ParameterBounds(), beta=DEFAULT_BETA_BOUNDS
        ),
        beta_starts=DEFAULT_BETA_STARTS,
        pricing_configuration_validated=True,
    )
    config.validate()
    return config


def _metrics_record(prefix: str, metrics: Any) -> dict[str, Any]:
    return {f"{prefix}_{key}": value for key, value in metrics.to_dict().items()}


def _execute_date(
    panel: pd.DataFrame,
    *,
    test_date_order: int,
    test_date: pd.Timestamp,
    standard_order: int,
    standard_parameters: pd.DataFrame,
    standard_pricing: pd.DataFrame,
    config: SDCCalibrationConfig,
    previous: SDCVGParameters | None,
) -> tuple[SDCVGParameters, dict[str, bytes], dict[str, Any]]:
    total_start = time.perf_counter()
    design = build_rolling_design(panel, test_date)
    standard_row = _date_slice(standard_parameters, test_date).iloc[0]
    saved_standard = VGParameters(
        float(standard_row["sigma"]),
        float(standard_row["theta"]),
        float(standard_row["nu"]),
    )
    calibration_start = time.perf_counter()
    two_stage = calibrate_sdc_vg_rv20_two_stage(
        design.calibration_sample,
        saved_standard=saved_standard,
        config=config,
        previous=previous,
    )
    result = two_stage.calibration
    calibration_seconds = time.perf_counter() - calibration_start
    pricing_start = time.perf_counter()
    priced = price_sdc_vg_rv20(
        design.test_contracts,
        result.parameters,
        result.clock_window,
        cos_config=config.cos_config,
        standard_anchor_cos_config=config.standard_anchor_cos_config,
    )
    priced = add_sdc_price_identity_checks(
        priced,
        result.parameters,
        result.clock_window,
        cos_config=config.cos_config,
        standard_anchor_cos_config=config.standard_anchor_cos_config,
    )
    oracle = validate_fitted_clock_oracle(
        design.test_contracts,
        result.parameters,
        result.clock_window,
        cos_config=config.cos_config,
        oracle_config=ORACLE_CONFIG,
    )
    if (
        len(oracle) == 0
        or float(oracle["cos_oracle_absolute_difference"].max())
        > COS_ORACLE_TOLERANCE
    ):
        raise SDCVGRV20Error("final test-price Carr-Madan gate failed")
    pricing_seconds = time.perf_counter() - pricing_start
    metrics = calculate_error_metrics_v3(priced)
    saved_test = _date_slice(standard_pricing, test_date)
    identity = "validated_v3_panel_row_number"
    if not np.array_equal(
        priced[identity].to_numpy(), saved_test[identity].to_numpy()
    ):
        raise SDCVGRV20Error("SDC and Standard test identities differ")

    def insert_identity(frame: pd.DataFrame) -> pd.DataFrame:
        output = frame.copy()
        output.insert(0, "test_date", test_date)
        output.insert(1, "test_date_order", test_date_order)
        output.insert(2, "standard_test_date_order", standard_order)
        return output

    priced = insert_identity(priced)
    oracle = insert_identity(oracle)
    fitted = insert_identity(result.fitted_sample)
    diagnostics = insert_identity(result.multistart_diagnostics)
    basins = insert_identity(two_stage.basin_diagnostics)
    training_clock = result.clock_window.diagnostics(
        design.calibration_sample,
        result.parameters.beta,
        state_role="training",
    )
    test_clock = result.clock_window.diagnostics(
        design.test_contracts,
        result.parameters.beta,
        state_role="test",
    )
    clocks = insert_identity(
        pd.concat([training_clock, test_clock], ignore_index=True)
    )
    training = pd.DataFrame.from_records(
        [
            {
                "test_date": test_date,
                "test_date_order": test_date_order,
                "standard_test_date_order": standard_order,
                "training_date": date,
                "training_date_position": position,
                "calendar_days_before_test": (test_date - date).days,
            }
            for position, date in enumerate(design.training_dates, start=1)
        ]
    )
    standard_metrics = calculate_error_metrics_v3(saved_test)
    daily = pd.DataFrame.from_records(
        [
            {
                "test_date": test_date,
                "test_date_order": test_date_order,
                "standard_test_date_order": standard_order,
                **_metrics_record("sdc", metrics),
                **_metrics_record("standard", standard_metrics),
                "maximum_bound_violation": float(
                    priced["model_price_bound_violation"].max()
                ),
                "maximum_parity_residual": float(
                    priced["put_call_parity_residual"].max()
                ),
                "maximum_cos_oracle_difference": float(
                    oracle["cos_oracle_absolute_difference"].max()
                ),
            }
        ]
    )
    comparison = priced[
        [
            "test_date",
            "test_date_order",
            "standard_test_date_order",
            identity,
            "market_price",
            "model_price",
            "pricing_error",
            "clock_speed",
            "effective_vg_time",
        ]
    ].rename(
        columns={
            "model_price": "sdc_model_price",
            "pricing_error": "sdc_pricing_error",
        }
    )
    comparison = comparison.merge(
        saved_test[[identity, "model_price", "pricing_error"]].rename(
            columns={
                "model_price": "standard_model_price",
                "pricing_error": "standard_pricing_error",
            }
        ),
        on=identity,
        how="left",
        validate="one_to_one",
    )
    nested = diagnostics.loc[
        diagnostics["stage"].eq("production_baseline")
    ].copy()
    nested = nested[
        [
            "test_date",
            "test_date_order",
            "standard_test_date_order",
            "final_sigma",
            "final_theta",
            "final_nu",
            "final_beta",
            "validated_objective",
            "chosen",
        ]
    ]
    parameters = pd.DataFrame.from_records(
        [
            {
                "test_date": test_date,
                "test_date_order": test_date_order,
                "standard_test_date_order": standard_order,
                **result.parameters.to_dict(),
                "standard_sigma": saved_standard.sigma,
                "standard_theta": saved_standard.theta,
                "standard_nu": saved_standard.nu,
                "nested_standard_objective": result.nested_baseline_objective,
                "production_objective": result.metrics.date_balanced_lwrmse,
                "objective_improvement_vs_nested": (
                    result.objective_improvement_vs_nested
                ),
                "selected_diagnostic_index": result.selected_start_index,
                "stage1_runtime_seconds": two_stage.stage1_runtime_seconds,
                "stage2_runtime_seconds": two_stage.stage2_runtime_seconds,
                "calibration_runtime_seconds": calibration_seconds,
                "training_log_rv20_mean": result.clock_window.log_rv20_mean,
                "training_log_rv20_population_std": (
                    result.clock_window.log_rv20_population_std
                ),
                "training_clock_mean": float(
                    result.clock_window.training_clock_speeds(
                        result.parameters.beta
                    ).mean()
                ),
                "test_clock_speed": float(
                    test_clock["clock_speed"].iloc[0]
                ),
                **result.parameter_boundary_flags,
            }
        ]
    )
    runtime = pd.DataFrame.from_records(
        [
            {
                "test_date": test_date,
                "test_date_order": test_date_order,
                "standard_test_date_order": standard_order,
                "stage1_exploration_seconds": two_stage.stage1_runtime_seconds,
                "stage2_refinement_seconds": two_stage.stage2_runtime_seconds,
                "calibration_total_seconds": calibration_seconds,
                "test_pricing_and_oracle_seconds": pricing_seconds,
                "total_date_runtime_seconds": time.perf_counter() - total_start,
            }
        ]
    )
    payloads = {
        "parameters.csv": csv_bytes(parameters),
        "pricing.csv": csv_bytes(priced),
        "daily_metrics.csv": csv_bytes(daily),
        "training_dates.csv": csv_bytes(training),
        "calibration_sample.csv": csv_bytes(fitted),
        "multistart_diagnostics.csv": csv_bytes(diagnostics),
        "basin_diagnostics.csv": csv_bytes(basins),
        "clock_diagnostics.csv": csv_bytes(clocks),
        "nested_standard_candidate.csv": csv_bytes(nested),
        "oracle_diagnostics.csv": csv_bytes(oracle),
        "comparison.csv": csv_bytes(comparison),
        "date_runtime.csv": csv_bytes(runtime),
    }
    if set(payloads) != set(SDC_CHECKPOINT_PAYLOAD_NAMES):
        raise SDCVGRV20Error("date payload construction is incomplete")
    metadata = {
        "test_date": _iso(test_date),
        "test_date_order": test_date_order,
        "standard_test_date_order": standard_order,
        "training_dates": [_iso(value) for value in design.training_dates],
        "training_observations": len(design.calibration_sample),
        "test_observations": len(design.test_contracts),
        "calibration_sample_identity_sha256": (
            calibration_sample_identity_sha256(design.calibration_sample)
        ),
        "selected_parameters": result.parameters.to_dict(),
        "nested_standard_parameters": saved_standard.to_dict(),
        "nested_standard_objective": result.nested_baseline_objective,
        "production_objective": result.metrics.date_balanced_lwrmse,
        "retained_optimised_basins": len(basins.loc[basins["retained_for_stage2"]]),
        "invalid_objective_evaluations": int(
            diagnostics["failed_objective_evaluations"].sum()
        ),
        "maximum_cos_oracle_difference": float(
            oracle["cos_oracle_absolute_difference"].max()
        ),
    }
    return result.parameters, payloads, metadata


def _pilot_comparison(checkpoints: Sequence[Any]) -> pd.DataFrame:
    pilot_parameters = pd.read_csv(
        PILOT_DIRECTORY / "sdc_vg_rv20_pilot_parameters.csv",
        float_precision="round_trip",
    )
    pilot_pricing = pd.read_csv(
        PILOT_DIRECTORY / "sdc_vg_rv20_pilot_pricing.csv",
        low_memory=False,
        float_precision="round_trip",
    )
    pilot_daily = pd.read_csv(
        PILOT_DIRECTORY / "sdc_vg_rv20_pilot_daily_metrics.csv",
        float_precision="round_trip",
    )
    pilot_calibration = pd.read_csv(
        PILOT_DIRECTORY / "sdc_vg_rv20_pilot_calibration_sample.csv",
        low_memory=False,
        float_precision="round_trip",
    )
    pilot_diagnostics = pd.read_csv(
        PILOT_DIRECTORY / "sdc_vg_rv20_pilot_multistart_diagnostics.csv",
        float_precision="round_trip",
    )
    rows: list[dict[str, Any]] = []
    for checkpoint in checkpoints:
        new_parameters = pd.read_csv(checkpoint.directory / "parameters.csv").iloc[0]
        new_pricing = pd.read_csv(
            checkpoint.directory / "pricing.csv", low_memory=False
        )
        new_calibration = pd.read_csv(
            checkpoint.directory / "calibration_sample.csv", low_memory=False
        )
        new_diagnostics = pd.read_csv(
            checkpoint.directory / "multistart_diagnostics.csv"
        )
        new_basins = pd.read_csv(checkpoint.directory / "basin_diagnostics.csv")
        date = checkpoint.test_date
        old_parameters = _date_slice(pilot_parameters, date).iloc[0]
        old_pricing = _date_slice(pilot_pricing, date)
        old_daily = _date_slice(pilot_daily, date).iloc[0]
        old_calibration = _date_slice(pilot_calibration, date)
        old_diagnostics = _date_slice(pilot_diagnostics, date)
        identity = "validated_v3_panel_row_number"
        matched = new_pricing.merge(
            old_pricing[[identity, "model_price", "clock_speed"]].rename(
                columns={
                    "model_price": "pilot_model_price",
                    "clock_speed": "pilot_clock_speed",
                }
            ),
            on=identity,
            how="inner",
            validate="one_to_one",
        )
        if len(matched) != len(new_pricing):
            raise SDCVGRV20Error("pilot/new test pricing identities differ")
        matched_training = new_calibration.merge(
            old_calibration[[identity, "model_price", "clock_speed"]].rename(
                columns={
                    "model_price": "pilot_model_price",
                    "clock_speed": "pilot_clock_speed",
                }
            ),
            on=identity,
            how="inner",
            validate="one_to_one",
        )
        if len(matched_training) != len(new_calibration):
            raise SDCVGRV20Error("pilot/new training identities differ")
        objective_difference = float(new_parameters["production_objective"]) - float(
            old_parameters["sdc_training_objective"]
        )
        if objective_difference > PILOT_PRODUCTION_OBJECTIVE_TOLERANCE:
            raise SDCVGRV20Error(
                f"production objective fails pilot gate on {_iso(date)}"
            )
        new_metrics = calculate_error_metrics_v3(new_pricing)
        record: dict[str, Any] = {
                "test_date": date,
                "new_sigma": new_parameters["sigma"],
                "pilot_sigma": old_parameters["sigma"],
                "new_theta": new_parameters["theta"],
                "pilot_theta": old_parameters["theta"],
                "new_nu": new_parameters["nu"],
                "pilot_nu": old_parameters["nu"],
                "new_beta": new_parameters["beta"],
                "pilot_beta": old_parameters["beta"],
                "new_test_clock": new_parameters["test_clock_speed"],
                "pilot_test_clock": float(matched["pilot_clock_speed"].iloc[0]),
                "new_production_objective": new_parameters["production_objective"],
                "pilot_production_objective": old_parameters[
                    "sdc_training_objective"
                ],
                "objective_change_new_minus_pilot": objective_difference,
                "maximum_test_price_difference": float(
                    np.max(
                        np.abs(
                            matched["model_price"].to_numpy(dtype=float)
                            - matched["pilot_model_price"].to_numpy(dtype=float)
                        )
                    )
                ),
                "maximum_training_price_difference": float(
                    np.max(
                        np.abs(
                            matched_training["model_price"].to_numpy(dtype=float)
                            - matched_training[
                                "pilot_model_price"
                            ].to_numpy(dtype=float)
                        )
                    )
                ),
                "maximum_training_clock_difference": float(
                    np.max(
                        np.abs(
                            matched_training["clock_speed"].to_numpy(dtype=float)
                            - matched_training[
                                "pilot_clock_speed"
                            ].to_numpy(dtype=float)
                        )
                    )
                ),
                "new_retained_optimised_basins": int(
                    new_basins["retained_for_stage2"].astype(bool).sum()
                ),
                "pilot_accepted_optimised_endpoints": int(
                    (
                        old_diagnostics["optimizer_run"].astype(bool)
                        & old_diagnostics["accepted"].astype(bool)
                    ).sum()
                ),
                "new_invalid_objective_evaluations": int(
                    new_diagnostics["failed_objective_evaluations"].sum()
                ),
                "pilot_invalid_objective_evaluations": int(
                    old_diagnostics["failed_objective_evaluations"].sum()
                ),
                "new_runtime_seconds": new_parameters[
                    "calibration_runtime_seconds"
                ],
                "pilot_runtime_seconds": old_parameters["runtime_seconds"],
            }
        for metric in (
            "date_balanced_lwrmse",
            "pooled_lwrmse",
            "rmse",
            "mae",
            "mean_signed_error",
        ):
            record[f"new_oos_{metric}"] = float(getattr(new_metrics, metric))
            record[f"pilot_oos_{metric}"] = float(
                old_daily[f"sdc_{metric}"]
            )
        rows.append(record)
    comparison = pd.DataFrame.from_records(rows)
    comparison["speedup"] = (
        comparison["pilot_runtime_seconds"]
        / comparison["new_runtime_seconds"]
    )
    return comparison


def perform_dry_run(
    *,
    plan: Sequence[Any],
    dependency: VerifiedStandardDependency,
    run_identity: dict[str, Any],
    emit: bool = True,
) -> int:
    if FINAL_OUTPUT_DIRECTORY.exists():
        raise SDCVGRV20Error(
            f"final output already exists: {FINAL_OUTPUT_DIRECTORY}"
        )
    verified = 0
    if CHECKPOINT_ROOT.exists():
        verify_sdc_checkpoint_run(CHECKPOINT_ROOT, run_identity)
        verified = len(
            load_sdc_contiguous_checkpoint_prefix(
                CHECKPOINT_ROOT,
                tuple(entry.test_date for entry in plan),
                run_fingerprint(run_identity),
            )
        )
    pilot_runtime = pd.read_csv(
        PILOT_DIRECTORY / "sdc_vg_rv20_pilot_parameters.csv"
    )["runtime_seconds"].mean()
    validation_runtime_path = (
        VALIDATION_OUTPUT_DIRECTORY / "three_date_comparison.csv"
    )
    if validation_runtime_path.is_file():
        comparison = pd.read_csv(validation_runtime_path)
        seconds_per_date = float(comparison["new_runtime_seconds"].mean())
        projection_basis = "measured three-date accelerated validation"
    else:
        seconds_per_date = float(pilot_runtime)
        projection_basis = "conservative original-pilot runtime before validation"
    projected_seconds = seconds_per_date * EXPECTED_FULL_DATE_COUNT
    standard_checkpoint_bytes = sum(
        path.stat().st_size
        for path in STANDARD_CHECKPOINT_ROOT.rglob("*")
        if path.is_file()
    )
    projected_storage = int(standard_checkpoint_bytes * 1.35)
    if emit:
        print(
            "SDC-VG-RV20 dry run passed: "
            f"{len(plan)} dates {_iso(plan[0].test_date)}.."
            f"{_iso(plan[-1].test_date)}, "
            f"{sum(entry.test_observations for entry in plan):,} contracts."
        )
        print(
            f"Standard dependency: {len(dependency.dates)} dates, "
            f"{dependency.test_contracts:,} contracts, "
            f"fingerprint={dependency.run_fingerprint}."
        )
        print(
            "Matched design: 60 dates and 600 contracts per calibration; "
            "market prices, weights, row identities, and date order verified."
        )
        print(
            f"Protocol/code fingerprint: {run_fingerprint(run_identity)}; "
            f"implementation_hashes={len(run_identity['implementation_files'])}."
        )
        print(f"Checkpoints: {_relative(CHECKPOINT_ROOT)}")
        print(f"Final results: {_relative(FINAL_OUTPUT_DIRECTORY)}")
        print(
            f"Projected runtime: {projected_seconds / 3600:.2f} hours "
            f"({projection_basis}); projected storage: "
            f"{projected_storage / 1024**3:.2f} GiB."
        )
        print(f"Verified existing SDC checkpoints: {verified}.")
        print("DRY RUN PASSED; no files or directories were created.")
    return verified


def _run(
    *,
    panel: pd.DataFrame,
    full_plan: Sequence[Any],
    run_identity: dict[str, Any],
    checkpoint_root: Path,
    final_output: Path,
    dates: Sequence[pd.Timestamp],
    resume: bool,
    validation: bool,
) -> None:
    if final_output.exists():
        raise SDCVGRV20Error(f"refusing to overwrite {final_output}")
    if checkpoint_root.exists():
        if not resume:
            raise SDCVGRV20Error("checkpoint root exists; use --resume")
        run_manifest = verify_sdc_checkpoint_run(checkpoint_root, run_identity)
    else:
        if resume:
            raise SDCVGRV20Error("cannot resume a missing checkpoint root")
        run_manifest = initialise_sdc_checkpoint_run(
            checkpoint_root, run_identity
        )
    checkpoints = load_sdc_contiguous_checkpoint_prefix(
        checkpoint_root, dates, run_manifest["run_fingerprint"]
    )
    previous = checkpoints[-1].parameters if checkpoints else None
    standard_parameters, standard_pricing = _standard_frames()
    full_order = {entry.test_date: entry.test_date_order for entry in full_plan}
    config = _calibration_config()
    for order, date in enumerate(dates, start=1):
        if order <= len(checkpoints):
            continue
        parameters, payloads, metadata = _execute_date(
            panel,
            test_date_order=order,
            test_date=date,
            standard_order=full_order[date],
            standard_parameters=standard_parameters,
            standard_pricing=standard_pricing,
            config=config,
            previous=previous,
        )
        write_sdc_checkpoint_atomic(
            checkpoint_root,
            order=order,
            test_date=date,
            fingerprint=run_manifest["run_fingerprint"],
            parameters=parameters,
            previous_parameters=previous,
            payloads=payloads,
            metadata=metadata,
        )
        previous = parameters
        print(
            f"Completed {order:03d}/{len(dates)} {_iso(date)}: "
            f"objective={metadata['production_objective']:.12g}, "
            f"beta={parameters.beta:.10g}",
            flush=True,
        )
    checkpoints = load_sdc_contiguous_checkpoint_prefix(
        checkpoint_root, dates, run_manifest["run_fingerprint"]
    )
    expected_contracts = sum(
        entry.test_observations
        for entry in full_plan
        if entry.test_date in set(dates)
    )
    extra_payloads: dict[str, bytes] = {}
    if validation:
        comparison = _pilot_comparison(checkpoints)
        summary = {
            "objective_tolerance": PILOT_PRODUCTION_OBJECTIVE_TOLERANCE,
            "mean_speedup": float(comparison["speedup"].mean()),
            "aggregate_speedup": float(
                comparison["pilot_runtime_seconds"].sum()
                / comparison["new_runtime_seconds"].sum()
            ),
            "projected_243_date_runtime_seconds": float(
                comparison["new_runtime_seconds"].mean()
                * EXPECTED_FULL_DATE_COUNT
            ),
        }
        extra_payloads = {
            "three_date_comparison.csv": csv_bytes(comparison),
            "three_date_comparison_summary.json": canonical_json_bytes(summary),
        }
    finalise_sdc_results_atomic(
        checkpoint_root,
        final_output,
        checkpoints,
        run_manifest=run_manifest,
        expected_dates=len(dates),
        expected_contracts=expected_contracts,
        extra_payloads=extra_payloads,
    )
    if validation:
        print(comparison.to_string(index=False), flush=True)


def main(arguments: Sequence[str] | None = None) -> None:
    args = parse_arguments(arguments)
    branch = _git("branch", "--show-current")
    revision = _git("rev-parse", "HEAD")
    if branch != EXPECTED_BRANCH:
        raise SDCVGRV20Error(
            f"expected branch {EXPECTED_BRANCH}, observed {branch}"
        )
    require_worktree(allow_review=bool(args.allow_review_worktree))
    panel = load_primary_v3_panel(PANEL_PATH, DAILY_STATE_PATH)
    plan = build_full_history_plan(panel)
    dependency = verify_standard_full_dependency(
        final_directory=STANDARD_FINAL_DIRECTORY,
        checkpoint_root=STANDARD_CHECKPOINT_ROOT,
        panel=panel,
        plan=plan,
        design_builder=build_rolling_design,
    )
    if args.validate_three_date:
        checkpoint_root = VALIDATION_CHECKPOINT_ROOT
        final_output = VALIDATION_OUTPUT_DIRECTORY
        mode = "three-date-production-workflow-validation"
    else:
        checkpoint_root = CHECKPOINT_ROOT
        final_output = FINAL_OUTPUT_DIRECTORY
        mode = "243-date-production"
    identity = _build_identity(
        branch=branch,
        revision=revision,
        plan=plan,
        dependency=dependency,
        checkpoint_root=checkpoint_root,
        final_output=final_output,
        mode=mode,
    )
    json.dumps(identity, sort_keys=True, allow_nan=False)
    if args.dry_run:
        perform_dry_run(
            plan=plan,
            dependency=dependency,
            run_identity=identity,
        )
        return
    dates = VALIDATION_DATES if args.validate_three_date else tuple(
        entry.test_date for entry in plan
    )
    _run(
        panel=panel,
        full_plan=plan,
        run_identity=identity,
        checkpoint_root=checkpoint_root,
        final_output=final_output,
        dates=dates,
        resume=bool(args.resume),
        validation=bool(args.validate_three_date),
    )


if __name__ == "__main__":
    main()
