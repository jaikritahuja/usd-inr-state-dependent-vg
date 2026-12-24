#!/usr/bin/env python3
"""Run the three-date Normalised SDC-VG-RV20 pilot.

The script has no full-history mode. The Standard VG v3 pilot outputs are
loaded as the nested benchmark and are not recalibrated or rewritten.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import io
import json
import math
import os
import platform
import runpy
import shutil
import subprocess
import tempfile
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from options_study.paths import PROJECT_ROOT  # noqa: E402

from options_study.models.experiment_design_v3 import (  # noqa: E402
    SIGNED_ERROR_CONVENTION,
    add_objective_weights,
    build_rolling_design,
    load_primary_v3_panel,
)
from options_study.models.sdc_vg_rv20 import (  # noqa: E402
    DEFAULT_BETA_BOUNDS,
    DEFAULT_BETA_STARTS,
    RV20ClockWindow,
    SDCCalibrationConfig,
    SDCParameterBounds,
    SDCVGRV20Error,
    SDCVGParameters,
    add_sdc_price_identity_checks,
    calibrate_sdc_vg_rv20,
    price_sdc_vg_rv20,
    verify_nested_standard_vg,
)
from options_study.models.sdc_vg_rv20_validation import (  # noqa: E402
    SDCValidationRun,
    run_sdc_vg_rv20_validation,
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
    sha256_file,
    tree_hash,
)
from options_study.models.vg_forward_pricing import (  # noqa: E402
    COSConfig,
    OracleConfig,
)

EXPECTED_BRANCH = "research/sdc-vg-v2"
EXPECTED_BASELINE_REVISION = "15f33e0bcbb9899da4f5dea810f5a1ac61dbe17c"
EXPECTED_TEST_DATES = (
    pd.Timestamp("2024-01-01"),
    pd.Timestamp("2024-01-02"),
    pd.Timestamp("2024-01-03"),
)
EXPECTED_TEST_CONTRACTS = 167
EXPECTED_TRAINING_ROWS_PER_DATE = 600
EXPECTED_TRAINING_DATES_PER_DATE = 60

PANEL_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "validated_v3"
    / "usdinr_option_primary_liquid_otm_v3.csv"
)
DAILY_STATE_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "validated_v3"
    / "daily_market_state_v3.csv"
)
DATA_DICTIONARY_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "validated_v3"
    / "data_dictionary_v3.csv"
)
VALIDATED_V3_MANIFEST_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "validated_v3"
    / "build_manifest_v3.json"
)
STANDARD_PILOT_DIRECTORY = (
    PROJECT_ROOT / "results" / "standard_vg_v3_pilot"
)
STANDARD_PARAMETERS_PATH = (
    STANDARD_PILOT_DIRECTORY
    / "standard_vg_v3_pilot_parameters.csv"
)
STANDARD_PRICING_PATH = (
    STANDARD_PILOT_DIRECTORY
    / "standard_vg_v3_pilot_pricing.csv"
)
STANDARD_DAILY_PATH = (
    STANDARD_PILOT_DIRECTORY
    / "standard_vg_v3_pilot_daily_metrics.csv"
)
STANDARD_TRAINING_PATH = (
    STANDARD_PILOT_DIRECTORY
    / "standard_vg_v3_pilot_training_dates.csv"
)
STANDARD_CALIBRATION_PATH = (
    STANDARD_PILOT_DIRECTORY
    / "standard_vg_v3_pilot_calibration_sample.csv"
)
STANDARD_CONFIG_PATH = (
    STANDARD_PILOT_DIRECTORY / "standard_vg_v3_pilot_config.json"
)
OUTPUT_DIRECTORY = PROJECT_ROOT / "results" / "sdc_vg_rv20_pilot"

STANDARD_ANCHOR_CONFIG = COSConfig(
    terms=8192,
    truncation_l=10.0,
    bound_tolerance=1.0e-9,
)
STATE_INCREMENT_CONFIG = COSConfig(
    terms=16384,
    truncation_l=10.0,
    bound_tolerance=1.0e-9,
)
ORACLE_CONFIG = OracleConfig()
PARAMETER_BOUNDARY_COLUMNS = tuple(
    f"{parameter}_at_{side}_bound"
    for parameter in ("sigma", "theta", "nu", "beta")
    for side in ("lower", "upper")
)

NEW_REVIEW_PATHS = {
    "src/options_study/models/sdc_vg_rv20.py",
    "src/options_study/models/sdc_vg_rv20_validation.py",
    "scripts/run_sdc_vg_rv20_pilot.py",
    "tests/test_sdc_vg_rv20.py",
}
STANDARD_RUNNER_PATH = PROJECT_ROOT / "scripts" / "run_standard_vg_v3.py"
STANDARD_RUNNER_TREE_HASH = (
    "2a51bd48d182576ee781e764636c21c7c72b1a8ecac580e73967a51d4c4012e8"
)
ADDITIONAL_PROTECTED_HASHES = {
    "scripts/run_standard_vg_v3.py": STANDARD_RUNNER_TREE_HASH,
    "src/options_study/models/standard_vg_v3_run.py": (
        "4128ae8700490b1a87278a48f9d2a8cddc9e61ab32c9f0561393bcd58ee864f1"
    ),
    "tests/test_standard_vg_v3_runner.py": (
        "9742e85bce644968700667db6fdd69ce7d0f4bbc038ec324efc320d1752886d6"
    ),
}

NEW_IMPLEMENTATION_PATHS = (
    PROJECT_ROOT / "src/options_study/models/sdc_vg_rv20.py",
    PROJECT_ROOT / "src/options_study/models/sdc_vg_rv20_validation.py",
    Path(__file__).resolve(),
    PROJECT_ROOT / "tests/test_sdc_vg_rv20.py",
)
REUSED_IMPLEMENTATION_PATHS = (
    PROJECT_ROOT / "src/options_study/models/vg_pricing.py",
    PROJECT_ROOT / "src/options_study/models/vg_forward_pricing.py",
    PROJECT_ROOT / "src/options_study/models/experiment_design_v3.py",
    PROJECT_ROOT / "src/options_study/models/standard_vg_v2.py",
    PROJECT_ROOT / "src/options_study/models/standard_vg_v3.py",
)


def _git_output(*arguments: str) -> str:
    result = subprocess.run(
        ["git", *arguments],
        cwd=PROJECT_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _relative(path: Path) -> str:
    return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()


def _iso_date(value: Any) -> str:
    return pd.Timestamp(value).date().isoformat()


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _canonical_json_bytes(value: Any) -> bytes:
    return (
        json.dumps(
            value,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        ).encode("utf-8")
        + b"\n"
    )


def _format_frame_for_csv(frame: pd.DataFrame) -> pd.DataFrame:
    output = frame.copy()
    date_columns = {
        name
        for name in output.columns
        if name.endswith("_date")
        or name in {"trade_date", "expiry_date", "test_date", "training_date"}
    }
    for name in sorted(date_columns):
        if name in output:
            parsed = pd.to_datetime(output[name], errors="coerce")
            output[name] = parsed.dt.strftime("%Y-%m-%d").where(
                parsed.notna(), ""
            )
    return output


def _csv_bytes(frame: pd.DataFrame) -> bytes:
    return _format_frame_for_csv(frame).to_csv(
        index=False,
        lineterminator="\n",
        float_format="%.17g",
    ).encode("utf-8")


def _installed_versions() -> dict[str, str]:
    names = (
        "numpy",
        "pandas",
        "scipy",
        "matplotlib",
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


def _expected_protected_hashes() -> dict[str, str]:
    if tree_hash(
        PROJECT_ROOT, STANDARD_RUNNER_PATH
    ) != STANDARD_RUNNER_TREE_HASH:
        raise SDCVGRV20Error(
            "reviewed Standard VG v3 runner no longer matches its checkpoint"
        )
    namespace = runpy.run_path(str(STANDARD_RUNNER_PATH))
    baseline = dict(namespace["PROTECTED_TREE_HASHES"])
    baseline.update(ADDITIONAL_PROTECTED_HASHES)
    return baseline


def verify_protected_trees() -> dict[str, str]:
    """Check the hashes of the protected data, code and result paths."""

    expected = _expected_protected_hashes()
    observed: dict[str, str] = {}
    for relative, expected_hash in expected.items():
        path = PROJECT_ROOT / relative
        if not path.exists():
            raise SDCVGRV20Error(f"protected path is absent: {relative}")
        observed[relative] = tree_hash(PROJECT_ROOT, path)
        if observed[relative] != expected_hash:
            raise SDCVGRV20Error(
                f"protected path changed: {relative}; expected "
                f"{expected_hash}, observed {observed[relative]}"
            )
    return observed


def validate_review_worktree() -> None:
    """Allow only the four SDC implementation files to have uncommitted changes."""

    status = _git_output("status", "--porcelain=v1", "--untracked-files=all")
    observed: set[str] = set()
    for line in status.splitlines():
        if not line:
            continue
        code = line[:2]
        path = line[3:]
        if code != "??":
            raise SDCVGRV20Error(
                f"existing tracked file changed during SDC work: {line}"
            )
        observed.add(path)
    if observed != NEW_REVIEW_PATHS:
        raise SDCVGRV20Error(
            "SDC review worktree differs from the four intended new paths; "
            f"observed {sorted(observed)}"
        )


def verify_standard_pilot_manifest() -> dict[str, int]:
    """Check the input, code and output hashes in the Standard VG pilot manifest."""

    config = json.loads(STANDARD_CONFIG_PATH.read_text(encoding="utf-8"))
    failures: list[str] = []
    input_count = 0
    for relative, metadata in config["input_files"].items():
        input_count += 1
        if sha256_file(PROJECT_ROOT / relative) != metadata["sha256"]:
            failures.append(f"input:{relative}")
    implementation_count = 0
    for relative, expected in config["implementation_files"].items():
        implementation_count += 1
        if sha256_file(PROJECT_ROOT / relative) != expected:
            failures.append(f"implementation:{relative}")
    output_count = 0
    for name, expected in config["output_hashes_sha256"].items():
        output_count += 1
        if sha256_file(STANDARD_PILOT_DIRECTORY / name) != expected:
            failures.append(f"output:{name}")
    if failures:
        raise SDCVGRV20Error(
            f"Standard VG pilot manifest verification failed: {failures}"
        )
    return {
        "input_hashes_verified": input_count,
        "implementation_hashes_verified": implementation_count,
        "output_hashes_verified": output_count,
    }


def _load_standard_artifacts() -> dict[str, pd.DataFrame]:
    paths = {
        "parameters": STANDARD_PARAMETERS_PATH,
        "pricing": STANDARD_PRICING_PATH,
        "daily": STANDARD_DAILY_PATH,
        "training": STANDARD_TRAINING_PATH,
        "calibration": STANDARD_CALIBRATION_PATH,
    }
    return {
        name: pd.read_csv(
            path,
            low_memory=False,
            float_precision="round_trip",
        )
        for name, path in paths.items()
    }


def _date_slice(frame: pd.DataFrame, date: pd.Timestamp) -> pd.DataFrame:
    dates = pd.to_datetime(frame["test_date"], errors="coerce").dt.normalize()
    return frame.loc[dates.eq(date)].copy().reset_index(drop=True)


def _metrics_to_dict(metrics: Any) -> dict[str, float | int]:
    return metrics.to_dict()


def _verify_saved_identity_and_nesting(
    *,
    test_date: pd.Timestamp,
    design: Any,
    standard: dict[str, pd.DataFrame],
    parameters: VGParameters,
    clock_window: RV20ClockWindow,
    cos_config: COSConfig,
) -> tuple[dict[str, Any], dict[str, Any]]:
    saved_calibration = _date_slice(standard["calibration"], test_date)
    saved_test = _date_slice(standard["pricing"], test_date)
    identity_column = "validated_v3_panel_row_number"
    if not np.array_equal(
        design.calibration_sample[identity_column].to_numpy(),
        saved_calibration[identity_column].to_numpy(),
    ):
        raise SDCVGRV20Error(
            f"calibration identities differ on {_iso_date(test_date)}"
        )
    if not np.array_equal(
        design.test_contracts[identity_column].to_numpy(),
        saved_test[identity_column].to_numpy(),
    ):
        raise SDCVGRV20Error(
            f"test identities differ on {_iso_date(test_date)}"
        )
    calibration_check = verify_nested_standard_vg(
        design.calibration_sample,
        parameters,
        clock_window,
        cos_config=cos_config,
        standard_anchor_cos_config=STANDARD_ANCHOR_CONFIG,
    )
    test_check = verify_nested_standard_vg(
        design.test_contracts,
        parameters,
        clock_window,
        cos_config=cos_config,
        standard_anchor_cos_config=STANDARD_ANCHOR_CONFIG,
    )
    for name, check, saved in (
        ("calibration", calibration_check, saved_calibration),
        ("test", test_check, saved_test),
    ):
        saved_difference = float(
            np.max(
                np.abs(
                    np.asarray(check["standard_prices"], dtype=float)
                    - saved["model_price"].to_numpy(dtype=float)
                ),
                initial=0.0,
            )
        )
        check["maximum_recomputed_standard_vs_saved_price_difference"] = (
            saved_difference
        )
        if saved_difference > 5.0e-12:
            raise SDCVGRV20Error(
                f"{name} saved Standard prices do not reproduce"
            )
    saved_parameter_row = _date_slice(
        standard["parameters"], test_date
    ).iloc[0]
    saved_daily_row = _date_slice(standard["daily"], test_date).iloc[0]
    calibration_objective_difference = abs(
        float(
            calibration_check["sdc_beta_zero_metrics"][
                "date_balanced_lwrmse"
            ]
        )
        - float(saved_parameter_row["calibration_date_balanced_lwrmse"])
    )
    metric_differences: dict[str, float] = {}
    for name in (
        "date_balanced_lwrmse",
        "pooled_lwrmse",
        "rmse",
        "mae",
        "mean_signed_error",
    ):
        metric_differences[name] = abs(
            float(test_check["sdc_beta_zero_metrics"][name])
            - float(saved_daily_row[name])
        )
    if calibration_objective_difference > 1.0e-12:
        raise SDCVGRV20Error(
            "nested calibration objective differs from saved Standard VG"
        )
    if max(metric_differences.values(), default=0.0) > 1.0e-12:
        raise SDCVGRV20Error(
            "nested test metrics differ from saved Standard VG"
        )
    summary = {
        "test_date": test_date,
        "calibration_rows": len(saved_calibration),
        "test_rows": len(saved_test),
        "maximum_calibration_price_difference": calibration_check[
            "maximum_absolute_price_difference"
        ],
        "maximum_test_price_difference": test_check[
            "maximum_absolute_price_difference"
        ],
        "maximum_saved_calibration_price_difference": calibration_check[
            "maximum_recomputed_standard_vs_saved_price_difference"
        ],
        "maximum_saved_test_price_difference": test_check[
            "maximum_recomputed_standard_vs_saved_price_difference"
        ],
        "calibration_objective_difference": (
            calibration_objective_difference
        ),
        "maximum_test_metric_difference": max(
            metric_differences.values(), default=0.0
        ),
        "nested_check_pass": True,
    }
    return summary, {
        "saved_calibration": saved_calibration,
        "saved_test": saved_test,
        "calibration_check": calibration_check,
        "test_check": test_check,
    }


def _objective_basins(values: Sequence[float]) -> int:
    finite = sorted(float(value) for value in values if math.isfinite(value))
    if not finite:
        return 0
    basins = 1
    previous = finite[0]
    for value in finite[1:]:
        if (
            abs(value - previous) > 1.0e-7
            and abs(value / previous - 1.0) > 1.0e-4
        ):
            basins += 1
        previous = value
    return basins


def _parameter_record(
    test_date: pd.Timestamp,
    design: Any,
    result: Any,
    test_clock: pd.DataFrame,
) -> dict[str, Any]:
    diagnostics = result.multistart_diagnostics
    accepted = diagnostics.loc[diagnostics["accepted"].astype(bool)]
    objectives = accepted["validated_objective"].to_numpy(dtype=float)
    training_clock = result.clock_window.training_clock_speeds(
        result.parameters.beta
    )
    record = {
        "test_date": test_date,
        **result.parameters.to_dict(),
        "convergence": True,
        "training_start_date": design.training_dates[0],
        "training_end_date": design.training_dates[-1],
        "training_unique_dates": len(design.training_dates),
        "training_observations": len(design.calibration_sample),
        "test_observations": len(design.test_contracts),
        "selected_start_index": result.selected_start_index,
        "optimizer_message": result.optimiser_message,
        "iterations": result.iterations,
        "function_evaluations": result.function_evaluations,
        "runtime_seconds": result.runtime_seconds,
        "admissibility_margin": result.admissibility_margin,
        "nested_standard_training_objective": (
            result.nested_baseline_objective
        ),
        "sdc_training_objective": (
            result.metrics.date_balanced_lwrmse
        ),
        "training_objective_improvement_vs_standard": (
            result.objective_improvement_vs_nested
        ),
        "training_clock_mean": float(training_clock.mean()),
        "training_clock_minimum": float(training_clock.min()),
        "training_clock_maximum": float(training_clock.max()),
        "test_clock_speed": float(test_clock["clock_speed"].iloc[0]),
        "relative_clock_multiplier_per_one_sd": math.exp(
            result.parameters.beta
        ),
        "accepted_candidates": len(accepted),
        "objective_basin_count": _objective_basins(objectives),
        "accepted_objective_minimum": float(objectives.min()),
        "accepted_objective_maximum": float(objectives.max()),
        "accepted_objective_spread": float(
            objectives.max() - objectives.min()
        ),
        **result.parameter_boundary_flags,
        **result.price_diagnostics.to_dict(),
    }
    return record


def _comparison_frame(
    priced: pd.DataFrame,
    saved_standard: pd.DataFrame,
) -> pd.DataFrame:
    identity = "validated_v3_panel_row_number"
    columns = [
        identity,
        "trade_date",
        "expiry_date",
        "option_type",
        "strike",
        "market_price",
        "volume",
        "open_interest",
        "pricing_forward_futures_close",
        "india_rate_continuous",
        "years_to_expiry",
        "lag1_realised_volatility_20d",
        "clock_speed",
        "effective_vg_time",
        "model_price",
        "pricing_error",
    ]
    sdc = priced[columns].rename(
        columns={
            "model_price": "sdc_model_price",
            "pricing_error": "sdc_pricing_error",
        }
    )
    standard = saved_standard[
        [identity, "model_price", "pricing_error"]
    ].rename(
        columns={
            "model_price": "standard_model_price",
            "pricing_error": "standard_pricing_error",
        }
    )
    matched = sdc.merge(
        standard,
        on=identity,
        how="inner",
        validate="one_to_one",
    )
    if len(matched) != len(priced):
        raise SDCVGRV20Error("matched Standard/SDC comparison is incomplete")
    matched["sdc_minus_standard_model_price"] = (
        matched["sdc_model_price"] - matched["standard_model_price"]
    )
    matched["absolute_error_improvement_sdc_vs_standard"] = (
        matched["standard_pricing_error"].abs()
        - matched["sdc_pricing_error"].abs()
    )
    matched["squared_error_improvement_sdc_vs_standard"] = (
        matched["standard_pricing_error"] ** 2
        - matched["sdc_pricing_error"] ** 2
    )
    return matched


def _daily_record(
    test_date: pd.Timestamp,
    sdc_metrics: Any,
    standard_row: pd.Series,
    priced: pd.DataFrame,
    fitted_oracle: pd.DataFrame,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "test_date": test_date,
        "convergence": True,
        **{
            f"sdc_{name}": value
            for name, value in _metrics_to_dict(sdc_metrics).items()
        },
    }
    for name in (
        "date_balanced_lwrmse",
        "pooled_lwrmse",
        "rmse",
        "mae",
        "mean_signed_error",
    ):
        standard_value = float(standard_row[name])
        sdc_value = float(getattr(sdc_metrics, name))
        result[f"standard_{name}"] = standard_value
        result[f"{name}_change_sdc_minus_standard"] = (
            sdc_value - standard_value
        )
    result.update(
        {
            "maximum_bound_violation": float(
                priced["model_price_bound_violation"].max()
            ),
            "maximum_parity_residual": float(
                priced["put_call_parity_residual"].max()
            ),
            "fitted_clock_oracle_contracts": len(fitted_oracle),
            "maximum_fitted_clock_cos_oracle_difference": float(
                fitted_oracle[
                    "cos_oracle_absolute_difference"
                ].max()
            ),
        }
    )
    return result


def _figure_bytes(
    daily: pd.DataFrame,
    clock: pd.DataFrame,
) -> bytes:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    positions = np.arange(len(daily))
    width = 0.36
    axes[0].bar(
        positions - width / 2,
        daily["standard_date_balanced_lwrmse"],
        width,
        label="Standard VG v3",
        color="#64748b",
    )
    axes[0].bar(
        positions + width / 2,
        daily["sdc_date_balanced_lwrmse"],
        width,
        label="Normalised SDC-VG-RV20",
        color="#0f766e",
    )
    axes[0].set_xticks(
        positions,
        pd.to_datetime(daily["test_date"]).dt.strftime("%Y-%m-%d"),
        rotation=20,
        ha="right",
    )
    axes[0].set_ylabel("OOS date-balanced LWRMSE (INR)")
    axes[0].set_title("Matched out-of-sample pricing error")
    axes[0].legend(frameon=False, fontsize=8)
    training = clock.loc[clock["state_role"].eq("training")]
    for test_date, group in training.groupby("test_date", sort=True):
        ordered = group.sort_values("standardised_log_rv20")
        beta = float(ordered["beta"].iloc[0])
        axes[1].plot(
            ordered["standardised_log_rv20"],
            ordered["clock_speed"],
            label=f"{_iso_date(test_date)} β={beta:.3f}",
        )
    tests = clock.loc[clock["state_role"].eq("test")]
    axes[1].scatter(
        tests["standardised_log_rv20"],
        tests["clock_speed"],
        marker="x",
        color="black",
        label="test-date state",
        zorder=5,
    )
    axes[1].axhline(1.0, color="#94a3b8", linewidth=0.8)
    axes[1].set_xlabel("Training-standardised log lagged RV20")
    axes[1].set_ylabel("Normalised clock speed")
    axes[1].set_title("Fitted RV20 clock")
    axes[1].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    buffer = io.BytesIO()
    fig.savefig(
        buffer,
        format="png",
        dpi=160,
        metadata={"Software": "options-study"},
    )
    plt.close(fig)
    return buffer.getvalue()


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


def _comparison_table(daily: pd.DataFrame) -> pd.DataFrame:
    table = daily[
        [
            "test_date",
            "standard_date_balanced_lwrmse",
            "sdc_date_balanced_lwrmse",
            "date_balanced_lwrmse_change_sdc_minus_standard",
            "standard_rmse",
            "sdc_rmse",
            "standard_mae",
            "sdc_mae",
        ]
    ].copy()
    table["test_date"] = pd.to_datetime(
        table["test_date"]
    ).dt.strftime("%Y-%m-%d")
    for column in table.columns[1:]:
        table[column] = table[column].map(lambda value: f"{value:.8f}")
    return table


def _technical_report(
    *,
    validation: SDCValidationRun,
    parameters: pd.DataFrame,
    daily: pd.DataFrame,
    aggregate: dict[str, Any],
    runtime_seconds: float,
) -> str:
    comparison = _markdown_table(_comparison_table(daily))
    beta_rows = parameters[
        [
            "test_date",
            "beta",
            "training_clock_minimum",
            "training_clock_maximum",
            "test_clock_speed",
            "accepted_candidates",
            "objective_basin_count",
            "beta_at_lower_bound",
            "beta_at_upper_bound",
        ]
    ].copy()
    beta_rows["test_date"] = pd.to_datetime(
        beta_rows["test_date"]
    ).dt.strftime("%Y-%m-%d")
    for column in (
        "beta",
        "training_clock_minimum",
        "training_clock_maximum",
        "test_clock_speed",
    ):
        beta_rows[column] = beta_rows[column].map(
            lambda value: f"{value:.8g}"
        )
    return (
        "# Normalised SDC-VG-RV20 three-date pilot\n\n"
        "## Specification\n\n"
        "For each 60-date training window, "
        "`x_d=log(lag1_realised_volatility_20d)`, "
        "`z_d=(x_d-mu_W)/s_W`, and "
        "`a_d(beta)=exp(beta*z_d-log(mean_W(exp(beta*z))))`. "
        "The VG process time is `tau_d=a_d*T_d`, while discounting remains "
        "`exp(-r_india*T_d)`. The pricing forward is the exact same-date, "
        "same-expiry NSE futures close. At beta zero the model is exactly "
        "the frozen Standard VG v3 numerical benchmark.\n\n"
        "The COS implementation uses the frozen `N=8192,L=10` Standard "
        "price plus the `N=16384,L=10` state-clock increment relative to "
        "clock one. Raw N=8192 failed two ex-ante near-admissibility "
        "low-clock cases; the anchored high-order increment passed without "
        "weakening the 2.5e-5 oracle/convergence gate.\n\n"
        "## Numerical validation\n\n"
        f"- Clock grid: {validation.summary['clock_speed_grid']}.\n"
        "- Maximum COS/oracle difference: "
        f"{validation.summary['maximum_cos_oracle_absolute_difference']:.12g}.\n"
        "- Maximum higher-N difference: "
        f"{validation.summary['maximum_difference_vs_higher_n']:.12g}.\n"
        "- Maximum wider-L difference: "
        f"{validation.summary['maximum_difference_vs_wider_l']:.12g}.\n"
        "- Maximum parity residual: "
        f"{validation.summary['maximum_parity_residual']:.12g}.\n"
        "- Maximum bound violation: "
        f"{validation.summary['maximum_bound_violation']:.12g}.\n"
        "- Maximum Brownian-limit difference: "
        f"{validation.summary['maximum_brownian_limit_difference']:.12g}.\n"
        "- Maximum beta-zero price difference: "
        f"{validation.summary['maximum_beta_zero_price_difference']:.12g}.\n\n"
        "## Matched pilot comparison\n\n"
        f"{comparison}\n\n"
        "Aggregate Standard date-balanced LWRMSE: "
        f"{aggregate['standard']['date_balanced_lwrmse']:.10g}; "
        "aggregate SDC: "
        f"{aggregate['sdc']['date_balanced_lwrmse']:.10g}. "
        "A negative SDC-minus-Standard change is an improvement.\n\n"
        "## Clock and identification diagnostics\n\n"
        f"{_markdown_table(beta_rows)}\n\n"
        "Every calibration retained the exact saved Standard VG beta-zero "
        "candidate. The selected SDC objective could not be worse than that "
        "candidate. Accepted endpoint spreads and objective-basin counts are "
        "reported in the CSV diagnostics. Any identification statement is "
        "restricted to these three dates.\n\n"
        "## Information-set scope\n\n"
        "This is rolling out-of-sample conditional pricing, not a fully "
        "ex-ante trading forecast. Parameters and RV20 normalisation use "
        "only the preceding 60 eligible dates; contemporaneous futures, "
        "discount factors, volume and open interest are valuation/ranking "
        "inputs. Signed error is "
        f"`{SIGNED_ERROR_CONVENTION}`.\n\n"
        f"Pilot wall-clock runtime: {runtime_seconds:.3f} seconds. No "
        "59-date or 243-date experiment was run.\n"
    )


def _professor_brief(
    daily: pd.DataFrame,
    parameters: pd.DataFrame,
    aggregate: dict[str, Any],
) -> str:
    comparison = _markdown_table(_comparison_table(daily))
    beta_summary = ", ".join(
        f"{_iso_date(row.test_date)}: β={row.beta:.4f}, "
        f"training clock [{row.training_clock_minimum:.3f}, "
        f"{row.training_clock_maximum:.3f}], "
        f"test clock {row.test_clock_speed:.3f}"
        for row in parameters.itertuples(index=False)
    )
    change = (
        aggregate["sdc"]["date_balanced_lwrmse"]
        - aggregate["standard"]["date_balanced_lwrmse"]
    )
    direction = "improved" if change < 0.0 else "worsened"
    return (
        "# Normalised SDC-VG-RV20: three-date research brief\n\n"
        "## Question\n\n"
        "Does allowing Variance Gamma business time to run faster or slower "
        "with the prior day's 20-day USD/INR realised volatility improve "
        "out-of-sample option pricing relative to the matched Standard VG "
        "benchmark?\n\n"
        "## Why forward synchronisation matters\n\n"
        "Earlier work showed that exact NSE futures closes aligned much "
        "better with call-put parity than the non-synchronous FBIL "
        "spot/rate-implied forward. Both models therefore use the exact "
        "same-date, same-expiry NSE futures close and India discount factor. "
        "FBIL remains only the source of lagged volatility state.\n\n"
        "## Model in plain language\n\n"
        "Within each 60-date window, log lagged RV20 is standardised using "
        "training dates only. The clock is "
        "`a_d=exp(beta*z_d)/mean_training(exp(beta*z))`; its training mean "
        "is one. VG process time becomes `a_d*T`, but calendar discounting "
        "still uses `T`. A positive beta makes the clock faster when RV20 "
        "is high; a one-standard-deviation increase changes relative speed "
        "by `exp(beta)`. Beta may be negative. Beta zero reproduces Standard "
        "VG exactly.\n\n"
        "## Exact matched design\n\n"
        "The dates are 2024-01-01, 2024-01-02 and 2024-01-03. Each model uses "
        "the identical 600-contract calibration sample: 10 contracts on "
        "each of the preceding 60 eligible dates, split 5 CE/5 PE, with "
        "equal total date weight. All 167 eligible test contracts are "
        "evaluated. Standard VG was not recalibrated.\n\n"
        f"{comparison}\n\n"
        "Aggregate date-balanced LWRMSE "
        f"{direction} by {abs(change):.8f} INR "
        f"(Standard {aggregate['standard']['date_balanced_lwrmse']:.8f}; "
        f"SDC {aggregate['sdc']['date_balanced_lwrmse']:.8f}).\n\n"
        f"Clock estimates: {beta_summary}.\n\n"
        "## Limitations and next test\n\n"
        "Three dates cannot establish statistical significance, full-period "
        "identification, or economic superiority. Same-day liquidity remains "
        "part of conditional sample construction, so this is not a trading "
        "forecast. The next decision—after independent review—is whether to "
        "run one checkpointed 243-date matched experiment and evaluate the "
        "distribution and stability of out-of-sample improvements.\n"
    )


def _assert_frames(frames: dict[str, pd.DataFrame]) -> None:
    for name, frame in frames.items():
        numeric = frame.select_dtypes(include=[np.number])
        if not numeric.empty and np.isinf(
            numeric.to_numpy(dtype=float, na_value=np.nan)
        ).any():
            raise SDCVGRV20Error(f"{name} contains infinity")


def _write_output_atomic(
    payloads: dict[str, bytes],
    config_payload: bytes,
) -> None:
    if OUTPUT_DIRECTORY.exists():
        raise SDCVGRV20Error(
            f"refusing to overwrite {OUTPUT_DIRECTORY}"
        )
    temporary = Path(
        tempfile.mkdtemp(
            prefix=f".{OUTPUT_DIRECTORY.name}.tmp-",
            dir=OUTPUT_DIRECTORY.parent,
        )
    )
    try:
        for name, payload in sorted(payloads.items()):
            with (temporary / name).open("xb") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
        with (
            temporary / "sdc_vg_rv20_pilot_config.json"
        ).open("xb") as handle:
            handle.write(config_payload)
            handle.flush()
            os.fsync(handle.fileno())
        if OUTPUT_DIRECTORY.exists():
            raise SDCVGRV20Error(
                "SDC pilot output appeared concurrently"
            )
        os.rename(temporary, OUTPUT_DIRECTORY)
    except Exception:
        if temporary.exists():
            shutil.rmtree(temporary)
        raise


def main() -> None:
    """Validate inputs and run the three SDC pilot dates."""

    wall_start = time.perf_counter()
    branch = _git_output("branch", "--show-current")
    revision = _git_output("rev-parse", "HEAD")
    if branch != EXPECTED_BRANCH:
        raise SDCVGRV20Error(
            f"expected branch {EXPECTED_BRANCH}, observed {branch}"
        )
    if revision != EXPECTED_BASELINE_REVISION:
        raise SDCVGRV20Error(
            "reviewed Standard VG v3 full-run checkpoint is not HEAD"
        )
    if OUTPUT_DIRECTORY.exists():
        raise SDCVGRV20Error(
            f"refusing to overwrite {OUTPUT_DIRECTORY}"
        )
    validate_review_worktree()
    protected_before = verify_protected_trees()
    standard_manifest_verification = verify_standard_pilot_manifest()
    panel = load_primary_v3_panel(PANEL_PATH, DAILY_STATE_PATH)
    standard = _load_standard_artifacts()
    standard_parameter_dates = tuple(
        pd.to_datetime(
            standard["parameters"]["test_date"], errors="raise"
        ).dt.normalize()
    )
    if standard_parameter_dates != EXPECTED_TEST_DATES:
        raise SDCVGRV20Error("saved Standard pilot dates are unexpected")

    first_design = build_rolling_design(panel, EXPECTED_TEST_DATES[0])
    first_standard_row = standard["parameters"].iloc[0]
    first_standard = VGParameters(
        float(first_standard_row["sigma"]),
        float(first_standard_row["theta"]),
        float(first_standard_row["nu"]),
    )
    validation = run_sdc_vg_rv20_validation(
        first_design.test_contracts,
        first_standard,
        RV20ClockWindow.from_frame(first_design.calibration_sample),
        oracle_config=ORACLE_CONFIG,
    )
    if not validation.summary["overall_validation_pass"]:
        raise SDCVGRV20Error("SDC numerical validation failed")
    if validation.selected_config != STATE_INCREMENT_CONFIG:
        raise SDCVGRV20Error("unexpected SDC increment COS configuration")

    calibration_config = SDCCalibrationConfig(
        cos_config=validation.selected_config,
        standard_anchor_cos_config=STANDARD_ANCHOR_CONFIG,
        parameter_bounds=SDCParameterBounds(
            vg=ParameterBounds(),
            beta=DEFAULT_BETA_BOUNDS,
        ),
        beta_starts=DEFAULT_BETA_STARTS,
        pricing_configuration_validated=True,
    )
    parameter_records: list[dict[str, Any]] = []
    daily_records: list[dict[str, Any]] = []
    nesting_records: list[dict[str, Any]] = []
    training_records: list[dict[str, Any]] = []
    pricing_frames: list[pd.DataFrame] = []
    comparison_frames: list[pd.DataFrame] = []
    calibration_frames: list[pd.DataFrame] = []
    multistart_frames: list[pd.DataFrame] = []
    clock_frames: list[pd.DataFrame] = []
    fitted_oracle_frames: list[pd.DataFrame] = []
    exact_windows: dict[str, list[str]] = {}
    previous: SDCVGParameters | None = None

    for test_order, test_date in enumerate(EXPECTED_TEST_DATES, start=1):
        design = build_rolling_design(panel, test_date)
        standard_parameter_row = _date_slice(
            standard["parameters"], test_date
        ).iloc[0]
        standard_parameters = VGParameters(
            float(standard_parameter_row["sigma"]),
            float(standard_parameter_row["theta"]),
            float(standard_parameter_row["nu"]),
        )
        clock_window = RV20ClockWindow.from_frame(
            design.calibration_sample
        )
        nesting_summary, nested_details = (
            _verify_saved_identity_and_nesting(
                test_date=test_date,
                design=design,
                standard=standard,
                parameters=standard_parameters,
                clock_window=clock_window,
                cos_config=validation.selected_config,
            )
        )
        nesting_summary["test_date_order"] = test_order
        nesting_records.append(nesting_summary)
        result = calibrate_sdc_vg_rv20(
            design.calibration_sample,
            saved_standard=standard_parameters,
            config=calibration_config,
            previous=previous,
        )
        previous = result.parameters
        test_clock = result.clock_window.diagnostics(
            design.test_contracts,
            result.parameters.beta,
            state_role="test",
        )
        training_clock = result.clock_window.diagnostics(
            design.calibration_sample,
            result.parameters.beta,
            state_role="training",
        )
        for clock_frame in (training_clock, test_clock):
            clock_frame.insert(0, "test_date", test_date)
            clock_frame.insert(1, "test_date_order", test_order)
            clock_frames.append(clock_frame)

        priced = price_sdc_vg_rv20(
            design.test_contracts,
            result.parameters,
            result.clock_window,
            cos_config=validation.selected_config,
            standard_anchor_cos_config=STANDARD_ANCHOR_CONFIG,
        )
        priced = add_sdc_price_identity_checks(
            priced,
            result.parameters,
            result.clock_window,
            cos_config=validation.selected_config,
            standard_anchor_cos_config=STANDARD_ANCHOR_CONFIG,
        )
        fitted_oracle = validate_fitted_clock_oracle(
            design.test_contracts,
            result.parameters,
            result.clock_window,
            cos_config=validation.selected_config,
            oracle_config=ORACLE_CONFIG,
        )
        fitted_oracle.insert(0, "test_date", test_date)
        fitted_oracle.insert(1, "test_date_order", test_order)
        fitted_oracle_frames.append(fitted_oracle)
        priced.insert(0, "test_date", test_date)
        priced.insert(1, "test_date_order", test_order)
        metrics = calculate_error_metrics_v3(priced)
        saved_standard_test = nested_details["saved_test"]
        comparison = _comparison_frame(priced, saved_standard_test)
        comparison.insert(0, "test_date", test_date)
        comparison.insert(1, "test_date_order", test_order)
        comparison_frames.append(comparison)
        pricing_frames.append(priced)

        fitted = result.fitted_sample.copy()
        fitted.insert(0, "test_date", test_date)
        fitted.insert(1, "test_date_order", test_order)
        calibration_frames.append(fitted)
        diagnostics = result.multistart_diagnostics.copy()
        diagnostics.insert(0, "test_date", test_date)
        diagnostics.insert(1, "test_date_order", test_order)
        multistart_frames.append(diagnostics)
        parameter_records.append(
            _parameter_record(
                test_date, design, result, test_clock
            )
        )
        daily_records.append(
            _daily_record(
                test_date,
                metrics,
                _date_slice(standard["daily"], test_date).iloc[0],
                priced,
                fitted_oracle,
            )
        )
        exact_windows[_iso_date(test_date)] = [
            _iso_date(value) for value in design.training_dates
        ]
        for position, training_date in enumerate(
            design.training_dates, start=1
        ):
            training_records.append(
                {
                    "test_date": test_date,
                    "test_date_order": test_order,
                    "training_date": training_date,
                    "training_date_position": position,
                    "calendar_days_before_test": (
                        test_date - training_date
                    ).days,
                }
            )
        print(
            f"Calibrated {_iso_date(test_date)}: "
            f"sigma={result.parameters.sigma:.10g}, "
            f"theta={result.parameters.theta:.10g}, "
            f"nu={result.parameters.nu:.10g}, "
            f"beta={result.parameters.beta:.10g}, "
            f"objective={result.metrics.date_balanced_lwrmse:.10g}, "
            f"runtime={result.runtime_seconds:.3f}s",
            flush=True,
        )

    parameters = pd.DataFrame.from_records(parameter_records)
    daily = pd.DataFrame.from_records(daily_records)
    nesting = pd.DataFrame.from_records(nesting_records)
    training = pd.DataFrame.from_records(training_records)
    pricing = pd.concat(pricing_frames, ignore_index=True)
    comparison = pd.concat(comparison_frames, ignore_index=True)
    calibration = pd.concat(calibration_frames, ignore_index=True)
    multistart = pd.concat(multistart_frames, ignore_index=True)
    clock = pd.concat(clock_frames, ignore_index=True)
    fitted_oracle = pd.concat(fitted_oracle_frames, ignore_index=True)

    if len(pricing) != EXPECTED_TEST_CONTRACTS:
        raise SDCVGRV20Error(
            f"expected 167 test contracts, observed {len(pricing)}"
        )
    if (
        calibration.groupby("test_date").size().ne(
            EXPECTED_TRAINING_ROWS_PER_DATE
        ).any()
        or training.groupby("test_date").size().ne(
            EXPECTED_TRAINING_DATES_PER_DATE
        ).any()
    ):
        raise SDCVGRV20Error("pilot calibration sample/window count failed")
    if parameters[list(PARAMETER_BOUNDARY_COLUMNS)].any(axis=None):
        raise SDCVGRV20Error("a chosen SDC parameter hit a boundary")
    if nesting["nested_check_pass"].ne(True).any():
        raise SDCVGRV20Error("a nested-model check failed")
    if multistart.groupby("test_date")["chosen"].sum().ne(1).any():
        raise SDCVGRV20Error("a date lacks exactly one chosen candidate")
    chosen = multistart.loc[multistart["chosen"].astype(bool)]
    if not chosen["accepted"].astype(bool).all():
        raise SDCVGRV20Error("a chosen candidate was not accepted")
    if not np.allclose(
        pricing["pricing_error"],
        pricing["model_price"] - pricing["market_price"],
        rtol=0.0,
        atol=0.0,
    ):
        raise SDCVGRV20Error("signed SDC error convention is inconsistent")

    sdc_aggregate_frame = add_objective_weights(pricing)
    sdc_aggregate = calculate_error_metrics_v3(sdc_aggregate_frame)
    standard_aggregate_frame = comparison.copy()
    standard_aggregate_frame["model_price"] = standard_aggregate_frame[
        "standard_model_price"
    ]
    standard_aggregate_frame = add_objective_weights(
        standard_aggregate_frame
    )
    standard_aggregate = calculate_error_metrics_v3(
        standard_aggregate_frame
    )
    aggregate = {
        "sdc": sdc_aggregate.to_dict(),
        "standard": standard_aggregate.to_dict(),
        "sdc_minus_standard": {
            name: float(getattr(sdc_aggregate, name))
            - float(getattr(standard_aggregate, name))
            for name in (
                "date_balanced_lwrmse",
                "pooled_lwrmse",
                "rmse",
                "mae",
                "mean_signed_error",
            )
        },
    }

    frames = {
        "parameters": parameters,
        "pricing": pricing,
        "daily_metrics": daily,
        "standard_comparison": comparison,
        "training_dates": training,
        "calibration_sample": calibration,
        "multistart_diagnostics": multistart,
        "rv20_clock_diagnostics": clock,
        "nested_model_checks": nesting,
        "fitted_clock_oracle": fitted_oracle,
        "numerical_validation_grid": validation.validation_grid,
        "numerical_convergence": validation.convergence,
        "numerical_configurations": validation.configuration_summary,
    }
    _assert_frames(frames)
    protected_after = verify_protected_trees()
    if protected_after != protected_before:
        raise SDCVGRV20Error("protected paths changed during SDC pilot")

    runtime_seconds = time.perf_counter() - wall_start
    report = _technical_report(
        validation=validation,
        parameters=parameters,
        daily=daily,
        aggregate=aggregate,
        runtime_seconds=runtime_seconds,
    )
    professor_brief = _professor_brief(daily, parameters, aggregate)
    figure = _figure_bytes(daily, clock)
    output_names = {
        "parameters": "sdc_vg_rv20_pilot_parameters.csv",
        "pricing": "sdc_vg_rv20_pilot_pricing.csv",
        "daily_metrics": "sdc_vg_rv20_pilot_daily_metrics.csv",
        "standard_comparison": (
            "sdc_vg_rv20_pilot_standard_comparison.csv"
        ),
        "training_dates": "sdc_vg_rv20_pilot_training_dates.csv",
        "calibration_sample": (
            "sdc_vg_rv20_pilot_calibration_sample.csv"
        ),
        "multistart_diagnostics": (
            "sdc_vg_rv20_pilot_multistart_diagnostics.csv"
        ),
        "rv20_clock_diagnostics": (
            "sdc_vg_rv20_pilot_rv20_clock_diagnostics.csv"
        ),
        "nested_model_checks": (
            "sdc_vg_rv20_pilot_nested_model_checks.csv"
        ),
        "fitted_clock_oracle": (
            "sdc_vg_rv20_pilot_fitted_clock_oracle.csv"
        ),
        "numerical_validation_grid": (
            "sdc_vg_rv20_numerical_validation_grid.csv"
        ),
        "numerical_convergence": (
            "sdc_vg_rv20_numerical_convergence.csv"
        ),
        "numerical_configurations": (
            "sdc_vg_rv20_numerical_configurations.csv"
        ),
    }
    payloads = {
        output_names[name]: _csv_bytes(frame)
        for name, frame in frames.items()
    }
    payloads["sdc_vg_rv20_pilot_report.md"] = report.encode("utf-8")
    payloads["professor_brief.md"] = professor_brief.encode("utf-8")
    payloads["sdc_vg_rv20_pilot_comparison.png"] = figure
    output_hashes = {
        name: _sha256_bytes(payload)
        for name, payload in sorted(payloads.items())
    }
    config = {
        "schema_version": "normalised-sdc-vg-rv20-pilot-1",
        "build_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "branch": branch,
        "git_revision": revision,
        "baseline_worktree_was_clean_before_implementation": True,
        "review_worktree_paths": sorted(NEW_REVIEW_PATHS),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "dependency_versions": _installed_versions(),
        "input_files": {
            _relative(path): {
                "sha256": sha256_file(path),
                "bytes": path.stat().st_size,
            }
            for path in (
                PANEL_PATH,
                DAILY_STATE_PATH,
                DATA_DICTIONARY_PATH,
                VALIDATED_V3_MANIFEST_PATH,
                STANDARD_PARAMETERS_PATH,
                STANDARD_PRICING_PATH,
                STANDARD_DAILY_PATH,
                STANDARD_TRAINING_PATH,
                STANDARD_CALIBRATION_PATH,
                STANDARD_CONFIG_PATH,
            )
        },
        "implementation_files": {
            _relative(path): sha256_file(path)
            for path in (
                *REUSED_IMPLEMENTATION_PATHS,
                *NEW_IMPLEMENTATION_PATHS,
            )
        },
        "protected_tree_hashes_before": protected_before,
        "protected_tree_hashes_after": protected_after,
        "protected_trees_unchanged": protected_before == protected_after,
        "standard_pilot_manifest_verification": (
            standard_manifest_verification
        ),
        "state": {
            "field": "lag1_realised_volatility_20d",
            "source": "frozen validated-v3 daily state copied from v2",
            "formula": (
                "sqrt(252)*sample_std(last 20 exact contiguous FBIL log "
                "returns, ddof=1), then shifted one date"
            ),
            "strictly_lagged": True,
            "recalculated_for_sdc": False,
            "training_transform": (
                "x=log(RV20); mu=unweighted 60-date mean; "
                "s=population 60-date std; z=(x-mu)/s"
            ),
        },
        "model": {
            "name": "Normalised SDC-VG-RV20",
            "clock_normaliser": (
                "log A_W(beta)=log((1/60)*sum(exp(beta*z_j)))"
            ),
            "clock_speed": "a_d=exp(beta*z_d-log A_W(beta))",
            "effective_vg_time": "tau_d=a_d*T_d",
            "calendar_discount": "exp(-r_india,d*T_d)",
            "pricing_forward": (
                "exact same-date/same-expiry NSE futures close"
            ),
            "put_call_parity": "C-P=exp(-r_india*T)*(F-K)",
            "admissibility": "1-theta*nu-0.5*sigma^2*nu>0",
            "martingale_correction": (
                "log(1-theta*nu-0.5*sigma^2*nu)/nu"
            ),
            "beta_interpretation": (
                "one-SD higher log RV20 multiplies relative clock by exp(beta)"
            ),
            "nested_at_beta_zero": True,
        },
        "numerics": {
            "method": validation.summary["numerical_method"],
            "standard_anchor_cos": asdict(STANDARD_ANCHOR_CONFIG),
            "state_increment_cos": asdict(validation.selected_config),
            "oracle": asdict(ORACLE_CONFIG),
            "validation_summary": validation.summary,
            "price_clipping": "never",
            "integration_warnings": "hard failure",
        },
        "experiment_design": {
            "description": "rolling out-of-sample conditional pricing",
            "test_dates": [_iso_date(value) for value in EXPECTED_TEST_DATES],
            "training_dates": exact_windows,
            "training_dates_per_window": 60,
            "contracts_per_training_date": 10,
            "calls_per_training_date": 5,
            "puts_per_training_date": 5,
            "test_date_excluded": True,
            "future_dates_excluded": True,
            "market_price": "close_price",
            "signed_error": SIGNED_ERROR_CONVENTION,
            "randomness_used": False,
            "random_seed": None,
        },
        "calibration": {
            "parameters": ["sigma", "theta", "nu", "beta"],
            "vg_bounds": asdict(ParameterBounds()),
            "beta_bounds": list(DEFAULT_BETA_BOUNDS),
            "beta_bound_selected_before_pilot_improvement": True,
            "beta_starts": list(DEFAULT_BETA_STARTS),
            "neutral_vg_start": [0.05, 0.0, 0.05, 0.0],
            "previous_date_warm_start": True,
            "mandatory_saved_standard_beta_zero_candidate": True,
            "optimizer": calibration_config.optimizer_method,
            "maximum_iterations": calibration_config.maximum_iterations,
            "function_tolerance": calibration_config.function_tolerance,
            "primary_objective": (
                "date-balanced liquidity-weighted RMSE"
            ),
        },
        "pilot": {
            "training_observations_total": len(calibration),
            "test_observations_total": len(pricing),
            "runtime_seconds": runtime_seconds,
            "calibration_runtime_seconds": float(
                parameters["runtime_seconds"].sum()
            ),
            "aggregate_metrics": aggregate,
            "full_experiment_was_run": False,
        },
        "output_hashes_sha256": output_hashes,
        "manifest_self_hash_note": (
            "the config cannot recursively contain its own SHA-256"
        ),
    }
    config_payload = _canonical_json_bytes(config)
    _write_output_atomic(payloads, config_payload)
    for name, expected in output_hashes.items():
        if sha256_file(OUTPUT_DIRECTORY / name) != expected:
            raise SDCVGRV20Error(
                f"written output hash mismatch: {name}"
            )
    if verify_protected_trees() != protected_before:
        raise SDCVGRV20Error("protected path changed during output write")
    print(
        f"Wrote immutable SDC pilot to {_relative(OUTPUT_DIRECTORY)} "
        f"in {runtime_seconds:.3f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
