#!/usr/bin/env python3
"""Run the three-date Standard VG v3 pilot.

The script has no full-run option. It prices from the same-date,
same-expiry NSE futures close and the India discount rate, refuses to
overwrite an existing output directory, validates the forward pricer before
calibration, and checks the protected paths before and after the run.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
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

from options_study.models.experiment_design_v3 import (  # noqa: E402
    SIGNED_ERROR_CONVENTION,
    build_rolling_design,
    load_primary_v3_panel,
    pilot_test_dates,
)
from options_study.models.standard_vg_v3 import (  # noqa: E402
    CalibrationConfigV3,
    ParameterBounds,
    StandardVGV3Error,
    VGParameters,
    add_price_identity_checks,
    calculate_error_metrics_v3,
    calibrate_standard_vg_v3,
    deterministic_multistarts,
    price_standard_vg_v3,
)
from options_study.models.vg_forward_pricing import (  # noqa: E402
    OracleConfig,
    VGPricingError,
    carr_madan_forward_vg_price,
)
from options_study.models.vg_forward_validation import (  # noqa: E402
    COS_ORACLE_TOLERANCE,
    run_forward_vg_validation,
)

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
VALIDATED_V3_MANIFEST_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "validated_v3"
    / "build_manifest_v3.json"
)
OUTPUT_DIRECTORY = PROJECT_ROOT / "results" / "standard_vg_v3_pilot"
EXPECTED_BRANCH = "research/sdc-vg-v2"
EXPECTED_TEST_DATES = (
    pd.Timestamp("2024-01-01"),
    pd.Timestamp("2024-01-02"),
    pd.Timestamp("2024-01-03"),
)
EXPECTED_TEST_OBSERVATIONS = 167
ORACLE_CONTRACTS_PER_TEST_DATE = 3
WINDOW_SIZE = 60
TRAINING_OBSERVATIONS = 600
SIGNED_COS_ORACLE_CONVENTION = (
    "COS price - adaptive Carr-Madan price; positive means COS is higher"
)
PARAMETER_BOUNDARY_COLUMNS = tuple(
    f"{parameter}_at_{side}_bound"
    for parameter in ("sigma", "theta", "nu")
    for side in ("lower", "upper")
)

# Hashes of the protected paths, recorded before the pilot was implemented.
PROTECTED_TREE_HASHES = {
    "src/options_study/models/standard_vg.py": (
        "0bcc07fbb9fada68b4f398d0eae8fd3fb919f8d5b93833771cb3b65436a4bdb2"
    ),
    "src/options_study/models/vg_pricing.py": (
        "bbf6b590c53253ae6c00d46a088f003707468bdbe35d999f5762e6d4bbbf3ac0"
    ),
    "src/options_study/models/vg_validation.py": (
        "a65f63db5c80c2ccf5a43a2a7df63bbad75685e67d8d8df32e1b3240f9ee3b83"
    ),
    "src/options_study/models/standard_vg_v2.py": (
        "568f63956a74b2e8e80edd64c4c8588926079b113c6f2166803c04648e7182ce"
    ),
    "src/options_study/data/validated_panel_v3.py": (
        "da41ac76ec8fbfbce8c8c3dfb7f3ef64364d8235645dba5967e63d7a7be1d86c"
    ),
    "scripts/build_validated_panel_v3.py": (
        "c8307c365de0f8027f6c32acb1b15ebe1c460bb3769667c8b0c10c246a50de06"
    ),
    "tests/test_validated_panel_v3.py": (
        "bcc97c59c6fc55c013310f827bb57c1f97e2af2cf19d8e45ff81d6b5f5137fb3"
    ),
    "scripts/run_standard_vg_v2.py": (
        "3557aab90cdd8045d317d9fd2889cb60b4261a8640aab98e7149b3ff5abb19b9"
    ),
    "tests/test_vg_pricing.py": (
        "1b269d8cb8aefdd95ded9bee63a15236b47c6819954b0befa56458172cdce782"
    ),
    "tests/test_standard_vg_v2.py": (
        "7b4f1bc668b19ca967808098a63fdf1c8d465dd02e672a964a5049f5762a1e6b"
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
    "data/processed/validated_v3": (
        "aa74dc6b016458e79b13d02ac5117e7368ea11515337978c8fa20555406ba618"
    ),
    "data/raw/independent_complete/nse_currency_bhavcopy": (
        "d223c107f92c7fc2f64ffe58a506ef59f5dc50216c40eec110a054b860bb44fe"
    ),
    "results/data_validation_v2": (
        "38403584a22ab47970df130432935d5702a461d1dc29066353305e144c6c5526"
    ),
    "results/data_validation_v3": (
        "ee784b742561ea591ab8ca91a76b55ad406453cdb99e12fa360b3a88f12df728"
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
    "results/state_variable_analysis": (
        "728afdfae6bc9e52f41eddbc53468f84cba33e94f52602b0728398d852703945"
    ),
}

IMPLEMENTATION_PATHS = (
    PROJECT_ROOT
    / "src"
    / "options_study"
    / "models"
    / "vg_forward_pricing.py",
    PROJECT_ROOT
    / "src"
    / "options_study"
    / "models"
    / "vg_forward_validation.py",
    PROJECT_ROOT
    / "src"
    / "options_study"
    / "models"
    / "experiment_design_v3.py",
    PROJECT_ROOT
    / "src"
    / "options_study"
    / "models"
    / "standard_vg_v3.py",
    Path(__file__).resolve(),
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


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _tree_hash(path: Path) -> str:
    """Return the path-sensitive hash of a file or directory."""

    files = [path] if path.is_file() else sorted(
        item for item in path.rglob("*") if item.is_file()
    )
    if not files:
        raise StandardVGV3Error(f"protected path has no files: {path}")
    digest = hashlib.sha256()
    for file_path in files:
        relative = file_path.relative_to(PROJECT_ROOT).as_posix().encode()
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        digest.update(bytes.fromhex(_sha256_file(file_path)))
    return digest.hexdigest()


def verify_protected_trees() -> dict[str, str]:
    """Raise if any protected input, code or result path has changed."""

    observed: dict[str, str] = {}
    for relative, expected in PROTECTED_TREE_HASHES.items():
        path = PROJECT_ROOT / relative
        if not path.exists():
            raise StandardVGV3Error(f"protected path is absent: {relative}")
        observed[relative] = _tree_hash(path)
        if observed[relative] != expected:
            raise StandardVGV3Error(
                f"protected path changed: {relative}; "
                f"expected {expected}, observed {observed[relative]}"
            )
    return observed


def ensure_new_output_directory(path: Path) -> None:
    """Create the output directory, raising if it already exists."""

    if path.exists():
        raise StandardVGV3Error(
            f"refusing to overwrite existing output directory: {path}"
        )
    path.mkdir(parents=False, exist_ok=False)


def _relative(path: Path) -> str:
    return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()


def _installed_versions() -> dict[str, str]:
    names = ("numpy", "pandas", "scipy", "pytest", "ruff", "options-study")
    versions: dict[str, str] = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "not-installed"
    return versions


def _iso_date(value: Any) -> str:
    return pd.Timestamp(value).date().isoformat()


def _format_frame_for_csv(frame: pd.DataFrame) -> pd.DataFrame:
    output = frame.copy()
    date_columns = {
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
    ).encode()


def _oracle_subset_indices(frame: pd.DataFrame) -> list[Any]:
    ranked = frame.sort_values(
        [
            "log_forward_moneyness_futures_close",
            "normalised_option_type",
            "expiry_date",
            "strike",
            "source_contract_id",
        ],
        kind="stable",
    )
    number = min(ORACLE_CONTRACTS_PER_TEST_DATE, len(ranked))
    positions = np.linspace(0, len(ranked) - 1, number, dtype=int)
    return list(ranked.iloc[np.unique(positions)].index)


def _add_oracle_checks(
    priced: pd.DataFrame,
    parameters: VGParameters,
    oracle_config: OracleConfig,
) -> pd.DataFrame:
    checked = priced.copy()
    checked["oracle_selected"] = False
    checked["oracle_selection_rank"] = pd.array(
        [pd.NA] * len(checked), dtype="Int64"
    )
    checked["oracle_price"] = np.nan
    checked["cos_oracle_signed_difference"] = np.nan
    checked["cos_oracle_absolute_difference"] = np.nan
    checked["oracle_success"] = pd.array(
        [pd.NA] * len(checked), dtype="boolean"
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
    for rank, index in enumerate(_oracle_subset_indices(checked), start=1):
        row = checked.loc[index]
        try:
            price, diagnostics = carr_madan_forward_vg_price(
                float(row["pricing_forward_futures_close"]),
                float(row["strike"]),
                float(row["years_to_expiry"]),
                float(row["india_rate_continuous"]),
                row["option_type"],
                parameters.sigma,
                parameters.theta,
                parameters.nu,
                config=oracle_config,
                return_diagnostics=True,
            )
        except (VGPricingError, ValueError) as exc:
            raise StandardVGV3Error(
                "adaptive forward oracle failed on selected contract "
                f"{row['source_contract_id']}: {exc}"
            ) from exc
        difference = float(row["model_price"]) - float(price)
        checked.at[index, "oracle_selected"] = True
        checked.at[index, "oracle_selection_rank"] = rank
        checked.at[index, "oracle_price"] = float(price)
        checked.at[index, "cos_oracle_signed_difference"] = difference
        checked.at[index, "cos_oracle_absolute_difference"] = abs(difference)
        checked.at[index, "oracle_success"] = True
        for name, value in diagnostics.to_dict().items():
            checked.at[index, f"oracle_{name}"] = value
    selected = checked.loc[checked["oracle_selected"]]
    if len(selected) != min(ORACLE_CONTRACTS_PER_TEST_DATE, len(checked)):
        raise StandardVGV3Error("oracle subset has the wrong size")
    if not selected["oracle_success"].astype(bool).all():
        raise StandardVGV3Error("oracle subset contains a failure")
    maximum = float(selected["cos_oracle_absolute_difference"].max())
    if not math.isfinite(maximum) or maximum > COS_ORACLE_TOLERANCE:
        raise StandardVGV3Error(
            f"pilot COS/oracle disagreement is {maximum:.16g}"
        )
    return checked


def _assert_finite_frames(frames: dict[str, pd.DataFrame]) -> None:
    for name, frame in frames.items():
        numeric = frame.select_dtypes(include=[np.number])
        if numeric.empty:
            continue
        values = numeric.to_numpy(dtype=float, na_value=np.nan)
        if np.isinf(values).any():
            raise StandardVGV3Error(f"{name} contains infinity")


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


def _daily_record(
    test_date: pd.Timestamp,
    metrics: Any,
    priced: pd.DataFrame,
) -> dict[str, Any]:
    oracle = priced.loc[priced["oracle_selected"]]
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
        "oracle_contracts": int(len(oracle)),
        "maximum_cos_oracle_absolute_error": float(
            oracle["cos_oracle_absolute_difference"].max()
        ),
    }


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


def _report(
    validation_summary: dict[str, Any],
    parameters: pd.DataFrame,
    daily: pd.DataFrame,
    pilot_runtime: float,
    estimates: dict[str, float],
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
        daily[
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
    return (
        "# Standard VG v3 three-date pilot\n\n"
        "Verdict: the explicit futures-forward Standard VG v3 numerical "
        "implementation and requested pilot passed all configured gates.\n\n"
        "## Convention and information set\n\n"
        "The observed pricing input is the exact same-date/same-expiry NSE "
        "USD/INR futures close `F`. The domestic discount is "
        "`D=exp(-r_india*T)`, terminal value is "
        "`S_T=F*exp(omega*T+X_T)`, and parity is `C-P=D*(F-K)`. FBIL spot, "
        "the US rate and the rate-implied forward are diagnostics/state "
        "provenance only; they are not pricing inputs. The target remains "
        "`market_price=close_price`.\n\n"
        "This is rolling out-of-sample conditional pricing: model parameters "
        "use exactly 600 contracts from the 60 preceding eligible dates, "
        "while test-date futures forwards and India discount factors are "
        "contemporaneous valuation inputs.\n\n"
        "## Numerical validation\n\n"
        "- Candidate grid: N in {1024, 2048, 4096, 8192}; "
        "L in {8, 10, 12}.\n"
        f"- Oracle and convergence tolerance: {COS_ORACLE_TOLERANCE:.12g} "
        "INR (materially below the INR 0.0025 tick).\n"
        "- Selection rule: smallest N, then smallest L, passing the adaptive "
        "oracle, N=16384, next-wider-L, parity and bounds gates.\n"
        f"- Passing candidates: "
        f"{validation_summary['candidate_configurations_passing_all_gates']}/"
        f"{validation_summary['candidate_configurations_evaluated']}.\n"
        f"- Selected configuration: N={validation_summary['selected_terms']}, "
        f"L={validation_summary['selected_truncation_l']:g}.\n"
        "- Maximum COS/oracle absolute error: "
        f"{validation_summary['maximum_cos_oracle_absolute_error']:.12g}.\n"
        "- Maximum change versus N=16384 at selected L: "
        f"{validation_summary['maximum_difference_vs_n16384_same_l']:.12g}.\n"
        "- Maximum change versus selected N at the next wider L: "
        f"{validation_summary['maximum_difference_vs_same_n_wider_l']:.12g}.\n"
        "- Maximum parity residual: "
        f"{validation_summary['maximum_parity_residual']:.12g}.\n"
        "- Maximum bound violation: "
        f"{validation_summary['maximum_bound_violation']:.12g}.\n"
        "- Brownian errors decreased at every tested nu; smallest-nu error: "
        f"{validation_summary['brownian_smallest_nu_maximum_absolute_error']:.12g}.\n"
        "- Previously discovered near-zero phase maximum error: "
        f"{validation_summary['near_zero_phase_maximum_absolute_error']:.12g}.\n\n"
        "## Pilot results\n\n"
        f"{_markdown_table(display)}\n\n"
        f"Signed-error convention: `{SIGNED_ERROR_CONVENTION}`.\n\n"
        "Every date used the same deterministic coverage selection and equal "
        "total date weight. Liquidity affected only tie-breaking after "
        "maturity/moneyness coverage and the documented within-date weights. "
        "All primary test contracts were priced.\n\n"
        "## Diagnostics and scope\n\n"
        "No calibration failed, no accepted parameter was inadmissible, no "
        "chosen endpoint hit a configured parameter boundary, and no model "
        "price was silently clipped. The adaptive oracle was applied to three "
        "deterministic fitted test contracts per date.\n\n"
        "No material identification instability was found on these three "
        "pilot dates. This conclusion does not generalise to the 59-date or "
        "243-date histories, neither of which was run.\n\n"
        f"Pilot wall-clock runtime: {pilot_runtime:.3f} seconds. Linear "
        f"calibration-only estimates are {estimates['59_dates_seconds']:.1f} "
        f"seconds for 59 dates and {estimates['243_dates_seconds']:.1f} "
        "seconds for 243 dates; these are planning estimates, not completed "
        "experiments.\n"
    )


def main() -> None:
    """Validate inputs, calibrate the three pilot dates, and write outputs."""

    wall_start = time.perf_counter()
    branch = _git_output("branch", "--show-current")
    revision = _git_output("rev-parse", "HEAD")
    if branch != EXPECTED_BRANCH:
        raise StandardVGV3Error(
            f"expected branch {EXPECTED_BRANCH}, observed {branch}"
        )
    if OUTPUT_DIRECTORY.exists():
        raise StandardVGV3Error(
            f"refusing to overwrite {OUTPUT_DIRECTORY}"
        )
    protected_before = verify_protected_trees()
    panel = load_primary_v3_panel(PANEL_PATH, DAILY_STATE_PATH)
    test_dates = pilot_test_dates(panel)
    if test_dates != EXPECTED_TEST_DATES:
        raise StandardVGV3Error(
            f"unexpected pilot dates: {tuple(map(_iso_date, test_dates))}"
        )
    validation = run_forward_vg_validation(panel)
    if not validation.summary["overall_validation_pass"]:
        raise StandardVGV3Error("forward pricer numerical gate failed")
    bounds = ParameterBounds()
    starts = deterministic_multistarts()
    calibration_config = CalibrationConfigV3(
        cos_config=validation.selected_config,
        parameter_bounds=bounds,
        multistarts=starts,
        pricing_configuration_validated=True,
    )
    oracle_config = OracleConfig()
    parameter_records: list[dict[str, Any]] = []
    daily_records: list[dict[str, Any]] = []
    training_records: list[dict[str, Any]] = []
    pricing_frames: list[pd.DataFrame] = []
    calibration_frames: list[pd.DataFrame] = []
    multistart_frames: list[pd.DataFrame] = []
    exact_windows: dict[str, list[str]] = {}
    previous: VGParameters | None = None

    for test_order, test_date in enumerate(test_dates, start=1):
        design = build_rolling_design(panel, test_date)
        exact_windows[_iso_date(test_date)] = [
            _iso_date(date) for date in design.training_dates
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
        result = calibrate_standard_vg_v3(
            design.calibration_sample,
            config=calibration_config,
            previous=previous,
        )
        previous = result.parameters
        print(
            f"Calibrated {_iso_date(test_date)}: "
            f"sigma={result.parameters.sigma:.12g}, "
            f"theta={result.parameters.theta:.12g}, "
            f"nu={result.parameters.nu:.12g}, "
            f"objective={result.metrics.date_balanced_lwrmse:.12g}, "
            f"runtime={result.runtime_seconds:.3f}s",
            flush=True,
        )

        date_positions = {
            date: position
            for position, date in enumerate(design.training_dates, start=1)
        }
        fitted = result.fitted_sample.copy()
        fitted.insert(0, "test_date", test_date)
        fitted.insert(1, "test_date_order", test_order)
        fitted["training_date_position"] = fitted["trade_date"].map(
            date_positions
        )
        if fitted["training_date_position"].isna().any():
            raise StandardVGV3Error("fitted row has no training position")
        calibration_frames.append(fitted)

        diagnostics = result.multistart_diagnostics.copy()
        diagnostics.insert(0, "test_date", test_date)
        diagnostics.insert(1, "test_date_order", test_order)
        multistart_frames.append(diagnostics)

        priced = price_standard_vg_v3(
            design.test_contracts,
            result.parameters,
            cos_config=validation.selected_config,
        )
        priced = add_price_identity_checks(
            priced,
            result.parameters,
            cos_config=validation.selected_config,
        )
        priced = _add_oracle_checks(priced, result.parameters, oracle_config)
        priced.insert(0, "test_date", test_date)
        priced.insert(1, "test_date_order", test_order)
        if set(
            priced["validated_v3_panel_row_number"]
        ).intersection(fitted["validated_v3_panel_row_number"]):
            raise StandardVGV3Error("test row entered calibration")
        pricing_frames.append(priced)
        metrics = calculate_error_metrics_v3(priced)
        parameter_records.append(
            _parameter_record(
                test_date,
                design.training_dates,
                len(priced),
                result,
            )
        )
        daily_records.append(_daily_record(test_date, metrics, priced))

    parameters = pd.DataFrame.from_records(parameter_records)
    daily = pd.DataFrame.from_records(daily_records)
    training = pd.DataFrame.from_records(training_records)
    pricing = pd.concat(pricing_frames, ignore_index=True)
    calibration = pd.concat(calibration_frames, ignore_index=True)
    multistart = pd.concat(multistart_frames, ignore_index=True)
    if len(pricing) != EXPECTED_TEST_OBSERVATIONS:
        raise StandardVGV3Error(
            f"expected 167 test rows, observed {len(pricing)}"
        )
    if (
        len(calibration)
        != len(test_dates) * TRAINING_OBSERVATIONS
        or calibration.groupby("test_date").size().ne(600).any()
    ):
        raise StandardVGV3Error("saved calibration samples are not 600 rows")
    if training.groupby("test_date").size().ne(WINDOW_SIZE).any():
        raise StandardVGV3Error("saved rolling windows are not 60 dates")
    if (training["training_date"] >= training["test_date"]).any():
        raise StandardVGV3Error("saved window contains test/future date")
    if not np.array_equal(
        pricing["market_price"].to_numpy(dtype=float),
        pricing["close_price"].to_numpy(dtype=float),
    ):
        raise StandardVGV3Error("pricing target is not exactly close_price")
    if not np.allclose(
        pricing["pricing_error"],
        pricing["model_price"] - pricing["market_price"],
        rtol=0.0,
        atol=0.0,
    ):
        raise StandardVGV3Error("signed pricing error is inconsistent")
    if parameters["convergence"].ne(True).any():
        raise StandardVGV3Error("a pilot calibration did not converge")
    if parameters["admissibility_margin"].le(
        bounds.admissibility_buffer
    ).any():
        raise StandardVGV3Error("accepted parameters are inadmissible")
    if parameters[list(PARAMETER_BOUNDARY_COLUMNS)].any(axis=None):
        raise StandardVGV3Error("chosen parameter hit a configured boundary")
    if multistart.groupby("test_date")["chosen"].sum().ne(1).any():
        raise StandardVGV3Error("a date lacks exactly one chosen start")
    if not multistart.loc[
        multistart["chosen"], "accepted"
    ].astype(bool).all():
        raise StandardVGV3Error("chosen multistart was not accepted")

    frames = {
        "parameters": parameters,
        "pricing": pricing,
        "daily_metrics": daily,
        "training_dates": training,
        "calibration_sample": calibration,
        "multistart_diagnostics": multistart,
        "validation_grid": validation.validation_grid,
        "convergence": validation.convergence,
        "candidate_configurations": validation.configuration_summary,
    }
    _assert_finite_frames(frames)
    protected_after = verify_protected_trees()
    if protected_after != protected_before:
        raise StandardVGV3Error("protected trees changed during pilot")

    pilot_runtime = time.perf_counter() - wall_start
    calibration_runtime = float(parameters["runtime_seconds"].sum())
    seconds_per_date = calibration_runtime / len(test_dates)
    runtime_estimates = {
        "basis": (
            "linear extrapolation of summed three-date calibration runtimes; "
            "excludes full-run validation, I/O and oracle overhead"
        ),
        "seconds_per_calibration_date": seconds_per_date,
        "59_dates_seconds": seconds_per_date * 59.0,
        "243_dates_seconds": seconds_per_date * 243.0,
    }
    report = _report(
        validation.summary,
        parameters,
        daily,
        pilot_runtime,
        runtime_estimates,
    )
    output_names = {
        "parameters": "standard_vg_v3_pilot_parameters.csv",
        "pricing": "standard_vg_v3_pilot_pricing.csv",
        "daily_metrics": "standard_vg_v3_pilot_daily_metrics.csv",
        "training_dates": "standard_vg_v3_pilot_training_dates.csv",
        "calibration_sample": (
            "standard_vg_v3_pilot_calibration_sample.csv"
        ),
        "multistart_diagnostics": (
            "standard_vg_v3_pilot_multistart_diagnostics.csv"
        ),
        "validation_grid": "vg_forward_pricer_validation_grid.csv",
        "convergence": "vg_forward_pricer_convergence.csv",
        "candidate_configurations": (
            "vg_forward_pricer_candidate_configurations.csv"
        ),
    }
    payloads = {
        output_names[name]: _csv_bytes(frame)
        for name, frame in frames.items()
    }
    report_name = "standard_vg_v3_pilot_report.md"
    payloads[report_name] = report.encode()
    output_hashes = {
        name: hashlib.sha256(payload).hexdigest()
        for name, payload in payloads.items()
    }
    config = {
        "schema_version": "standard-vg-v3-pilot-1",
        "build_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "branch": branch,
        "git_revision": revision,
        "pre_implementation_worktree_clean": True,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "dependency_versions": _installed_versions(),
        "input_files": {
            _relative(path): {
                "sha256": _sha256_file(path),
                "bytes": path.stat().st_size,
            }
            for path in (
                PANEL_PATH,
                DAILY_STATE_PATH,
                VALIDATED_V3_MANIFEST_PATH,
            )
        },
        "implementation_files": {
            _relative(path): _sha256_file(path)
            for path in IMPLEMENTATION_PATHS
        },
        "protected_tree_hashes_before": protected_before,
        "protected_tree_hashes_after": protected_after,
        "protected_trees_unchanged": protected_before == protected_after,
        "model_convention": {
            "terminal_exchange_rate": (
                "S_T = F * exp(omega*T + X_T)"
            ),
            "pricing_forward": (
                "exact same-date/same-expiry NSE USDINR futures close"
            ),
            "discount_factor": "exp(-india_rate_continuous*T)",
            "put_call_parity": "C - P = D_d * (F - K)",
            "non_pricing_diagnostics": [
                "state_spot_fbil",
                "us_rate_continuous",
                "diagnostic_forward_rate_implied",
            ],
            "market_price": "close_price",
        },
        "information_set": {
            "description": "rolling out-of-sample conditional pricing",
            "training_window": "exactly preceding 60 eligible unique dates",
            "test_date_excluded": True,
            "future_dates_excluded": True,
            "test_forward_and_discount": (
                "contemporaneous valuation inputs"
            ),
            "state_variables": "lagged before the test date",
        },
        "selection": {
            "contracts_per_training_date": 10,
            "training_observations_per_window": 600,
            "call_quota_per_date": 5,
            "put_quota_per_date": 5,
            "rule": (
                "sequential nearest unused contract to fixed 2D "
                "maturity/log-forward-moneyness percentile targets within "
                "option type; liquidity only breaks coverage-distance ties"
            ),
            "randomness": "none",
        },
        "objective": {
            "primary": "date-balanced liquidity-weighted RMSE",
            "within_date_raw_liquidity": (
                "log1p(volume) + log1p(open_interest)"
            ),
            "each_training_date_total_weight": 1.0 / 60.0,
            "signed_error": SIGNED_ERROR_CONVENTION,
        },
        "pricing": {
            "method": "forward-input VG COS",
            "cos": asdict(validation.selected_config),
            "candidate_terms": [1024, 2048, 4096, 8192],
            "candidate_truncation_l": [8.0, 10.0, 12.0],
            "oracle_method": "adaptive Carr-Madan damped Fourier integration",
            "oracle": asdict(oracle_config),
            "oracle_contracts_per_test_date": (
                ORACLE_CONTRACTS_PER_TEST_DATE
            ),
            "oracle_signed_difference": SIGNED_COS_ORACLE_CONVENTION,
            "validation_summary": validation.summary,
        },
        "calibration": {
            "parameters": ["sigma", "theta", "nu"],
            "bounds": asdict(bounds),
            "admissibility": (
                "1 - theta*nu - 0.5*sigma^2*nu > "
                f"{bounds.admissibility_buffer}"
            ),
            "optimizer": calibration_config.optimizer_method,
            "maximum_iterations": calibration_config.maximum_iterations,
            "function_tolerance": calibration_config.function_tolerance,
            "deterministic_multistarts": [
                start.to_dict() for start in starts
            ],
            "previous_date_warm_start": (
                "included only after a preceding successful pilot date"
            ),
            "random_seed": None,
            "randomness_used": False,
        },
        "pilot": {
            "test_dates": [_iso_date(date) for date in test_dates],
            "training_dates": exact_windows,
            "training_observations_total": int(len(calibration)),
            "test_observations_total": int(len(pricing)),
            "runtime_seconds": pilot_runtime,
            "calibration_runtime_seconds": calibration_runtime,
            "runtime_estimates": runtime_estimates,
            "full_experiment_was_run": False,
        },
        "output_hashes_sha256": output_hashes,
        "manifest_self_hash_note": (
            "the manifest cannot recursively include its own SHA-256; all "
            "other pilot artifacts are hashed above"
        ),
    }
    config_payload = json.dumps(
        config, indent=2, sort_keys=True, allow_nan=False
    ).encode() + b"\n"
    ensure_new_output_directory(OUTPUT_DIRECTORY)
    for name, payload in payloads.items():
        path = OUTPUT_DIRECTORY / name
        with path.open("xb") as handle:
            handle.write(payload)
    config_path = OUTPUT_DIRECTORY / "standard_vg_v3_pilot_config.json"
    with config_path.open("xb") as handle:
        handle.write(config_payload)
    for name, expected in output_hashes.items():
        observed = _sha256_file(OUTPUT_DIRECTORY / name)
        if observed != expected:
            raise StandardVGV3Error(
                f"written output hash mismatch for {name}"
            )
    if verify_protected_trees() != protected_before:
        raise StandardVGV3Error("protected tree changed during output write")
    print(
        f"Wrote immutable pilot to {_relative(OUTPUT_DIRECTORY)} "
        f"in {pilot_runtime:.3f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
