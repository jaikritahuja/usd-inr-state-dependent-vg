"""Calibration of Standard VG under the version-3 forward convention."""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from options_study.models.experiment_design_v3 import (
    SIGNED_ERROR_CONVENTION,
    ExperimentDesignV3Error,
    ValidatedV3Columns,
    add_objective_weights,
)
from options_study.models.standard_vg_v2 import (
    ParameterBounds,
    VGParameters,
    deterministic_multistarts,
)
from options_study.models.vg_forward_pricing import (
    COSConfig,
    COSPricingDiagnostics,
    VGPricingError,
    cos_forward_vg_prices,
    forward_option_bounds,
    validate_vg_parameters,
    vg_admissibility_margin,
)


class StandardVGV3Error(ValueError):
    """Raised when a Standard VG v3 check fails."""


class VGCalibrationV3Error(StandardVGV3Error):
    """Calibration failure with diagnostics from every start."""

    def __init__(self, message: str, diagnostics: pd.DataFrame) -> None:
        super().__init__(message)
        self.diagnostics = diagnostics.copy()


@dataclass(frozen=True)
class CalibrationConfigV3:
    """Numerical and validation settings for one rolling version-3 calibration."""

    cos_config: COSConfig = field(default_factory=COSConfig)
    parameter_bounds: ParameterBounds = field(default_factory=ParameterBounds)
    multistarts: tuple[VGParameters, ...] = field(
        default_factory=deterministic_multistarts
    )
    optimizer_method: str = "SLSQP"
    maximum_iterations: int = 250
    function_tolerance: float = 1.0e-10
    objective_failure_value: float = 1.0e12
    parity_tolerance: float = 1.0e-9
    pricing_configuration_validated: bool = False

    def validate(self) -> None:
        self.cos_config.validate()
        self.parameter_bounds.validate()
        if self.optimizer_method != "SLSQP":
            raise ValueError("only deterministic SLSQP is supported")
        if self.maximum_iterations < 1:
            raise ValueError("maximum_iterations must be positive")
        for value, name in (
            (self.function_tolerance, "function_tolerance"),
            (self.objective_failure_value, "objective_failure_value"),
            (self.parity_tolerance, "parity_tolerance"),
        ):
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        if self.objective_failure_value <= 1.0:
            raise ValueError("objective failure value is implausibly small")
        if not self.multistarts:
            raise ValueError("at least one multistart is required")
        for start in self.multistarts:
            if not self.parameter_bounds.contains(start):
                raise ValueError(f"multistart is outside bounds: {start}")
            validate_vg_parameters(
                start.sigma,
                start.theta,
                start.nu,
                admissibility_buffer=(
                    self.parameter_bounds.admissibility_buffer
                ),
            )


@dataclass(frozen=True)
class ErrorMetricsV3:
    """Pricing error metrics."""

    date_balanced_lwrmse: float
    pooled_lwrmse: float
    rmse: float
    mae: float
    mean_signed_error: float
    observations: int
    unique_dates: int

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)


@dataclass(frozen=True)
class CalibrationResultV3:
    """Accepted parameter estimate with numerical diagnostics."""

    parameters: VGParameters
    metrics: ErrorMetricsV3
    fitted_sample: pd.DataFrame
    multistart_diagnostics: pd.DataFrame
    selected_start_index: int
    optimiser_message: str
    iterations: int
    function_evaluations: int
    runtime_seconds: float
    admissibility_margin: float
    parameter_boundary_flags: dict[str, bool]
    maximum_bound_violation: float
    maximum_parity_residual: float
    pricing_diagnostics: COSPricingDiagnostics


def calculate_error_metrics_v3(
    frame: pd.DataFrame,
    *,
    model_price_column: str = "model_price",
    columns: ValidatedV3Columns | None = None,
) -> ErrorMetricsV3:
    """Calculate equal-date, pooled and unweighted pricing errors.

    Error is ``model_price - market_price``. Positive values mean the model
    overprices; negative values mean it underprices.
    """

    columns = columns or ValidatedV3Columns()
    required = {
        columns.trade_date,
        columns.market_price,
        model_price_column,
        "date_balanced_weight",
        "pooled_liquidity_weight",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise StandardVGV3Error(f"metric frame lacks columns: {missing}")
    if frame.empty:
        raise StandardVGV3Error("cannot calculate empty metrics")
    market = pd.to_numeric(
        frame[columns.market_price], errors="coerce"
    ).to_numpy(dtype=float)
    model = pd.to_numeric(
        frame[model_price_column], errors="coerce"
    ).to_numpy(dtype=float)
    date_weights = pd.to_numeric(
        frame["date_balanced_weight"], errors="coerce"
    ).to_numpy(dtype=float)
    pooled_weights = pd.to_numeric(
        frame["pooled_liquidity_weight"], errors="coerce"
    ).to_numpy(dtype=float)
    if not np.isfinite(
        np.column_stack(
            (market, model, date_weights, pooled_weights)
        )
    ).all():
        raise StandardVGV3Error("metrics contain non-finite values")
    if np.any(date_weights <= 0.0) or np.any(pooled_weights <= 0.0):
        raise StandardVGV3Error("metrics contain nonpositive weights")
    if not math.isclose(
        float(date_weights.sum()), 1.0, rel_tol=0.0, abs_tol=1.0e-10
    ):
        raise StandardVGV3Error(
            "date-balanced metric weights do not sum to one"
        )
    if not math.isclose(
        float(pooled_weights.sum()), 1.0, rel_tol=0.0, abs_tol=1.0e-10
    ):
        raise StandardVGV3Error(
            "pooled metric weights do not sum to one"
        )
    errors = model - market
    return ErrorMetricsV3(
        date_balanced_lwrmse=float(
            np.sqrt(np.dot(date_weights, errors**2))
        ),
        pooled_lwrmse=float(
            np.sqrt(np.dot(pooled_weights, errors**2))
        ),
        rmse=float(np.sqrt(np.mean(errors**2))),
        mae=float(np.mean(np.abs(errors))),
        mean_signed_error=float(np.mean(errors)),
        observations=int(len(frame)),
        unique_dates=int(
            pd.to_datetime(frame[columns.trade_date]).dt.normalize().nunique()
        ),
    )


def _price_sample(
    sample: pd.DataFrame,
    parameters: VGParameters,
    config: CalibrationConfigV3,
    columns: ValidatedV3Columns,
    *,
    return_diagnostics: bool = False,
) -> Any:
    return cos_forward_vg_prices(
        sample[columns.forward].to_numpy(dtype=float),
        sample[columns.strike].to_numpy(dtype=float),
        sample[columns.maturity].to_numpy(dtype=float),
        sample[columns.domestic_rate].to_numpy(dtype=float),
        sample[columns.option_type].to_numpy(),
        parameters.sigma,
        parameters.theta,
        parameters.nu,
        config=config.cos_config,
        return_diagnostics=return_diagnostics,
    )


def _price_bounds(
    sample: pd.DataFrame,
    columns: ValidatedV3Columns,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lower, upper, parity = forward_option_bounds(
        sample[columns.forward].to_numpy(dtype=float),
        sample[columns.strike].to_numpy(dtype=float),
        sample[columns.maturity].to_numpy(dtype=float),
        sample[columns.domestic_rate].to_numpy(dtype=float),
        sample[columns.option_type].to_numpy(),
    )
    return (
        np.asarray(lower, dtype=float),
        np.asarray(upper, dtype=float),
        np.asarray(parity, dtype=float),
    )


def price_standard_vg_v3(
    frame: pd.DataFrame,
    parameters: VGParameters,
    *,
    cos_config: COSConfig,
    columns: ValidatedV3Columns | None = None,
) -> pd.DataFrame:
    """Price a version-3 frame from the futures forward and India discount rate."""

    columns = columns or ValidatedV3Columns()
    required = {
        columns.trade_date,
        columns.forward,
        columns.strike,
        columns.maturity,
        columns.domestic_rate,
        columns.option_type,
        columns.market_price,
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise StandardVGV3Error(f"pricing frame lacks columns: {missing}")
    priced = frame.copy()
    prices = np.asarray(
        cos_forward_vg_prices(
            priced[columns.forward].to_numpy(dtype=float),
            priced[columns.strike].to_numpy(dtype=float),
            priced[columns.maturity].to_numpy(dtype=float),
            priced[columns.domestic_rate].to_numpy(dtype=float),
            priced[columns.option_type].to_numpy(),
            parameters.sigma,
            parameters.theta,
            parameters.nu,
            config=cos_config,
        ),
        dtype=float,
    )
    market = priced[columns.market_price].to_numpy(dtype=float)
    if (
        prices.shape != (len(priced),)
        or not np.isfinite(prices).all()
        or not np.isfinite(market).all()
    ):
        raise StandardVGV3Error("forward pricing is non-finite")
    lower, upper, parity = _price_bounds(priced, columns)
    violations = np.maximum.reduce(
        [lower - prices, prices - upper, np.zeros(len(priced))]
    )
    if float(violations.max(initial=0.0)) > cos_config.bound_tolerance:
        raise StandardVGV3Error("forward model price violates a bound")
    priced["model_price"] = prices
    priced["pricing_error"] = prices - market
    priced["model_price_lower_bound"] = lower
    priced["model_price_upper_bound"] = upper
    priced["model_price_bound_violation"] = violations
    priced["forward_put_call_parity_value"] = parity
    return priced


def add_price_identity_checks(
    priced: pd.DataFrame,
    parameters: VGParameters,
    *,
    cos_config: COSConfig,
    parity_tolerance: float = 1.0e-9,
    columns: ValidatedV3Columns | None = None,
) -> pd.DataFrame:
    """Append forward-parity, side and bound checks."""

    columns = columns or ValidatedV3Columns()
    checked = priced.copy()
    arguments = (
        checked[columns.forward].to_numpy(dtype=float),
        checked[columns.strike].to_numpy(dtype=float),
        checked[columns.maturity].to_numpy(dtype=float),
        checked[columns.domestic_rate].to_numpy(dtype=float),
    )
    calls = np.asarray(
        cos_forward_vg_prices(
            *arguments,
            np.repeat("call", len(checked)),
            parameters.sigma,
            parameters.theta,
            parameters.nu,
            config=cos_config,
        ),
        dtype=float,
    )
    puts = np.asarray(
        cos_forward_vg_prices(
            *arguments,
            np.repeat("put", len(checked)),
            parameters.sigma,
            parameters.theta,
            parameters.nu,
            config=cos_config,
        ),
        dtype=float,
    )
    lower, upper, parity = _price_bounds(checked, columns)
    kinds = (
        checked[columns.option_type]
        .astype(str)
        .str.strip()
        .str.upper()
        .isin(("C", "CALL", "CE"))
        .to_numpy()
    )
    selected_side = np.where(kinds, calls, puts)
    model = checked["model_price"].to_numpy(dtype=float)
    residual = np.abs(calls - puts - parity)
    side_difference = np.abs(selected_side - model)
    bound_violation = np.maximum.reduce(
        [lower - model, model - upper, np.zeros(len(checked))]
    )
    numerical = np.column_stack(
        (
            calls,
            puts,
            lower,
            upper,
            parity,
            residual,
            side_difference,
            bound_violation,
        )
    )
    if not np.isfinite(numerical).all():
        raise StandardVGV3Error("forward identity checks are non-finite")
    if float(residual.max(initial=0.0)) > parity_tolerance:
        raise StandardVGV3Error("forward put-call parity check failed")
    if float(side_difference.max(initial=0.0)) > 1.0e-12:
        raise StandardVGV3Error("selected option side is not reproducible")
    if (
        float(bound_violation.max(initial=0.0))
        > cos_config.bound_tolerance
    ):
        raise StandardVGV3Error("forward option-bound check failed")
    checked["model_call_price_parity_check"] = calls
    checked["model_put_price_parity_check"] = puts
    checked["forward_put_call_parity_value"] = parity
    checked["put_call_parity_residual"] = residual
    checked["selected_side_repricing_difference"] = side_difference
    checked["model_price_bound_violation"] = bound_violation
    return checked


def _post_validate_candidate(
    sample: pd.DataFrame,
    parameters: VGParameters,
    config: CalibrationConfigV3,
    columns: ValidatedV3Columns,
) -> tuple[
    pd.DataFrame,
    ErrorMetricsV3,
    COSPricingDiagnostics,
    float,
    float,
]:
    bounds = config.parameter_bounds
    if not bounds.contains(parameters):
        raise StandardVGV3Error("candidate is outside parameter bounds")
    validate_vg_parameters(
        parameters.sigma,
        parameters.theta,
        parameters.nu,
        admissibility_buffer=bounds.admissibility_buffer,
    )
    output, diagnostics = _price_sample(
        sample,
        parameters,
        config,
        columns,
        return_diagnostics=True,
    )
    prices = np.asarray(output, dtype=float)
    if prices.shape != (len(sample),) or not np.isfinite(prices).all():
        raise StandardVGV3Error(
            "candidate produced invalid fitted prices"
        )
    fitted = sample.copy()
    fitted["model_price"] = prices
    fitted["pricing_error"] = (
        prices - fitted[columns.market_price].to_numpy(dtype=float)
    )
    metrics = calculate_error_metrics_v3(fitted, columns=columns)
    lower, upper, parity = _price_bounds(fitted, columns)
    bound_violation = float(
        max(
            np.max(lower - prices, initial=-np.inf),
            np.max(prices - upper, initial=-np.inf),
            0.0,
        )
    )
    if bound_violation > config.cos_config.bound_tolerance:
        raise StandardVGV3Error(
            f"candidate bound violation is {bound_violation:.16g}"
        )
    calls = np.asarray(
        cos_forward_vg_prices(
            fitted[columns.forward].to_numpy(dtype=float),
            fitted[columns.strike].to_numpy(dtype=float),
            fitted[columns.maturity].to_numpy(dtype=float),
            fitted[columns.domestic_rate].to_numpy(dtype=float),
            np.repeat("call", len(fitted)),
            parameters.sigma,
            parameters.theta,
            parameters.nu,
            config=config.cos_config,
        ),
        dtype=float,
    )
    puts = np.asarray(
        cos_forward_vg_prices(
            fitted[columns.forward].to_numpy(dtype=float),
            fitted[columns.strike].to_numpy(dtype=float),
            fitted[columns.maturity].to_numpy(dtype=float),
            fitted[columns.domestic_rate].to_numpy(dtype=float),
            np.repeat("put", len(fitted)),
            parameters.sigma,
            parameters.theta,
            parameters.nu,
            config=config.cos_config,
        ),
        dtype=float,
    )
    parity_residual = float(
        np.max(np.abs(calls - puts - parity), initial=0.0)
    )
    if parity_residual > config.parity_tolerance:
        raise StandardVGV3Error(
            f"candidate parity residual is {parity_residual:.16g}"
        )
    return (
        fitted,
        metrics,
        diagnostics,
        bound_violation,
        parity_residual,
    )


def calibrate_standard_vg_v3(
    sample: pd.DataFrame,
    *,
    config: CalibrationConfigV3,
    previous: VGParameters | None = None,
    columns: ValidatedV3Columns | None = None,
) -> CalibrationResultV3:
    """Calibrate by multistart optimisation in the forward convention."""

    columns = columns or ValidatedV3Columns()
    config.validate()
    if not config.pricing_configuration_validated:
        raise StandardVGV3Error(
            "forward COS configuration is not marked validated"
        )
    try:
        calibration_sample = add_objective_weights(
            sample,
            columns=columns,
        )
    except ExperimentDesignV3Error as exc:
        raise StandardVGV3Error(str(exc)) from exc
    if calibration_sample[columns.trade_date].nunique() != 60:
        raise StandardVGV3Error(
            "Standard VG v3 requires exactly 60 training dates"
        )
    if len(calibration_sample) != 600:
        raise StandardVGV3Error(
            "Standard VG v3 requires exactly 600 training rows"
        )
    bounds = config.parameter_bounds
    starts = list(config.multistarts)
    if previous is not None:
        if not bounds.contains(previous):
            raise StandardVGV3Error("warm start is outside bounds")
        validate_vg_parameters(
            previous.sigma,
            previous.theta,
            previous.nu,
            admissibility_buffer=bounds.admissibility_buffer,
        )
        if not any(
            np.array_equal(previous.as_array(), start.as_array())
            for start in starts
        ):
            starts.append(previous)
    weights = calibration_sample[
        "date_balanced_weight"
    ].to_numpy(dtype=float)
    market = calibration_sample[columns.market_price].to_numpy(dtype=float)
    diagnostics_rows: list[dict[str, Any]] = []
    accepted: list[dict[str, Any]] = []
    total_start = time.perf_counter()

    for start_index, start in enumerate(starts):
        evaluation_count = 0
        failed_evaluations = 0
        last_failure = ""

        def objective(values: np.ndarray) -> float:
            nonlocal evaluation_count, failed_evaluations, last_failure
            evaluation_count += 1
            try:
                parameters = VGParameters.from_array(values)
                if not bounds.contains(parameters):
                    raise VGPricingError("objective outside bounds")
                validate_vg_parameters(
                    parameters.sigma,
                    parameters.theta,
                    parameters.nu,
                    admissibility_buffer=bounds.admissibility_buffer,
                )
                prices = np.asarray(
                    _price_sample(
                        calibration_sample,
                        parameters,
                        config,
                        columns,
                    ),
                    dtype=float,
                )
                if (
                    prices.shape != market.shape
                    or not np.isfinite(prices).all()
                ):
                    raise VGPricingError(
                        "objective produced non-finite prices"
                    )
                value = float(
                    np.sqrt(np.dot(weights, (prices - market) ** 2))
                )
                if not math.isfinite(value):
                    raise VGPricingError("objective is non-finite")
                return value
            except (
                ExperimentDesignV3Error,
                StandardVGV3Error,
                VGPricingError,
                ValueError,
            ) as exc:
                failed_evaluations += 1
                last_failure = str(exc)
                margin = vg_admissibility_margin(*values)
                shortfall = (
                    bounds.admissibility_buffer - margin
                    if math.isfinite(margin)
                    else 1.0
                )
                return float(
                    config.objective_failure_value
                    + max(shortfall, 0.0) ** 2
                )

        def admissibility_constraint(values: np.ndarray) -> float:
            margin = vg_admissibility_margin(*values)
            if not math.isfinite(margin):
                return -1.0
            return float(margin - bounds.admissibility_buffer)

        start_time = time.perf_counter()
        optimizer_exception = ""
        try:
            result = minimize(
                objective,
                start.as_array(),
                method=config.optimizer_method,
                bounds=bounds.scipy_bounds(),
                constraints=(
                    {
                        "type": "ineq",
                        "fun": admissibility_constraint,
                    },
                ),
                options={
                    "maxiter": config.maximum_iterations,
                    "ftol": config.function_tolerance,
                    "disp": False,
                },
            )
            final = VGParameters.from_array(result.x)
            optimizer_success = bool(result.success)
            optimizer_message = str(result.message)
            reported_objective = float(result.fun)
            iterations = int(getattr(result, "nit", 0))
            evaluations = int(
                getattr(result, "nfev", evaluation_count)
            )
        except Exception as exc:
            optimizer_exception = f"{type(exc).__name__}: {exc}"
            final = start
            optimizer_success = False
            optimizer_message = optimizer_exception
            reported_objective = math.nan
            iterations = 0
            evaluations = evaluation_count
        runtime = time.perf_counter() - start_time
        accepted_candidate = False
        validation_failure = ""
        fitted: pd.DataFrame | None = None
        metrics: ErrorMetricsV3 | None = None
        pricing_diagnostics: COSPricingDiagnostics | None = None
        bound_violation = math.nan
        parity_residual = math.nan
        if optimizer_success and math.isfinite(reported_objective):
            try:
                (
                    fitted,
                    metrics,
                    pricing_diagnostics,
                    bound_violation,
                    parity_residual,
                ) = _post_validate_candidate(
                    calibration_sample,
                    final,
                    config,
                    columns,
                )
                if reported_objective >= config.objective_failure_value:
                    raise StandardVGV3Error(
                        "optimizer stopped at failure objective"
                    )
                objective_difference = abs(
                    reported_objective
                    - metrics.date_balanced_lwrmse
                )
                tolerance = max(
                    10.0 * config.function_tolerance,
                    1.0e-9
                    * max(1.0, metrics.date_balanced_lwrmse),
                )
                if objective_difference > tolerance:
                    raise StandardVGV3Error(
                        "reported and validated objectives differ by "
                        f"{objective_difference:.16g}"
                    )
                accepted_candidate = True
            except (
                ExperimentDesignV3Error,
                StandardVGV3Error,
                VGPricingError,
                ValueError,
            ) as exc:
                validation_failure = str(exc)
        else:
            validation_failure = (
                optimizer_exception
                or "optimizer did not report finite success"
            )
        boundary_flags = bounds.boundary_flags(final)
        diagnostics_rows.append(
            {
                "start_index": start_index,
                "start_sigma": start.sigma,
                "start_theta": start.theta,
                "start_nu": start.nu,
                "final_sigma": final.sigma,
                "final_theta": final.theta,
                "final_nu": final.nu,
                "reported_objective": reported_objective,
                "validated_objective": (
                    metrics.date_balanced_lwrmse
                    if metrics is not None
                    else np.nan
                ),
                "optimizer_success": optimizer_success,
                "accepted": accepted_candidate,
                "optimizer_message": optimizer_message,
                "iterations": iterations,
                "function_evaluations": evaluations,
                "objective_evaluations": evaluation_count,
                "failed_objective_evaluations": failed_evaluations,
                "last_objective_failure": last_failure,
                "validation_failure": validation_failure,
                "runtime_seconds": runtime,
                "admissibility_margin": vg_admissibility_margin(
                    *final.as_array()
                ),
                "maximum_bound_violation": bound_violation,
                "maximum_parity_residual": parity_residual,
                **boundary_flags,
            }
        )
        if accepted_candidate:
            accepted.append(
                {
                    "start_index": start_index,
                    "parameters": final,
                    "fitted": fitted,
                    "metrics": metrics,
                    "pricing_diagnostics": pricing_diagnostics,
                    "bound_violation": bound_violation,
                    "parity_residual": parity_residual,
                    "message": optimizer_message,
                    "iterations": iterations,
                    "evaluations": evaluations,
                }
            )
    diagnostics = pd.DataFrame.from_records(diagnostics_rows)
    if not accepted:
        raise VGCalibrationV3Error(
            "no v3 multistart candidate passed every criterion",
            diagnostics,
        )
    chosen = min(
        accepted,
        key=lambda item: (
            item["metrics"].date_balanced_lwrmse,
            item["start_index"],
        ),
    )
    diagnostics["chosen"] = diagnostics["start_index"].eq(
        chosen["start_index"]
    )
    parameters = chosen["parameters"]
    return CalibrationResultV3(
        parameters=parameters,
        metrics=chosen["metrics"],
        fitted_sample=chosen["fitted"],
        multistart_diagnostics=diagnostics,
        selected_start_index=int(chosen["start_index"]),
        optimiser_message=str(chosen["message"]),
        iterations=int(chosen["iterations"]),
        function_evaluations=int(chosen["evaluations"]),
        runtime_seconds=float(time.perf_counter() - total_start),
        admissibility_margin=vg_admissibility_margin(
            *parameters.as_array()
        ),
        parameter_boundary_flags=bounds.boundary_flags(parameters),
        maximum_bound_violation=float(chosen["bound_violation"]),
        maximum_parity_residual=float(chosen["parity_residual"]),
        pricing_diagnostics=chosen["pricing_diagnostics"],
    )


__all__ = [
    "CalibrationConfigV3",
    "CalibrationResultV3",
    "ErrorMetricsV3",
    "ParameterBounds",
    "SIGNED_ERROR_CONVENTION",
    "StandardVGV3Error",
    "VGCalibrationV3Error",
    "VGParameters",
    "add_price_identity_checks",
    "calculate_error_metrics_v3",
    "calibrate_standard_vg_v3",
    "deterministic_multistarts",
    "price_standard_vg_v3",
]
