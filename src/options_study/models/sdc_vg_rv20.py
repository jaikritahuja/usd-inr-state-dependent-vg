"""Normalised state-dependent-clock VG model driven by lagged RV20.

The model uses the version-3 forward convention and separates calendar
discounting from process time. For one rolling 60-date window,

``x_d = log(lag1_realised_volatility_20d)``,
``z_d = (x_d - mean_W(x)) / population_std_W(x)``, and
``a_d(beta) = exp(beta*z_d - log(mean_W(exp(beta*z))))``.

The VG process runs for ``tau_d = a_d*T_d`` while the India discount factor
remains ``exp(-r_d*T_d)``. At ``beta=0`` the clock speed is one and the model
reduces to Standard VG v3.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp

from options_study.models.experiment_design_v3 import (
    WINDOW_SIZE,
    ExperimentDesignV3Error,
    ValidatedV3Columns,
    add_objective_weights,
)
from options_study.models.standard_vg_v2 import (
    ParameterBounds,
    VGParameters,
)
from options_study.models.standard_vg_v3 import (
    ErrorMetricsV3,
    StandardVGV3Error,
    calculate_error_metrics_v3,
    price_standard_vg_v3,
)
from options_study.models.vg_forward_pricing import (
    COSConfig,
    COSPricingDiagnostics,
    OracleConfig,
    VGPricingError,
    black_forward_prices,
    carr_madan_forward_vg_price,
    cos_forward_vg_prices,
    forward_option_bounds,
    forward_vg_log_characteristic,
    validate_vg_parameters,
    vg_admissibility_margin,
)

DEFAULT_BETA_BOUNDS = (-2.0, 2.0)
DEFAULT_BETA_STARTS = (0.0, -0.75, 0.75, -1.5, 1.5)
NESTING_PRICE_TOLERANCE = 5.0e-12
NESTING_OBJECTIVE_TOLERANCE = 1.0e-12
STANDARD_ANCHOR_COS_CONFIG = COSConfig(
    terms=8192,
    truncation_l=10.0,
    bound_tolerance=1.0e-9,
)
STATE_INCREMENT_COS_CONFIG = COSConfig(
    terms=16384,
    truncation_l=10.0,
    bound_tolerance=1.0e-9,
)


class SDCVGRV20Error(StandardVGV3Error):
    """Raised when an SDC-VG-RV20 mathematical invariant fails."""


class SDCVGRV20CalibrationError(SDCVGRV20Error):
    """Calibration failure with the diagnostics from every start."""

    def __init__(self, message: str, diagnostics: pd.DataFrame) -> None:
        super().__init__(message)
        self.diagnostics = diagnostics.copy()


@dataclass(frozen=True)
class SDCVGParameters:
    """Normalised SDC-VG parameters in optimiser order."""

    sigma: float
    theta: float
    nu: float
    beta: float

    def as_array(self) -> np.ndarray:
        """Return ``(sigma, theta, nu, beta)`` as a float array."""

        return np.asarray(
            [self.sigma, self.theta, self.nu, self.beta],
            dtype=float,
        )

    def to_dict(self) -> dict[str, float]:
        """Return a serialisable parameter mapping."""

        return {
            "sigma": float(self.sigma),
            "theta": float(self.theta),
            "nu": float(self.nu),
            "beta": float(self.beta),
        }

    @classmethod
    def from_array(cls, values: Sequence[float]) -> SDCVGParameters:
        """Build parameters from optimiser order."""

        array = np.asarray(values, dtype=float)
        if array.shape != (4,):
            raise ValueError("SDC-VG parameter vector must have length four")
        return cls(*(float(value) for value in array))

    @classmethod
    def from_standard(
        cls,
        parameters: VGParameters,
        beta: float = 0.0,
    ) -> SDCVGParameters:
        """Extend Standard VG parameters by one clock coefficient."""

        return cls(
            sigma=float(parameters.sigma),
            theta=float(parameters.theta),
            nu=float(parameters.nu),
            beta=float(beta),
        )

    def standard_parameters(self) -> VGParameters:
        """Return the nested Standard VG component."""

        return VGParameters(self.sigma, self.theta, self.nu)


@dataclass(frozen=True)
class SDCParameterBounds:
    """Standard VG bounds plus a symmetric bound on beta."""

    vg: ParameterBounds = field(default_factory=ParameterBounds)
    beta: tuple[float, float] = DEFAULT_BETA_BOUNDS
    beta_boundary_tolerance: float = 1.0e-5

    def validate(self) -> None:
        """Reject malformed or asymmetric clock bounds."""

        self.vg.validate()
        if (
            len(self.beta) != 2
            or not np.isfinite(np.asarray(self.beta, dtype=float)).all()
            or self.beta[0] >= self.beta[1]
            or self.beta[0] >= 0.0
            or self.beta[1] <= 0.0
            or not math.isclose(
                abs(self.beta[0]),
                abs(self.beta[1]),
                rel_tol=0.0,
                abs_tol=0.0,
            )
        ):
            raise ValueError(
                "beta bounds must be finite, symmetric, and span zero"
            )
        if (
            not math.isfinite(self.beta_boundary_tolerance)
            or self.beta_boundary_tolerance < 0.0
        ):
            raise ValueError(
                "beta boundary tolerance must be finite and nonnegative"
            )

    def scipy_bounds(self) -> tuple[tuple[float, float], ...]:
        """Return four optimiser bounds."""

        self.validate()
        return (*self.vg.scipy_bounds(), self.beta)

    def contains(self, parameters: SDCVGParameters) -> bool:
        """Return whether all parameters are finite and inside their boxes."""

        self.validate()
        values = parameters.as_array()
        return bool(
            np.isfinite(values).all()
            and self.vg.contains(parameters.standard_parameters())
            and self.beta[0] <= parameters.beta <= self.beta[1]
        )

    def boundary_flags(
        self,
        parameters: SDCVGParameters,
    ) -> dict[str, bool]:
        """Return Standard VG and beta boundary flags."""

        flags = self.vg.boundary_flags(parameters.standard_parameters())
        flags["beta_at_lower_bound"] = bool(
            abs(parameters.beta - self.beta[0])
            <= self.beta_boundary_tolerance
        )
        flags["beta_at_upper_bound"] = bool(
            abs(parameters.beta - self.beta[1])
            <= self.beta_boundary_tolerance
        )
        return flags


@dataclass(frozen=True)
class RV20ClockWindow:
    """Standardisation of log RV20 over the training window, with the clock normaliser."""

    training_dates: tuple[pd.Timestamp, ...]
    training_rv20: tuple[float, ...]
    training_log_rv20: tuple[float, ...]
    training_z: tuple[float, ...]
    log_rv20_mean: float
    log_rv20_population_std: float

    @classmethod
    def from_frame(
        cls,
        frame: pd.DataFrame,
        columns: ValidatedV3Columns | None = None,
    ) -> RV20ClockWindow:
        """Build one window from 60 lagged states that are constant within each date."""

        columns = columns or ValidatedV3Columns()
        required = {columns.trade_date, columns.lagged_rv20}
        missing = sorted(required - set(frame.columns))
        if missing:
            raise SDCVGRV20Error(
                f"clock frame lacks columns: {missing}"
            )
        state = frame[[columns.trade_date, columns.lagged_rv20]].copy()
        state[columns.trade_date] = pd.to_datetime(
            state[columns.trade_date], errors="coerce"
        ).dt.normalize()
        state[columns.lagged_rv20] = pd.to_numeric(
            state[columns.lagged_rv20], errors="coerce"
        )
        if state[columns.trade_date].isna().any():
            raise SDCVGRV20Error("clock frame contains an invalid date")
        counts = state.groupby(columns.trade_date, sort=True)[
            columns.lagged_rv20
        ].nunique(dropna=False)
        if counts.gt(1).any():
            raise SDCVGRV20Error(
                "lagged RV20 is not constant within training date"
            )
        daily = (
            state.groupby(columns.trade_date, sort=True)[
                columns.lagged_rv20
            ]
            .first()
            .sort_index()
        )
        if len(daily) != WINDOW_SIZE:
            raise SDCVGRV20Error(
                "clock standardisation requires exactly 60 training dates"
            )
        values = daily.to_numpy(dtype=float)
        if not np.isfinite(values).all() or np.any(values <= 0.0):
            raise SDCVGRV20Error(
                "training lagged RV20 must be finite and positive"
            )
        x = np.log(values)
        mean = float(np.mean(x))
        population_std = float(np.std(x, ddof=0))
        if (
            not math.isfinite(mean)
            or not math.isfinite(population_std)
            or population_std <= 1.0e-12
        ):
            raise SDCVGRV20Error(
                "training log-RV20 population standard deviation is "
                "non-finite or degenerate"
            )
        z = (x - mean) / population_std
        if not np.isfinite(z).all():
            raise SDCVGRV20Error(
                "training standardised log-RV20 is non-finite"
            )
        return cls(
            training_dates=tuple(pd.Timestamp(value) for value in daily.index),
            training_rv20=tuple(float(value) for value in values),
            training_log_rv20=tuple(float(value) for value in x),
            training_z=tuple(float(value) for value in z),
            log_rv20_mean=mean,
            log_rv20_population_std=population_std,
        )

    def log_normaliser(self, beta: float) -> float:
        """Return stable ``log(mean(exp(beta*z_train)))``."""

        coefficient = float(beta)
        if not math.isfinite(coefficient):
            raise SDCVGRV20Error("beta must be finite")
        if coefficient == 0.0:
            return 0.0
        values = coefficient * np.asarray(self.training_z, dtype=float)
        result = float(logsumexp(values) - math.log(WINDOW_SIZE))
        if not math.isfinite(result):
            raise SDCVGRV20Error("clock log normaliser is non-finite")
        return result

    def standardise(self, rv20: Any) -> np.ndarray:
        """Standardise positive lagged RV20 using training-window moments."""

        values = np.asarray(rv20, dtype=float)
        if not np.isfinite(values).all() or np.any(values <= 0.0):
            raise SDCVGRV20Error(
                "lagged RV20 must be finite and positive"
            )
        z = (
            np.log(values) - self.log_rv20_mean
        ) / self.log_rv20_population_std
        if not np.isfinite(z).all():
            raise SDCVGRV20Error("standardised lagged RV20 is non-finite")
        return z

    def clock_speed(self, rv20: Any, beta: float) -> np.ndarray:
        """Return positive finite normalised clock speeds."""

        values = np.asarray(rv20, dtype=float)
        if float(beta) == 0.0:
            self.standardise(values)
            return np.ones(values.shape, dtype=float)
        z = self.standardise(values)
        log_clock = float(beta) * z - self.log_normaliser(beta)
        if not np.isfinite(log_clock).all():
            raise SDCVGRV20Error("log clock speed is non-finite")
        with np.errstate(over="raise", under="raise", invalid="raise"):
            try:
                speed = np.exp(log_clock)
            except FloatingPointError as exc:
                raise SDCVGRV20Error(
                    "clock-speed exponentiation failed"
                ) from exc
        if not np.isfinite(speed).all() or np.any(speed <= 0.0):
            raise SDCVGRV20Error(
                "clock speed must be finite and strictly positive"
            )
        return speed

    def training_clock_speeds(self, beta: float) -> np.ndarray:
        """Return the 60 training-date clock speeds."""

        speeds = self.clock_speed(self.training_rv20, beta)
        if not math.isclose(
            float(np.mean(speeds)),
            1.0,
            rel_tol=0.0,
            abs_tol=2.0e-14,
        ):
            raise SDCVGRV20Error(
                "training clock speeds do not have unweighted mean one"
            )
        return speeds

    def diagnostics(
        self,
        frame: pd.DataFrame,
        beta: float,
        *,
        state_role: str,
        columns: ValidatedV3Columns | None = None,
    ) -> pd.DataFrame:
        """Return one state and clock record per date."""

        columns = columns or ValidatedV3Columns()
        required = {columns.trade_date, columns.lagged_rv20}
        missing = sorted(required - set(frame.columns))
        if missing:
            raise SDCVGRV20Error(
                f"clock diagnostic frame lacks columns: {missing}"
            )
        grouped = frame.groupby(columns.trade_date, sort=True)[
            columns.lagged_rv20
        ]
        if grouped.nunique(dropna=False).gt(1).any():
            raise SDCVGRV20Error(
                "lagged RV20 is not constant within diagnostic date"
            )
        daily = grouped.first().sort_index()
        rv20 = daily.to_numpy(dtype=float)
        z = self.standardise(rv20)
        speeds = self.clock_speed(rv20, beta)
        return pd.DataFrame(
            {
                "trade_date": pd.DatetimeIndex(daily.index),
                "state_role": state_role,
                "lag1_realised_volatility_20d": rv20,
                "log_lag1_realised_volatility_20d": np.log(rv20),
                "training_log_rv20_mean": self.log_rv20_mean,
                "training_log_rv20_population_std": (
                    self.log_rv20_population_std
                ),
                "standardised_log_rv20": z,
                "beta": float(beta),
                "log_clock_normaliser": self.log_normaliser(beta),
                "clock_speed": speeds,
                "relative_clock_multiplier_per_one_sd": math.exp(float(beta)),
                "included_in_normaliser": state_role == "training",
            }
        )


@dataclass(frozen=True)
class SDCPriceDiagnostics:
    """Numerical diagnostics for process time and calendar time."""

    cos: COSPricingDiagnostics
    minimum_clock_speed: float
    maximum_clock_speed: float
    minimum_effective_time: float
    maximum_effective_time: float
    maximum_bound_violation: float
    maximum_parity_residual: float

    def to_dict(self) -> dict[str, float | int]:
        """Return flattened diagnostics suitable for a CSV row."""

        result: dict[str, float | int] = {
            f"cos_{name}": value
            for name, value in self.cos.to_dict().items()
        }
        result.update(
            {
                "minimum_clock_speed": self.minimum_clock_speed,
                "maximum_clock_speed": self.maximum_clock_speed,
                "minimum_effective_time": self.minimum_effective_time,
                "maximum_effective_time": self.maximum_effective_time,
                "maximum_bound_violation": self.maximum_bound_violation,
                "maximum_parity_residual": self.maximum_parity_residual,
            }
        )
        return result


@dataclass(frozen=True)
class SDCCalibrationConfig:
    """Calibration and validation settings for SDC-VG."""

    cos_config: COSConfig = field(
        default_factory=lambda: STATE_INCREMENT_COS_CONFIG
    )
    standard_anchor_cos_config: COSConfig = field(
        default_factory=lambda: STANDARD_ANCHOR_COS_CONFIG
    )
    parameter_bounds: SDCParameterBounds = field(
        default_factory=SDCParameterBounds
    )
    beta_starts: tuple[float, ...] = DEFAULT_BETA_STARTS
    optimizer_method: str = "SLSQP"
    maximum_iterations: int = 300
    function_tolerance: float = 1.0e-10
    objective_failure_value: float = 1.0e12
    parity_tolerance: float = 1.0e-9
    nested_objective_tolerance: float = NESTING_OBJECTIVE_TOLERANCE
    pricing_configuration_validated: bool = False

    def validate(self) -> None:
        """Reject malformed calibration controls."""

        self.cos_config.validate()
        self.standard_anchor_cos_config.validate()
        self.parameter_bounds.validate()
        if self.optimizer_method != "SLSQP":
            raise ValueError("only deterministic SLSQP is supported")
        if not self.beta_starts or 0.0 not in self.beta_starts:
            raise ValueError("beta starts must include zero")
        if not any(value < 0.0 for value in self.beta_starts):
            raise ValueError("beta starts must include a negative value")
        if not any(value > 0.0 for value in self.beta_starts):
            raise ValueError("beta starts must include a positive value")
        for beta in self.beta_starts:
            if (
                not math.isfinite(beta)
                or not self.parameter_bounds.beta[0]
                <= beta
                <= self.parameter_bounds.beta[1]
            ):
                raise ValueError(f"invalid beta start: {beta}")
        for value, name in (
            (self.function_tolerance, "function_tolerance"),
            (self.objective_failure_value, "objective_failure_value"),
            (self.parity_tolerance, "parity_tolerance"),
            (self.nested_objective_tolerance, "nested_objective_tolerance"),
        ):
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        if self.maximum_iterations < 1:
            raise ValueError("maximum_iterations must be positive")


@dataclass(frozen=True)
class SDCCalibrationResult:
    """Selected SDC estimate and its calibration diagnostics."""

    parameters: SDCVGParameters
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
    nested_baseline_objective: float
    objective_improvement_vs_nested: float
    price_diagnostics: SDCPriceDiagnostics
    clock_window: RV20ClockWindow


def _broadcast_sdc_inputs(
    forward: Any,
    strike: Any,
    calendar_maturity: Any,
    domestic_rate: Any,
    clock_speed: Any,
) -> tuple[tuple[int, ...], tuple[np.ndarray, ...]]:
    arrays = np.broadcast_arrays(
        np.asarray(forward, dtype=float),
        np.asarray(strike, dtype=float),
        np.asarray(calendar_maturity, dtype=float),
        np.asarray(domestic_rate, dtype=float),
        np.asarray(clock_speed, dtype=float),
    )
    if not np.isfinite(np.vstack([item.reshape(-1) for item in arrays])).all():
        raise VGPricingError("SDC pricing inputs must all be finite")
    forward_array, strike_array, maturity_array, _, clock_array = arrays
    if np.any(forward_array <= 0.0) or np.any(strike_array <= 0.0):
        raise VGPricingError("forward and strike must be positive")
    if np.any(maturity_array < 0.0):
        raise VGPricingError("calendar maturity must be nonnegative")
    if np.any(clock_array <= 0.0):
        raise VGPricingError("clock speed must be strictly positive")
    return arrays[0].shape, tuple(item.reshape(-1) for item in arrays)


def cos_sdc_vg_prices(
    forward: Any,
    strike: Any,
    calendar_maturity: Any,
    domestic_rate: Any,
    option_type: Any,
    clock_speed: Any,
    sigma: float,
    theta: float,
    nu: float,
    *,
    config: COSConfig | None = None,
    return_diagnostics: bool = False,
) -> Any:
    """Price SDC-VG with VG time ``a*T`` and calendar discount ``exp(-rT)``."""

    config = config or COSConfig(
        terms=8192,
        truncation_l=10.0,
        bound_tolerance=1.0e-9,
    )
    config.validate()
    validate_vg_parameters(
        sigma,
        theta,
        nu,
        admissibility_buffer=config.admissibility_buffer,
    )
    shape, flattened = _broadcast_sdc_inputs(
        forward,
        strike,
        calendar_maturity,
        domestic_rate,
        clock_speed,
    )
    (
        forward_flat,
        strike_flat,
        maturity_flat,
        domestic_flat,
        clock_flat,
    ) = flattened
    process_time = clock_flat * maturity_flat
    if not np.isfinite(process_time).all() or np.any(process_time < 0.0):
        raise VGPricingError("effective VG process time is invalid")
    undiscounted, cos_diagnostics = cos_forward_vg_prices(
        forward_flat,
        strike_flat,
        process_time,
        np.zeros_like(process_time),
        option_type,
        sigma,
        theta,
        nu,
        config=config,
        return_diagnostics=True,
    )
    discount = np.exp(-domestic_flat * maturity_flat)
    prices = discount * np.asarray(undiscounted, dtype=float)
    if not np.isfinite(prices).all():
        raise VGPricingError("SDC COS price is non-finite")
    lower, upper, _ = forward_option_bounds(
        forward_flat,
        strike_flat,
        maturity_flat,
        domestic_flat,
        option_type,
    )
    lower_array = np.asarray(lower, dtype=float)
    upper_array = np.asarray(upper, dtype=float)
    violation = float(
        max(
            np.max(lower_array - prices, initial=-np.inf),
            np.max(prices - upper_array, initial=-np.inf),
            0.0,
        )
    )
    if violation > config.bound_tolerance:
        raise VGPricingError(
            f"SDC COS price violates a bound by {violation:.16g}"
        )
    diagnostics = SDCPriceDiagnostics(
        cos=cos_diagnostics,
        minimum_clock_speed=float(np.min(clock_flat)),
        maximum_clock_speed=float(np.max(clock_flat)),
        minimum_effective_time=float(np.min(process_time)),
        maximum_effective_time=float(np.max(process_time)),
        maximum_bound_violation=violation,
        maximum_parity_residual=0.0,
    )
    reshaped = prices.reshape(shape)
    result: Any = float(reshaped) if reshaped.ndim == 0 else reshaped
    if return_diagnostics:
        return result, diagnostics
    return result


def carr_madan_sdc_vg_price(
    forward: float,
    strike: float,
    calendar_maturity: float,
    domestic_rate: float,
    option_type: Any,
    clock_speed: float,
    sigma: float,
    theta: float,
    nu: float,
    *,
    config: OracleConfig | None = None,
    return_diagnostics: bool = False,
) -> Any:
    """Adaptive Carr--Madan reference price with separate VG and calendar times."""

    shape, flattened = _broadcast_sdc_inputs(
        forward,
        strike,
        calendar_maturity,
        domestic_rate,
        clock_speed,
    )
    if shape != ():
        raise VGPricingError("SDC Carr-Madan oracle accepts scalar inputs")
    forward_value, strike_value, maturity, rate, speed = (
        float(item[0]) for item in flattened
    )
    process_time = speed * maturity
    output = carr_madan_forward_vg_price(
        forward_value,
        strike_value,
        process_time,
        0.0,
        option_type,
        sigma,
        theta,
        nu,
        config=config,
        return_diagnostics=return_diagnostics,
    )
    discount = math.exp(-rate * maturity)
    if return_diagnostics:
        price, diagnostics = output
        return discount * float(price), diagnostics
    return discount * float(output)


def cos_normalised_sdc_vg_prices(
    forward: Any,
    strike: Any,
    calendar_maturity: Any,
    domestic_rate: Any,
    option_type: Any,
    clock_speed: Any,
    sigma: float,
    theta: float,
    nu: float,
    *,
    increment_config: COSConfig | None = None,
    standard_anchor_config: COSConfig | None = None,
    return_diagnostics: bool = False,
) -> Any:
    """Price with a nested high-order state-clock increment.

    The price is

    ``P_anchor(a=1) + [P_high(a) - P_high(a=1)]``.

    ``P_anchor`` uses the Standard VG v3 settings ``N=8192, L=10``, and the
    state-clock increment uses the higher-order setting validated separately.
    The construction is continuous in clock speed and reproduces the Standard
    VG v3 price exactly at ``a=1``.
    """

    increment_config = increment_config or STATE_INCREMENT_COS_CONFIG
    standard_anchor_config = (
        standard_anchor_config or STANDARD_ANCHOR_COS_CONFIG
    )
    increment_config.validate()
    standard_anchor_config.validate()
    shape, flattened = _broadcast_sdc_inputs(
        forward,
        strike,
        calendar_maturity,
        domestic_rate,
        clock_speed,
    )
    (
        forward_flat,
        strike_flat,
        maturity_flat,
        domestic_flat,
        clock_flat,
    ) = flattened
    anchor, anchor_diagnostics = cos_sdc_vg_prices(
        forward_flat,
        strike_flat,
        maturity_flat,
        domestic_flat,
        option_type,
        np.ones_like(clock_flat),
        sigma,
        theta,
        nu,
        config=standard_anchor_config,
        return_diagnostics=True,
    )
    if np.array_equal(clock_flat, np.ones_like(clock_flat)):
        prices = np.asarray(anchor, dtype=float)
        active_diagnostics = anchor_diagnostics
    else:
        state_price, state_diagnostics = cos_sdc_vg_prices(
            forward_flat,
            strike_flat,
            maturity_flat,
            domestic_flat,
            option_type,
            clock_flat,
            sigma,
            theta,
            nu,
            config=increment_config,
            return_diagnostics=True,
        )
        increment_base = cos_sdc_vg_prices(
            forward_flat,
            strike_flat,
            maturity_flat,
            domestic_flat,
            option_type,
            np.ones_like(clock_flat),
            sigma,
            theta,
            nu,
            config=increment_config,
        )
        prices = (
            np.asarray(anchor, dtype=float)
            + np.asarray(state_price, dtype=float)
            - np.asarray(increment_base, dtype=float)
        )
        active_diagnostics = state_diagnostics
    if not np.isfinite(prices).all():
        raise VGPricingError("anchored SDC COS price is non-finite")
    lower, upper, _ = forward_option_bounds(
        forward_flat,
        strike_flat,
        maturity_flat,
        domestic_flat,
        option_type,
    )
    violation = float(
        max(
            np.max(
                np.asarray(lower, dtype=float) - prices,
                initial=-np.inf,
            ),
            np.max(
                prices - np.asarray(upper, dtype=float),
                initial=-np.inf,
            ),
            0.0,
        )
    )
    tolerance = max(
        increment_config.bound_tolerance,
        standard_anchor_config.bound_tolerance,
    )
    if violation > tolerance:
        raise VGPricingError(
            "anchored SDC COS price violates a bound by "
            f"{violation:.16g}"
        )
    process_time = clock_flat * maturity_flat
    diagnostics = SDCPriceDiagnostics(
        cos=active_diagnostics.cos,
        minimum_clock_speed=float(np.min(clock_flat)),
        maximum_clock_speed=float(np.max(clock_flat)),
        minimum_effective_time=float(np.min(process_time)),
        maximum_effective_time=float(np.max(process_time)),
        maximum_bound_violation=violation,
        maximum_parity_residual=0.0,
    )
    reshaped = prices.reshape(shape)
    result: Any = float(reshaped) if reshaped.ndim == 0 else reshaped
    if return_diagnostics:
        return result, diagnostics
    return result


def black_sdc_forward_prices(
    forward: Any,
    strike: Any,
    calendar_maturity: Any,
    domestic_rate: Any,
    option_type: Any,
    clock_speed: Any,
    volatility: float,
) -> Any:
    """Return the Brownian forward limit under the SDC time change."""

    shape, flattened = _broadcast_sdc_inputs(
        forward,
        strike,
        calendar_maturity,
        domestic_rate,
        clock_speed,
    )
    forward_flat, strike_flat, maturity, rate, speed = flattened
    process_time = speed * maturity
    undiscounted = np.asarray(
        black_forward_prices(
            forward_flat,
            strike_flat,
            process_time,
            np.zeros_like(process_time),
            option_type,
            volatility,
        ),
        dtype=float,
    )
    prices = np.exp(-rate * maturity) * undiscounted
    reshaped = prices.reshape(shape)
    return float(reshaped) if reshaped.ndim == 0 else reshaped


def forward_sdc_vg_log_characteristic(
    u: Any,
    forward: Any,
    calendar_maturity: Any,
    clock_speed: Any,
    sigma: float,
    theta: float,
    nu: float,
) -> Any:
    """Return ``log(S_T)`` characteristic function at process time ``a*T``."""

    arrays = np.broadcast_arrays(
        np.asarray(forward, dtype=float),
        np.asarray(calendar_maturity, dtype=float),
        np.asarray(clock_speed, dtype=float),
    )
    if (
        not np.isfinite(np.vstack([item.reshape(-1) for item in arrays])).all()
        or np.any(arrays[0] <= 0.0)
        or np.any(arrays[1] < 0.0)
        or np.any(arrays[2] <= 0.0)
    ):
        raise VGPricingError("invalid SDC characteristic-function inputs")
    return forward_vg_log_characteristic(
        u,
        arrays[0],
        arrays[1] * arrays[2],
        sigma,
        theta,
        nu,
    )


def _clock_speed_for_frame(
    frame: pd.DataFrame,
    parameters: SDCVGParameters,
    window: RV20ClockWindow,
    columns: ValidatedV3Columns,
) -> np.ndarray:
    return window.clock_speed(
        pd.to_numeric(
            frame[columns.lagged_rv20], errors="coerce"
        ).to_numpy(dtype=float),
        parameters.beta,
    ).reshape(-1)


def price_sdc_vg_rv20(
    frame: pd.DataFrame,
    parameters: SDCVGParameters,
    clock_window: RV20ClockWindow,
    *,
    cos_config: COSConfig,
    standard_anchor_cos_config: COSConfig | None = None,
    columns: ValidatedV3Columns | None = None,
    return_diagnostics: bool = False,
) -> Any:
    """Price a version-3 frame under Normalised SDC-VG-RV20."""

    columns = columns or ValidatedV3Columns()
    required = {
        columns.trade_date,
        columns.forward,
        columns.strike,
        columns.maturity,
        columns.domestic_rate,
        columns.option_type,
        columns.market_price,
        columns.lagged_rv20,
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise SDCVGRV20Error(f"pricing frame lacks columns: {missing}")
    priced = frame.copy()
    speeds = _clock_speed_for_frame(
        priced, parameters, clock_window, columns
    )
    output, diagnostics = cos_normalised_sdc_vg_prices(
        priced[columns.forward].to_numpy(dtype=float),
        priced[columns.strike].to_numpy(dtype=float),
        priced[columns.maturity].to_numpy(dtype=float),
        priced[columns.domestic_rate].to_numpy(dtype=float),
        priced[columns.option_type].to_numpy(),
        speeds,
        parameters.sigma,
        parameters.theta,
        parameters.nu,
        increment_config=cos_config,
        standard_anchor_config=standard_anchor_cos_config,
        return_diagnostics=True,
    )
    prices = np.asarray(output, dtype=float)
    market = pd.to_numeric(
        priced[columns.market_price], errors="coerce"
    ).to_numpy(dtype=float)
    if (
        prices.shape != (len(priced),)
        or not np.isfinite(prices).all()
        or not np.isfinite(market).all()
    ):
        raise SDCVGRV20Error("SDC frame pricing is non-finite")
    lower, upper, parity = forward_option_bounds(
        priced[columns.forward].to_numpy(dtype=float),
        priced[columns.strike].to_numpy(dtype=float),
        priced[columns.maturity].to_numpy(dtype=float),
        priced[columns.domestic_rate].to_numpy(dtype=float),
        priced[columns.option_type].to_numpy(),
    )
    lower_array = np.asarray(lower, dtype=float)
    upper_array = np.asarray(upper, dtype=float)
    violations = np.maximum.reduce(
        [
            lower_array - prices,
            prices - upper_array,
            np.zeros(len(prices)),
        ]
    )
    if float(violations.max(initial=0.0)) > cos_config.bound_tolerance:
        raise SDCVGRV20Error("SDC model price violates a forward bound")
    priced["clock_speed"] = speeds
    priced["effective_vg_time"] = (
        speeds * priced[columns.maturity].to_numpy(dtype=float)
    )
    priced["model_price"] = prices
    priced["pricing_error"] = prices - market
    priced["model_price_lower_bound"] = lower_array
    priced["model_price_upper_bound"] = upper_array
    priced["model_price_bound_violation"] = violations
    priced["forward_put_call_parity_value"] = np.asarray(
        parity, dtype=float
    )
    if return_diagnostics:
        return priced, diagnostics
    return priced


def add_sdc_price_identity_checks(
    priced: pd.DataFrame,
    parameters: SDCVGParameters,
    clock_window: RV20ClockWindow,
    *,
    cos_config: COSConfig,
    standard_anchor_cos_config: COSConfig | None = None,
    parity_tolerance: float = 1.0e-9,
    columns: ValidatedV3Columns | None = None,
) -> pd.DataFrame:
    """Append SDC call/put, parity and bound checks."""

    columns = columns or ValidatedV3Columns()
    checked = priced.copy()
    speeds = _clock_speed_for_frame(
        checked, parameters, clock_window, columns
    )
    arguments = (
        checked[columns.forward].to_numpy(dtype=float),
        checked[columns.strike].to_numpy(dtype=float),
        checked[columns.maturity].to_numpy(dtype=float),
        checked[columns.domestic_rate].to_numpy(dtype=float),
    )
    calls = np.asarray(
        cos_normalised_sdc_vg_prices(
            *arguments,
            np.repeat("call", len(checked)),
            speeds,
            parameters.sigma,
            parameters.theta,
            parameters.nu,
            increment_config=cos_config,
            standard_anchor_config=standard_anchor_cos_config,
        ),
        dtype=float,
    )
    puts = np.asarray(
        cos_normalised_sdc_vg_prices(
            *arguments,
            np.repeat("put", len(checked)),
            speeds,
            parameters.sigma,
            parameters.theta,
            parameters.nu,
            increment_config=cos_config,
            standard_anchor_config=standard_anchor_cos_config,
        ),
        dtype=float,
    )
    lower, upper, parity = forward_option_bounds(
        *arguments,
        checked[columns.option_type].to_numpy(),
    )
    parity_array = np.asarray(parity, dtype=float)
    lower_array = np.asarray(lower, dtype=float)
    upper_array = np.asarray(upper, dtype=float)
    residual = np.abs(calls - puts - parity_array)
    kinds = (
        checked[columns.option_type]
        .astype(str)
        .str.strip()
        .str.upper()
        .isin(("C", "CALL", "CE"))
        .to_numpy()
    )
    selected = np.where(kinds, calls, puts)
    model = checked["model_price"].to_numpy(dtype=float)
    side_difference = np.abs(selected - model)
    violations = np.maximum.reduce(
        [
            lower_array - model,
            model - upper_array,
            np.zeros(len(model)),
        ]
    )
    if not np.isfinite(
        np.column_stack(
            (
                calls,
                puts,
                residual,
                side_difference,
                violations,
            )
        )
    ).all():
        raise SDCVGRV20Error("SDC identity checks are non-finite")
    if float(residual.max(initial=0.0)) > parity_tolerance:
        raise SDCVGRV20Error("SDC forward parity check failed")
    if float(side_difference.max(initial=0.0)) > 2.0e-12:
        raise SDCVGRV20Error("SDC selected-side repricing failed")
    if (
        float(violations.max(initial=0.0))
        > cos_config.bound_tolerance
    ):
        raise SDCVGRV20Error("SDC price-bound check failed")
    checked["model_call_price_parity_check"] = calls
    checked["model_put_price_parity_check"] = puts
    checked["put_call_parity_residual"] = residual
    checked["selected_side_repricing_difference"] = side_difference
    checked["model_price_bound_violation"] = violations
    return checked


def deterministic_sdc_starts(
    saved_standard: VGParameters,
    *,
    config: SDCCalibrationConfig,
    previous: SDCVGParameters | None = None,
) -> tuple[tuple[str, SDCVGParameters], ...]:
    """Return deterministic starts spanning both clock directions."""

    config.validate()
    candidates: list[tuple[str, SDCVGParameters]] = [
        (
            f"saved_standard_beta_{beta:+g}",
            SDCVGParameters.from_standard(saved_standard, beta),
        )
        for beta in config.beta_starts
    ]
    candidates.append(
        (
            "neutral_vg_beta_0",
            SDCVGParameters(0.05, 0.0, 0.05, 0.0),
        )
    )
    if previous is not None:
        candidates.append(("previous_date_warm_start", previous))
    unique: list[tuple[str, SDCVGParameters]] = []
    for label, parameters in candidates:
        if not config.parameter_bounds.contains(parameters):
            raise SDCVGRV20Error(
                f"deterministic start is outside bounds: {parameters}"
            )
        validate_vg_parameters(
            parameters.sigma,
            parameters.theta,
            parameters.nu,
            admissibility_buffer=(
                config.parameter_bounds.vg.admissibility_buffer
            ),
        )
        if not any(
            np.array_equal(parameters.as_array(), item.as_array())
            for _, item in unique
        ):
            unique.append((label, parameters))
    return tuple(unique)


def _post_validate_candidate(
    sample: pd.DataFrame,
    parameters: SDCVGParameters,
    clock_window: RV20ClockWindow,
    config: SDCCalibrationConfig,
    columns: ValidatedV3Columns,
) -> tuple[
    pd.DataFrame,
    ErrorMetricsV3,
    SDCPriceDiagnostics,
    float,
    float,
]:
    if not config.parameter_bounds.contains(parameters):
        raise SDCVGRV20Error("candidate is outside parameter bounds")
    validate_vg_parameters(
        parameters.sigma,
        parameters.theta,
        parameters.nu,
        admissibility_buffer=(
            config.parameter_bounds.vg.admissibility_buffer
        ),
    )
    fitted, diagnostics = price_sdc_vg_rv20(
        sample,
        parameters,
        clock_window,
        cos_config=config.cos_config,
        standard_anchor_cos_config=config.standard_anchor_cos_config,
        columns=columns,
        return_diagnostics=True,
    )
    fitted = add_sdc_price_identity_checks(
        fitted,
        parameters,
        clock_window,
        cos_config=config.cos_config,
        standard_anchor_cos_config=config.standard_anchor_cos_config,
        parity_tolerance=config.parity_tolerance,
        columns=columns,
    )
    metrics = calculate_error_metrics_v3(fitted, columns=columns)
    maximum_bound = float(
        fitted["model_price_bound_violation"].max()
    )
    maximum_parity = float(fitted["put_call_parity_residual"].max())
    return (
        fitted,
        metrics,
        diagnostics,
        maximum_bound,
        maximum_parity,
    )


def verify_nested_standard_vg(
    frame: pd.DataFrame,
    saved_standard: VGParameters,
    clock_window: RV20ClockWindow,
    *,
    cos_config: COSConfig,
    standard_anchor_cos_config: COSConfig | None = None,
    columns: ValidatedV3Columns | None = None,
) -> dict[str, Any]:
    """Compare beta-zero SDC prices and metrics with Standard VG."""

    columns = columns or ValidatedV3Columns()
    standard = price_standard_vg_v3(
        frame,
        saved_standard,
        cos_config=(
            standard_anchor_cos_config or STANDARD_ANCHOR_COS_CONFIG
        ),
        columns=columns,
    )
    sdc = price_sdc_vg_rv20(
        frame,
        SDCVGParameters.from_standard(saved_standard, 0.0),
        clock_window,
        cos_config=cos_config,
        standard_anchor_cos_config=standard_anchor_cos_config,
        columns=columns,
    )
    standard_prices = standard["model_price"].to_numpy(dtype=float)
    sdc_prices = sdc["model_price"].to_numpy(dtype=float)
    price_difference = np.abs(sdc_prices - standard_prices)
    standard_metrics = calculate_error_metrics_v3(
        standard, columns=columns
    )
    sdc_metrics = calculate_error_metrics_v3(sdc, columns=columns)
    metric_names = (
        "date_balanced_lwrmse",
        "pooled_lwrmse",
        "rmse",
        "mae",
        "mean_signed_error",
    )
    metric_differences = {
        name: abs(
            float(getattr(sdc_metrics, name))
            - float(getattr(standard_metrics, name))
        )
        for name in metric_names
    }
    maximum_price = float(price_difference.max(initial=0.0))
    maximum_metric = float(max(metric_differences.values(), default=0.0))
    if maximum_price > NESTING_PRICE_TOLERANCE:
        raise SDCVGRV20Error(
            f"beta-zero price nesting failed by {maximum_price:.16g}"
        )
    if maximum_metric > NESTING_OBJECTIVE_TOLERANCE:
        raise SDCVGRV20Error(
            f"beta-zero metric nesting failed by {maximum_metric:.16g}"
        )
    return {
        "rows": int(len(frame)),
        "maximum_absolute_price_difference": maximum_price,
        "maximum_absolute_metric_difference": maximum_metric,
        "metric_differences": metric_differences,
        "standard_metrics": standard_metrics.to_dict(),
        "sdc_beta_zero_metrics": sdc_metrics.to_dict(),
        "sdc_beta_zero_prices": sdc_prices,
        "standard_prices": standard_prices,
    }


def calibrate_sdc_vg_rv20(
    sample: pd.DataFrame,
    *,
    saved_standard: VGParameters,
    config: SDCCalibrationConfig,
    previous: SDCVGParameters | None = None,
    columns: ValidatedV3Columns | None = None,
) -> SDCCalibrationResult:
    """Calibrate SDC-VG on one 60-date window, keeping the nested Standard VG candidate."""

    columns = columns or ValidatedV3Columns()
    config.validate()
    if not config.pricing_configuration_validated:
        raise SDCVGRV20Error(
            "SDC COS configuration is not marked validated"
        )
    try:
        calibration_sample = add_objective_weights(
            sample, columns=columns
        )
    except ExperimentDesignV3Error as exc:
        raise SDCVGRV20Error(str(exc)) from exc
    if (
        calibration_sample[columns.trade_date].nunique() != WINDOW_SIZE
        or len(calibration_sample) != 600
    ):
        raise SDCVGRV20Error(
            "SDC calibration requires 60 dates and 600 rows"
        )
    window = RV20ClockWindow.from_frame(calibration_sample, columns)
    nesting = verify_nested_standard_vg(
        calibration_sample,
        saved_standard,
        window,
        cos_config=config.cos_config,
        standard_anchor_cos_config=config.standard_anchor_cos_config,
        columns=columns,
    )
    nested_parameters = SDCVGParameters.from_standard(saved_standard, 0.0)
    (
        nested_fitted,
        nested_metrics,
        nested_price_diagnostics,
        nested_bound,
        nested_parity,
    ) = _post_validate_candidate(
        calibration_sample,
        nested_parameters,
        window,
        config,
        columns,
    )
    nested_objective = nested_metrics.date_balanced_lwrmse
    recorded_standard_objective = float(
        nesting["standard_metrics"]["date_balanced_lwrmse"]
    )
    if abs(nested_objective - recorded_standard_objective) > (
        config.nested_objective_tolerance
    ):
        raise SDCVGRV20Error(
            "mandatory nested candidate does not reproduce Standard VG "
            "training objective"
        )

    diagnostics_rows: list[dict[str, Any]] = []
    accepted: list[dict[str, Any]] = [
        {
            "start_index": 0,
            "parameters": nested_parameters,
            "fitted": nested_fitted,
            "metrics": nested_metrics,
            "price_diagnostics": nested_price_diagnostics,
            "bound_violation": nested_bound,
            "parity_residual": nested_parity,
            "message": "mandatory saved Standard VG beta=0 candidate",
            "iterations": 0,
            "evaluations": 0,
        }
    ]
    nested_clock = window.training_clock_speeds(0.0)
    diagnostics_rows.append(
        {
            "start_index": 0,
            "candidate_kind": "nested_saved_standard_beta_0",
            "optimizer_run": False,
            "start_sigma": saved_standard.sigma,
            "start_theta": saved_standard.theta,
            "start_nu": saved_standard.nu,
            "start_beta": 0.0,
            "final_sigma": saved_standard.sigma,
            "final_theta": saved_standard.theta,
            "final_nu": saved_standard.nu,
            "final_beta": 0.0,
            "reported_objective": nested_objective,
            "validated_objective": nested_objective,
            "optimizer_success": True,
            "accepted": True,
            "optimizer_message": (
                "mandatory exact nested candidate retained without optimisation"
            ),
            "iterations": 0,
            "function_evaluations": 0,
            "objective_evaluations": 0,
            "failed_objective_evaluations": 0,
            "last_objective_failure": "",
            "validation_failure": "",
            "runtime_seconds": 0.0,
            "admissibility_margin": vg_admissibility_margin(
                saved_standard.sigma,
                saved_standard.theta,
                saved_standard.nu,
            ),
            "minimum_training_clock_speed": float(nested_clock.min()),
            "maximum_training_clock_speed": float(nested_clock.max()),
            "maximum_bound_violation": nested_bound,
            "maximum_parity_residual": nested_parity,
            **config.parameter_bounds.boundary_flags(nested_parameters),
        }
    )

    weights = calibration_sample[
        "date_balanced_weight"
    ].to_numpy(dtype=float)
    market = calibration_sample[columns.market_price].to_numpy(dtype=float)
    starts = deterministic_sdc_starts(
        saved_standard, config=config, previous=previous
    )
    total_start = time.perf_counter()

    for start_offset, (start_kind, start) in enumerate(starts, start=1):
        evaluation_count = 0
        failed_evaluations = 0
        last_failure = ""

        def objective(values: np.ndarray) -> float:
            nonlocal evaluation_count, failed_evaluations, last_failure
            evaluation_count += 1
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
                speeds = _clock_speed_for_frame(
                    calibration_sample, parameters, window, columns
                )
                prices = np.asarray(
                    cos_normalised_sdc_vg_prices(
                        calibration_sample[
                            columns.forward
                        ].to_numpy(dtype=float),
                        calibration_sample[
                            columns.strike
                        ].to_numpy(dtype=float),
                        calibration_sample[
                            columns.maturity
                        ].to_numpy(dtype=float),
                        calibration_sample[
                            columns.domestic_rate
                        ].to_numpy(dtype=float),
                        calibration_sample[columns.option_type].to_numpy(),
                        speeds,
                        parameters.sigma,
                        parameters.theta,
                        parameters.nu,
                        increment_config=config.cos_config,
                        standard_anchor_config=(
                            config.standard_anchor_cos_config
                        ),
                    ),
                    dtype=float,
                )
                value = float(
                    np.sqrt(np.dot(weights, (prices - market) ** 2))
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
                failed_evaluations += 1
                last_failure = str(exc)
                margin = vg_admissibility_margin(*values[:3])
                shortfall = (
                    config.parameter_bounds.vg.admissibility_buffer - margin
                    if math.isfinite(margin)
                    else 1.0
                )
                return float(
                    config.objective_failure_value
                    + max(shortfall, 0.0) ** 2
                )

        def admissibility_constraint(values: np.ndarray) -> float:
            margin = vg_admissibility_margin(*values[:3])
            if not math.isfinite(margin):
                return -1.0
            return float(
                margin
                - config.parameter_bounds.vg.admissibility_buffer
            )

        start_time = time.perf_counter()
        optimizer_exception = ""
        try:
            result = minimize(
                objective,
                start.as_array(),
                method=config.optimizer_method,
                bounds=config.parameter_bounds.scipy_bounds(),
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
            final = SDCVGParameters.from_array(result.x)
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
        price_diagnostics: SDCPriceDiagnostics | None = None
        bound_violation = math.nan
        parity_residual = math.nan
        if optimizer_success and math.isfinite(reported_objective):
            try:
                (
                    fitted,
                    metrics,
                    price_diagnostics,
                    bound_violation,
                    parity_residual,
                ) = _post_validate_candidate(
                    calibration_sample,
                    final,
                    window,
                    config,
                    columns,
                )
                if reported_objective >= config.objective_failure_value:
                    raise SDCVGRV20Error(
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
                    raise SDCVGRV20Error(
                        "reported and validated objectives differ by "
                        f"{objective_difference:.16g}"
                    )
                accepted_candidate = True
            except (
                ExperimentDesignV3Error,
                SDCVGRV20Error,
                VGPricingError,
                ValueError,
            ) as exc:
                validation_failure = str(exc)
        else:
            validation_failure = (
                optimizer_exception
                or "optimizer did not report finite success"
            )
        clock_min = math.nan
        clock_max = math.nan
        try:
            final_clock = window.training_clock_speeds(final.beta)
            clock_min = float(final_clock.min())
            clock_max = float(final_clock.max())
        except (SDCVGRV20Error, ValueError):
            pass
        diagnostics_rows.append(
            {
                "start_index": start_offset,
                "candidate_kind": start_kind,
                "optimizer_run": True,
                "start_sigma": start.sigma,
                "start_theta": start.theta,
                "start_nu": start.nu,
                "start_beta": start.beta,
                "final_sigma": final.sigma,
                "final_theta": final.theta,
                "final_nu": final.nu,
                "final_beta": final.beta,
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
                    final.sigma, final.theta, final.nu
                ),
                "minimum_training_clock_speed": clock_min,
                "maximum_training_clock_speed": clock_max,
                "maximum_bound_violation": bound_violation,
                "maximum_parity_residual": parity_residual,
                **config.parameter_bounds.boundary_flags(final),
            }
        )
        if accepted_candidate:
            accepted.append(
                {
                    "start_index": start_offset,
                    "parameters": final,
                    "fitted": fitted,
                    "metrics": metrics,
                    "price_diagnostics": price_diagnostics,
                    "bound_violation": bound_violation,
                    "parity_residual": parity_residual,
                    "message": optimizer_message,
                    "iterations": iterations,
                    "evaluations": evaluations,
                }
            )

    diagnostics = pd.DataFrame.from_records(diagnostics_rows)
    if not accepted:
        raise SDCVGRV20CalibrationError(
            "no SDC candidate passed every criterion", diagnostics
        )
    chosen = min(
        accepted,
        key=lambda item: (
            item["metrics"].date_balanced_lwrmse,
            item["start_index"],
        ),
    )
    chosen_objective = float(
        chosen["metrics"].date_balanced_lwrmse
    )
    if (
        chosen_objective
        > nested_objective + config.nested_objective_tolerance
    ):
        raise SDCVGRV20Error(
            "chosen SDC objective is worse than its retained nested candidate"
        )
    diagnostics["chosen"] = diagnostics["start_index"].eq(
        chosen["start_index"]
    )
    parameters = chosen["parameters"]
    return SDCCalibrationResult(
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
            parameters.sigma,
            parameters.theta,
            parameters.nu,
        ),
        parameter_boundary_flags=(
            config.parameter_bounds.boundary_flags(parameters)
        ),
        nested_baseline_objective=nested_objective,
        objective_improvement_vs_nested=(
            nested_objective - chosen_objective
        ),
        price_diagnostics=chosen["price_diagnostics"],
        clock_window=window,
    )


__all__ = [
    "DEFAULT_BETA_BOUNDS",
    "DEFAULT_BETA_STARTS",
    "NESTING_OBJECTIVE_TOLERANCE",
    "NESTING_PRICE_TOLERANCE",
    "STANDARD_ANCHOR_COS_CONFIG",
    "STATE_INCREMENT_COS_CONFIG",
    "RV20ClockWindow",
    "SDCCalibrationConfig",
    "SDCCalibrationResult",
    "SDCParameterBounds",
    "SDCPriceDiagnostics",
    "SDCVGRV20CalibrationError",
    "SDCVGRV20Error",
    "SDCVGParameters",
    "add_sdc_price_identity_checks",
    "black_sdc_forward_prices",
    "calibrate_sdc_vg_rv20",
    "carr_madan_sdc_vg_price",
    "cos_normalised_sdc_vg_prices",
    "cos_sdc_vg_prices",
    "deterministic_sdc_starts",
    "forward_sdc_vg_log_characteristic",
    "price_sdc_vg_rv20",
    "verify_nested_standard_vg",
]
