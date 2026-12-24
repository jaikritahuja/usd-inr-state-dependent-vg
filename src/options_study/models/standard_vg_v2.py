"""Rolling calibration for Standard VG v2.

The module uses the version-2 panel and the COS pricer in
:mod:`options_study.models.vg_pricing`. It does not read version-1 results.

The calibration loss gives every training date equal total weight. Within a
date, contract weights are proportional to
``log1p(volume) + log1p(open_interest)``. Calibration contracts are chosen
without model prices or errors: each option type gets a balanced quota, its
contracts are split into groups by log-forward moneyness, and the most
liquid contract in each group is kept.
"""

from __future__ import annotations

import math
import time
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from options_study.models.vg_pricing import (
    COSConfig,
    COSPricingDiagnostics,
    VGPricingError,
    cos_vg_prices,
    validate_vg_parameters,
    vg_admissibility_margin,
)

SIGNED_ERROR_CONVENTION = (
    "model_price - market_price; positive means model overpricing and "
    "negative means model underpricing"
)


class StandardVGV2Error(ValueError):
    """Raised when version-2 data or calibration checks fail."""


class VGCalibrationError(StandardVGV2Error):
    """Calibration failure with diagnostics from every start."""

    def __init__(self, message: str, diagnostics: pd.DataFrame) -> None:
        super().__init__(message)
        self.diagnostics = diagnostics.copy()


@dataclass(frozen=True)
class ValidatedV2Columns:
    """Mapping from model concepts to version-2 panel columns."""

    trade_date: str = "trade_date"
    expiry_date: str = "expiry_date"
    option_type: str = "option_type"
    strike: str = "strike"
    market_price: str = "market_price"
    close_price: str = "close_price"
    settlement_price: str = "settlement_price"
    spot: str = "spot_usdinr"
    maturity: str = "years_to_expiry"
    domestic_rate: str = "india_rate_continuous"
    foreign_rate: str = "us_rate_continuous"
    domestic_availability_date: str = "india_rate_availability_date"
    foreign_availability_date: str = "us_rate_assumed_availability_date"
    volume: str = "volume"
    open_interest: str = "open_interest"
    lagged_rv20: str = "lag1_realised_volatility_20d"
    source_contract_id: str = "source_contract_id"
    primary_eligible: str = "is_primary_eligible"
    price_lower_bound: str = "option_price_lower_bound"
    price_upper_bound: str = "option_price_upper_bound"
    close_within_bounds: str = "close_price_within_bounds"
    eligibility_filters: tuple[str, ...] = (
        "filter_valid_option_type",
        "filter_finite_positive_close",
        "filter_finite_positive_spot",
        "filter_finite_positive_strike",
        "filter_positive_ttm",
        "filter_maturity_7_90d",
        "filter_valid_india_rate",
        "filter_valid_us_rate",
        "filter_valid_volume",
        "filter_valid_open_interest",
        "filter_close_within_bounds",
    )

    def required_columns(self) -> tuple[str, ...]:
        """Return all fields required by the model-comparison contract."""

        return (
            self.trade_date,
            self.expiry_date,
            self.option_type,
            self.strike,
            self.market_price,
            self.close_price,
            self.settlement_price,
            self.spot,
            self.maturity,
            self.domestic_rate,
            self.foreign_rate,
            self.domestic_availability_date,
            self.foreign_availability_date,
            self.volume,
            self.open_interest,
            self.lagged_rv20,
            self.source_contract_id,
            self.primary_eligible,
            self.price_lower_bound,
            self.price_upper_bound,
            self.close_within_bounds,
            *self.eligibility_filters,
        )

    def economic_key(self) -> tuple[str, ...]:
        """Return the canonical unique contract/date key."""

        return (
            self.trade_date,
            self.expiry_date,
            self.option_type,
            self.strike,
        )


@dataclass(frozen=True)
class VGParameters:
    """Standard Variance Gamma parameters."""

    sigma: float
    theta: float
    nu: float

    def as_array(self) -> np.ndarray:
        """Return parameters in optimiser order."""

        return np.asarray([self.sigma, self.theta, self.nu], dtype=float)

    def to_dict(self) -> dict[str, float]:
        """Return a serialisable parameter mapping."""

        return {
            "sigma": float(self.sigma),
            "theta": float(self.theta),
            "nu": float(self.nu),
        }

    @classmethod
    def from_array(cls, values: Sequence[float]) -> VGParameters:
        """Build parameters from optimiser order."""

        array = np.asarray(values, dtype=float)
        if array.shape != (3,):
            raise ValueError("VG parameter vector must have length three")
        return cls(*(float(value) for value in array))


@dataclass(frozen=True)
class ParameterBounds:
    """Box bounds and a buffer inside the martingale domain."""

    sigma: tuple[float, float] = (0.001, 2.0)
    theta: tuple[float, float] = (-2.0, 2.0)
    nu: tuple[float, float] = (0.001, 5.0)
    admissibility_buffer: float = 1.0e-8
    boundary_tolerance: float = 1.0e-5

    def validate(self) -> None:
        """Reject malformed bounds."""

        for name, pair in (
            ("sigma", self.sigma),
            ("theta", self.theta),
            ("nu", self.nu),
        ):
            if (
                len(pair) != 2
                or not np.isfinite(np.asarray(pair, dtype=float)).all()
                or pair[0] >= pair[1]
            ):
                raise ValueError(f"invalid {name} bounds: {pair}")
        if self.sigma[0] <= 0 or self.nu[0] <= 0:
            raise ValueError("sigma and nu lower bounds must be positive")
        if (
            not math.isfinite(self.admissibility_buffer)
            or self.admissibility_buffer <= 0
        ):
            raise ValueError("admissibility_buffer must be finite and positive")
        if (
            not math.isfinite(self.boundary_tolerance)
            or self.boundary_tolerance < 0
        ):
            raise ValueError("boundary_tolerance must be finite and nonnegative")

    def scipy_bounds(self) -> tuple[tuple[float, float], ...]:
        """Return bounds in optimiser order."""

        self.validate()
        return (self.sigma, self.theta, self.nu)

    def contains(self, parameters: VGParameters) -> bool:
        """Return whether parameters are finite and within all box bounds."""

        values = parameters.as_array()
        pairs = self.scipy_bounds()
        return bool(
            np.isfinite(values).all()
            and all(lower <= value <= upper for value, (lower, upper) in zip(values, pairs))
        )

    def boundary_flags(self, parameters: VGParameters) -> dict[str, bool]:
        """Flag estimates within tolerance of each lower or upper bound."""

        flags: dict[str, bool] = {}
        for name, value, (lower, upper) in zip(
            ("sigma", "theta", "nu"),
            parameters.as_array(),
            self.scipy_bounds(),
        ):
            flags[f"{name}_at_lower_bound"] = bool(
                abs(value - lower) <= self.boundary_tolerance
            )
            flags[f"{name}_at_upper_bound"] = bool(
                abs(value - upper) <= self.boundary_tolerance
            )
        return flags


_DEFAULT_STARTS = (
    VGParameters(0.05, 0.00, 0.05),
    VGParameters(0.10, -0.10, 0.10),
    VGParameters(0.20, -0.25, 0.25),
    VGParameters(0.35, -0.50, 0.50),
    VGParameters(0.15, 0.15, 0.10),
    VGParameters(0.50, -0.75, 1.00),
    VGParameters(0.08, -0.02, 1.50),
)


def deterministic_multistarts(
    previous: VGParameters | None = None,
    bounds: ParameterBounds | None = None,
) -> tuple[VGParameters, ...]:
    """Return fixed admissible starts plus an optional warm start from the previous date."""

    bounds = bounds or ParameterBounds()
    bounds.validate()
    candidates = list(_DEFAULT_STARTS)
    if previous is not None:
        candidates.append(previous)
    output: list[VGParameters] = []
    seen: set[tuple[float, float, float]] = set()
    for candidate in candidates:
        key = tuple(float(value) for value in candidate.as_array())
        if key in seen:
            continue
        if not bounds.contains(candidate):
            raise ValueError(f"multistart outside parameter bounds: {candidate}")
        try:
            validate_vg_parameters(
                candidate.sigma,
                candidate.theta,
                candidate.nu,
                admissibility_buffer=bounds.admissibility_buffer,
            )
        except VGPricingError as exc:
            raise ValueError(f"inadmissible multistart: {candidate}") from exc
        output.append(candidate)
        seen.add(key)
    if not output:
        raise ValueError("at least one admissible multistart is required")
    return tuple(output)


@dataclass(frozen=True)
class CalibrationConfig:
    """Numerical and validation settings for one rolling calibration."""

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
        """Reject settings that cannot support a strict calibration."""

        self.cos_config.validate()
        self.parameter_bounds.validate()
        if self.optimizer_method != "SLSQP":
            raise ValueError("only deterministic SLSQP calibration is supported")
        if self.maximum_iterations < 1:
            raise ValueError("maximum_iterations must be positive")
        for value, name in (
            (self.function_tolerance, "function_tolerance"),
            (self.objective_failure_value, "objective_failure_value"),
            (self.parity_tolerance, "parity_tolerance"),
        ):
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if self.objective_failure_value <= 1.0:
            raise ValueError("objective_failure_value is implausibly small")
        for start in self.multistarts:
            if not self.parameter_bounds.contains(start):
                raise ValueError(f"configured multistart is out of bounds: {start}")
            validate_vg_parameters(
                start.sigma,
                start.theta,
                start.nu,
                admissibility_buffer=self.parameter_bounds.admissibility_buffer,
            )
        if not self.multistarts:
            raise ValueError("at least one multistart is required")


@dataclass(frozen=True)
class ErrorMetrics:
    """Errors with positive signed values denoting model overpricing."""

    date_balanced_lwrmse: float
    pooled_lwrmse: float
    rmse: float
    mae: float
    mean_signed_error: float
    observations: int
    unique_dates: int

    def to_dict(self) -> dict[str, float | int]:
        """Return a serialisable metric mapping."""

        return asdict(self)


@dataclass(frozen=True)
class CalibrationResult:
    """Accepted calibration with diagnostics from every start."""

    parameters: VGParameters
    metrics: ErrorMetrics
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


def _coerce_boolean(series: pd.Series, name: str) -> pd.Series:
    if pd.api.types.is_bool_dtype(series.dtype):
        return series.astype(bool)
    normalised = series.astype(str).str.strip().str.lower()
    mapping = {
        "true": True,
        "false": False,
        "1": True,
        "0": False,
    }
    invalid = ~normalised.isin(mapping)
    if invalid.any():
        examples = sorted(normalised.loc[invalid].unique().tolist())[:5]
        raise StandardVGV2Error(
            f"{name} contains non-boolean values: {examples}"
        )
    return normalised.map(mapping).astype(bool)


def _normalise_option_types(series: pd.Series) -> pd.Series:
    labels = series.astype(str).str.strip().str.upper()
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
        invalid = sorted(labels.loc[normalised.isna()].unique().tolist())
        raise StandardVGV2Error(f"invalid option type labels: {invalid}")
    return normalised


def _normalise_dates(values: Iterable[Any]) -> pd.DatetimeIndex:
    parsed = pd.to_datetime(list(values), errors="coerce")
    if pd.isna(parsed).any():
        raise StandardVGV2Error("date collection contains invalid values")
    return pd.DatetimeIndex(parsed).normalize()


def validate_model_panel(
    frame: pd.DataFrame,
    columns: ValidatedV2Columns | None = None,
) -> pd.DataFrame:
    """Validate the version-2 panel and return a typed copy.

    The function checks the close-price target, the primary eligibility
    conditions, point-in-time rate availability, contract uniqueness, financial
    inputs, and that RV20 is constant within each date. Missing RV20 is allowed
    because those dates are excluded by :func:`eligible_comparison_dates`.
    """

    columns = columns or ValidatedV2Columns()
    missing = sorted(set(columns.required_columns()) - set(frame.columns))
    if missing:
        raise StandardVGV2Error(
            f"validated-v2 panel lacks required columns: {missing}"
        )
    if frame.empty:
        raise StandardVGV2Error("validated-v2 panel is empty")

    panel = frame.copy()
    date_columns = (
        columns.trade_date,
        columns.expiry_date,
        columns.domestic_availability_date,
        columns.foreign_availability_date,
    )
    for name in date_columns:
        panel[name] = pd.to_datetime(panel[name], errors="coerce").dt.normalize()
        if panel[name].isna().any():
            raise StandardVGV2Error(f"invalid or missing dates in {name}")

    numeric_columns = (
        columns.strike,
        columns.market_price,
        columns.close_price,
        columns.settlement_price,
        columns.spot,
        columns.maturity,
        columns.domestic_rate,
        columns.foreign_rate,
        columns.volume,
        columns.open_interest,
        columns.price_lower_bound,
        columns.price_upper_bound,
        columns.lagged_rv20,
    )
    for name in numeric_columns:
        panel[name] = pd.to_numeric(panel[name], errors="coerce")

    required_finite = (
        columns.strike,
        columns.market_price,
        columns.close_price,
        columns.spot,
        columns.maturity,
        columns.domestic_rate,
        columns.foreign_rate,
        columns.volume,
        columns.open_interest,
        columns.price_lower_bound,
        columns.price_upper_bound,
    )
    for name in required_finite:
        if not np.isfinite(panel[name].to_numpy(dtype=float)).all():
            raise StandardVGV2Error(f"non-finite pricing input in {name}")
    for name in (
        columns.strike,
        columns.market_price,
        columns.close_price,
        columns.spot,
        columns.maturity,
    ):
        if not panel[name].gt(0).all():
            raise StandardVGV2Error(f"nonpositive pricing input in {name}")
    for name in (columns.volume, columns.open_interest):
        if not panel[name].ge(0).all():
            raise StandardVGV2Error(f"negative liquidity input in {name}")

    if not np.array_equal(
        panel[columns.market_price].to_numpy(dtype=float),
        panel[columns.close_price].to_numpy(dtype=float),
    ):
        raise StandardVGV2Error("market_price is not exactly close_price")
    _normalise_option_types(panel[columns.option_type])

    eligibility_names = (
        columns.primary_eligible,
        columns.close_within_bounds,
        *columns.eligibility_filters,
    )
    flags = {
        name: _coerce_boolean(panel[name], name) for name in eligibility_names
    }
    for name, values in flags.items():
        panel[name] = values
        if not values.all():
            raise StandardVGV2Error(
                f"canonical panel contains rows failing {name}"
            )
    filter_conjunction = panel[list(columns.eligibility_filters)].all(axis=1)
    if not panel[columns.primary_eligible].equals(filter_conjunction):
        raise StandardVGV2Error(
            "is_primary_eligible differs from its filter conjunction"
        )

    if panel.duplicated(list(columns.economic_key())).any():
        raise StandardVGV2Error("duplicate canonical economic contract keys")
    if panel[columns.source_contract_id].isna().any():
        raise StandardVGV2Error("missing source_contract_id")
    if (
        panel[columns.domestic_availability_date] > panel[columns.trade_date]
    ).any():
        raise StandardVGV2Error("future India rate selected for an option row")
    if (
        panel[columns.foreign_availability_date] > panel[columns.trade_date]
    ).any():
        raise StandardVGV2Error("future US rate selected for an option row")
    if (panel[columns.expiry_date] <= panel[columns.trade_date]).any():
        raise StandardVGV2Error("expiry must be after trade date")
    if (panel[columns.price_lower_bound] > panel[columns.price_upper_bound]).any():
        raise StandardVGV2Error("stored option bounds are inverted")

    state_counts = panel.groupby(columns.trade_date, sort=False)[
        columns.lagged_rv20
    ].nunique(dropna=False)
    if state_counts.gt(1).any():
        dates = state_counts.index[state_counts.gt(1)].strftime("%Y-%m-%d").tolist()
        raise StandardVGV2Error(
            f"lagged RV20 is not constant within date: {dates[:10]}"
        )
    return panel.sort_values(
        [
            columns.trade_date,
            columns.expiry_date,
            columns.option_type,
            columns.strike,
            columns.source_contract_id,
        ],
        kind="mergesort",
    ).reset_index(drop=True)


def load_validated_v2_panel(
    path: str | Path,
    columns: ValidatedV2Columns | None = None,
) -> pd.DataFrame:
    """Load and validate the version-2 option panel."""

    panel_path = Path(path)
    if not panel_path.is_file():
        raise StandardVGV2Error(f"validated-v2 panel not found: {panel_path}")
    frame = pd.read_csv(panel_path, low_memory=False)
    return validate_model_panel(frame, columns)


def eligible_comparison_dates(
    frame: pd.DataFrame,
    columns: ValidatedV2Columns | None = None,
) -> pd.DatetimeIndex:
    """Return ordered dates with a finite, strictly positive lagged RV20.

    Strict positivity keeps the same dates usable by the SDC-VG state
    transformation ``log(lag1_realised_volatility_20d)``.
    """

    columns = columns or ValidatedV2Columns()
    panel = validate_model_panel(frame, columns)
    per_date = panel.groupby(columns.trade_date, sort=True)[
        columns.lagged_rv20
    ].first()
    values = per_date.to_numpy(dtype=float)
    valid = np.isfinite(values) & (values > 0)
    return pd.DatetimeIndex(per_date.index[valid]).sort_values()


def select_training_dates(
    eligible_dates: Iterable[Any],
    test_date: Any,
    window_size: int = 60,
) -> tuple[pd.Timestamp, ...]:
    """Select exactly the preceding eligible unique dates for one test date."""

    if window_size < 1:
        raise ValueError("window_size must be positive")
    dates = _normalise_dates(eligible_dates)
    if dates.duplicated().any():
        raise StandardVGV2Error("eligible comparison dates are not unique")
    if not dates.is_monotonic_increasing:
        raise StandardVGV2Error("eligible comparison dates are not ordered")
    test = pd.Timestamp(test_date).normalize()
    position = int(dates.searchsorted(test, side="left"))
    if position >= len(dates) or dates[position] != test:
        raise StandardVGV2Error("test date is not in the comparison universe")
    if position < window_size:
        raise StandardVGV2Error(
            f"test date has only {position} preceding eligible dates; "
            f"{window_size} required"
        )
    selected = dates[position - window_size : position]
    if len(selected) != window_size or np.any(selected >= test):
        raise StandardVGV2Error("rolling window contains test or future dates")
    return tuple(pd.Timestamp(value) for value in selected)


def first_pilot_test_dates(
    frame: pd.DataFrame,
    year: int = 2024,
    count: int = 3,
    window_size: int = 60,
    columns: ValidatedV2Columns | None = None,
) -> tuple[pd.Timestamp, ...]:
    """Return the first requested calendar-year dates with complete windows."""

    if count < 1:
        raise ValueError("count must be positive")
    columns = columns or ValidatedV2Columns()
    dates = eligible_comparison_dates(frame, columns)
    selected: list[pd.Timestamp] = []
    for candidate in dates[dates.year == year]:
        try:
            select_training_dates(dates, candidate, window_size)
        except StandardVGV2Error:
            continue
        selected.append(pd.Timestamp(candidate))
        if len(selected) == count:
            break
    if len(selected) != count:
        raise StandardVGV2Error(
            f"found only {len(selected)} eligible {year} pilot dates; "
            f"{count} required"
        )
    return tuple(selected)


def _allocate_type_quotas(
    capacities: dict[str, int],
    maximum: int,
) -> dict[str, int]:
    labels = sorted(label for label, count in capacities.items() if count > 0)
    if not labels:
        return {}
    target = min(maximum, sum(capacities.values()))
    quotas = {label: min(capacities[label], target // len(labels)) for label in labels}
    remaining = target - sum(quotas.values())
    while remaining:
        progressed = False
        for label in labels:
            if quotas[label] < capacities[label]:
                quotas[label] += 1
                remaining -= 1
                progressed = True
                if remaining == 0:
                    break
        if not progressed:
            break
    return quotas


def _select_one_option_type(
    frame: pd.DataFrame,
    quota: int,
    columns: ValidatedV2Columns,
) -> pd.DataFrame:
    ordered = frame.sort_values(
        [
            "log_forward_moneyness",
            "raw_liquidity_weight",
            columns.expiry_date,
            columns.strike,
            columns.source_contract_id,
        ],
        ascending=[True, False, True, True, True],
        kind="mergesort",
    ).copy()
    if quota >= len(ordered):
        selected = ordered.copy()
        selected["moneyness_group"] = np.arange(len(selected), dtype=int) + 1
        selected["moneyness_group_count"] = len(selected)
        selected["selection_reason"] = (
            "all_available_contracts_within_option_type"
        )
        return selected

    position = np.arange(len(ordered), dtype=int)
    ordered["_moneyness_group_zero"] = np.floor(
        position * quota / len(ordered)
    ).astype(int)
    chosen: list[pd.DataFrame] = []
    for group_number, group in ordered.groupby(
        "_moneyness_group_zero",
        sort=True,
    ):
        ranked = group.sort_values(
            [
                "raw_liquidity_weight",
                "log_forward_moneyness",
                columns.expiry_date,
                columns.strike,
                columns.source_contract_id,
            ],
            ascending=[False, True, True, True, True],
            kind="mergesort",
        )
        winner = ranked.iloc[[0]].copy()
        winner["moneyness_group"] = int(group_number) + 1
        winner["moneyness_group_count"] = quota
        winner["selection_reason"] = (
            "most_liquid_in_option_type_moneyness_group"
        )
        chosen.append(winner)
    selected = pd.concat(chosen, ignore_index=True)
    if len(selected) != quota:
        raise StandardVGV2Error("moneyness grouping did not fill its quota")
    return selected.drop(columns="_moneyness_group_zero", errors="ignore")


def select_date_balanced_sample(
    frame: pd.DataFrame,
    training_dates: Iterable[Any],
    max_contracts_per_date: int = 10,
    columns: ValidatedV2Columns | None = None,
) -> pd.DataFrame:
    """Select a liquid sample spread across moneyness on every training date."""

    if max_contracts_per_date < 1:
        raise ValueError("max_contracts_per_date must be positive")
    columns = columns or ValidatedV2Columns()
    panel = validate_model_panel(frame, columns)
    dates = _normalise_dates(training_dates)
    if dates.empty or dates.duplicated().any():
        raise StandardVGV2Error("training dates must be nonempty and unique")
    if not dates.is_monotonic_increasing:
        raise StandardVGV2Error("training dates must be ordered")
    available = set(panel[columns.trade_date].unique())
    missing = [date for date in dates if date.to_datetime64() not in available]
    if missing:
        formatted = [date.strftime("%Y-%m-%d") for date in missing]
        raise StandardVGV2Error(f"training dates absent from panel: {formatted}")

    training = panel.loc[panel[columns.trade_date].isin(dates)].copy()
    training_rv20 = training[columns.lagged_rv20].to_numpy(dtype=float)
    if not np.isfinite(training_rv20).all() or np.any(training_rv20 <= 0):
        raise StandardVGV2Error(
            "training dates must all belong to the positive finite RV20 universe"
        )
    training["normalised_option_type"] = _normalise_option_types(
        training[columns.option_type]
    )
    forward = training[columns.spot] * np.exp(
        (
            training[columns.domestic_rate]
            - training[columns.foreign_rate]
        )
        * training[columns.maturity]
    )
    training["log_forward_moneyness"] = np.log(
        training[columns.strike] / forward
    )
    training["raw_liquidity_weight"] = np.log1p(
        training[columns.volume]
    ) + np.log1p(training[columns.open_interest])
    numerical = training[
        ["log_forward_moneyness", "raw_liquidity_weight"]
    ].to_numpy(dtype=float)
    if not np.isfinite(numerical).all():
        raise StandardVGV2Error("sample inputs produce non-finite ranking values")
    if (training["raw_liquidity_weight"] <= 0).any():
        raise StandardVGV2Error("sample contains zero aggregate liquidity weight")

    selected_dates: list[pd.DataFrame] = []
    for trade_date, date_frame in training.groupby(columns.trade_date, sort=True):
        capacities = (
            date_frame["normalised_option_type"].value_counts().astype(int).to_dict()
        )
        quotas = _allocate_type_quotas(capacities, max_contracts_per_date)
        per_type: list[pd.DataFrame] = []
        for option_kind in sorted(quotas):
            type_frame = date_frame.loc[
                date_frame["normalised_option_type"] == option_kind
            ]
            chosen = _select_one_option_type(
                type_frame,
                quotas[option_kind],
                columns,
            )
            chosen["option_type_quota"] = quotas[option_kind]
            chosen["option_type_available_contracts"] = len(type_frame)
            per_type.append(chosen)
        if not per_type:
            raise StandardVGV2Error(
                f"no contracts selected for {pd.Timestamp(trade_date):%Y-%m-%d}"
            )
        date_selected = pd.concat(per_type, ignore_index=True)
        date_selected = date_selected.sort_values(
            [
                "normalised_option_type",
                "moneyness_group",
                "raw_liquidity_weight",
                columns.expiry_date,
                columns.strike,
                columns.source_contract_id,
            ],
            ascending=[True, True, False, True, True, True],
            kind="mergesort",
        ).reset_index(drop=True)
        date_selected["selection_rank_within_date"] = (
            np.arange(len(date_selected), dtype=int) + 1
        )
        date_selected["selection_reason"] = (
            date_selected["selection_reason"]
            + ";option_type="
            + date_selected["normalised_option_type"]
            + ";rank="
            + date_selected["selection_rank_within_date"].astype(str)
        )
        if len(date_selected) > max_contracts_per_date:
            raise StandardVGV2Error("date sample exceeds configured maximum")
        selected_dates.append(date_selected)

    selected = pd.concat(selected_dates, ignore_index=True)
    represented = pd.DatetimeIndex(
        selected[columns.trade_date].drop_duplicates().sort_values()
    )
    if not represented.equals(dates):
        raise StandardVGV2Error("not every training date contributes contracts")
    return add_calibration_weights(selected, dates, columns)


def add_calibration_weights(
    sample: pd.DataFrame,
    training_dates: Iterable[Any] | None = None,
    columns: ValidatedV2Columns | None = None,
) -> pd.DataFrame:
    """Add pooled and equal-date liquidity weights to a selected sample."""

    columns = columns or ValidatedV2Columns()
    required = {
        columns.trade_date,
        columns.volume,
        columns.open_interest,
    }
    missing = sorted(required - set(sample.columns))
    if missing:
        raise StandardVGV2Error(f"weighting sample lacks columns: {missing}")
    weighted = sample.copy()
    weighted[columns.trade_date] = pd.to_datetime(
        weighted[columns.trade_date],
        errors="coerce",
    ).dt.normalize()
    if weighted[columns.trade_date].isna().any() or weighted.empty:
        raise StandardVGV2Error("weighting sample has invalid or no dates")

    volume = pd.to_numeric(weighted[columns.volume], errors="coerce")
    interest = pd.to_numeric(weighted[columns.open_interest], errors="coerce")
    if (
        not np.isfinite(volume.to_numpy(dtype=float)).all()
        or not np.isfinite(interest.to_numpy(dtype=float)).all()
        or (volume < 0).any()
        or (interest < 0).any()
    ):
        raise StandardVGV2Error("invalid volume or open interest")
    expected_raw = np.log1p(volume) + np.log1p(interest)
    if "raw_liquidity_weight" in weighted:
        supplied_raw = pd.to_numeric(
            weighted["raw_liquidity_weight"],
            errors="coerce",
        )
        if not np.allclose(
            supplied_raw.to_numpy(dtype=float),
            expected_raw.to_numpy(dtype=float),
            rtol=1.0e-13,
            atol=1.0e-13,
        ):
            raise StandardVGV2Error(
                "raw liquidity weights differ from log1p(volume)+log1p(OI)"
            )
    weighted["raw_liquidity_weight"] = expected_raw
    raw = weighted["raw_liquidity_weight"]
    if not np.isfinite(raw.to_numpy(dtype=float)).all() or (raw <= 0).any():
        raise StandardVGV2Error("raw liquidity weights must be finite and positive")
    weighted["raw_liquidity_weight"] = raw

    observed_dates = pd.DatetimeIndex(
        weighted[columns.trade_date].drop_duplicates().sort_values()
    )
    if training_dates is None:
        dates = observed_dates
    else:
        dates = _normalise_dates(training_dates)
        if dates.empty or dates.duplicated().any():
            raise StandardVGV2Error("training dates must be nonempty and unique")
        if not dates.is_monotonic_increasing:
            raise StandardVGV2Error("training dates must be ordered")
        if not observed_dates.equals(dates):
            raise StandardVGV2Error(
                "weighted sample does not represent exactly the training dates"
            )

    date_totals = weighted.groupby(columns.trade_date, sort=False)[
        "raw_liquidity_weight"
    ].transform("sum")
    if not np.isfinite(date_totals.to_numpy(dtype=float)).all() or (
        date_totals <= 0
    ).any():
        raise StandardVGV2Error("invalid within-date liquidity total")
    weighted["within_date_liquidity_weight"] = (
        weighted["raw_liquidity_weight"] / date_totals
    )
    weighted["date_balanced_weight"] = (
        weighted["within_date_liquidity_weight"] / len(dates)
    )
    weighted["pooled_liquidity_weight"] = (
        weighted["raw_liquidity_weight"]
        / weighted["raw_liquidity_weight"].sum()
    )

    per_date = weighted.groupby(columns.trade_date, sort=False)[
        "within_date_liquidity_weight"
    ].sum()
    if not np.allclose(per_date.to_numpy(), 1.0, rtol=0.0, atol=1.0e-12):
        raise StandardVGV2Error("within-date weights do not sum to one")
    date_balanced_totals = weighted.groupby(columns.trade_date, sort=False)[
        "date_balanced_weight"
    ].sum()
    if not np.allclose(
        date_balanced_totals.to_numpy(),
        1.0 / len(dates),
        rtol=0.0,
        atol=1.0e-12,
    ):
        raise StandardVGV2Error("training dates do not have equal total weight")
    if not math.isclose(
        float(weighted["date_balanced_weight"].sum()),
        1.0,
        rel_tol=0.0,
        abs_tol=1.0e-12,
    ):
        raise StandardVGV2Error("date-balanced weights do not sum to one")
    return weighted


def calculate_error_metrics(
    frame: pd.DataFrame,
    model_price_column: str = "model_price",
    columns: ValidatedV2Columns | None = None,
) -> ErrorMetrics:
    """Compute date-balanced, pooled-liquidity and unweighted errors.

    Signed errors are ``model_price - market_price``: positive means the model
    overprices and negative means it underprices.
    """

    columns = columns or ValidatedV2Columns()
    required = {
        columns.trade_date,
        columns.market_price,
        model_price_column,
        "raw_liquidity_weight",
        "within_date_liquidity_weight",
        "date_balanced_weight",
        "pooled_liquidity_weight",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise StandardVGV2Error(f"metric frame lacks columns: {missing}")
    if frame.empty:
        raise StandardVGV2Error("cannot calculate metrics on an empty frame")
    market = pd.to_numeric(frame[columns.market_price], errors="coerce").to_numpy(
        dtype=float
    )
    model = pd.to_numeric(frame[model_price_column], errors="coerce").to_numpy(
        dtype=float
    )
    date_weight = frame["date_balanced_weight"].to_numpy(dtype=float)
    pooled_weight = frame["pooled_liquidity_weight"].to_numpy(dtype=float)
    arrays = np.column_stack((market, model, date_weight, pooled_weight))
    if not np.isfinite(arrays).all():
        raise StandardVGV2Error("metrics contain non-finite values or weights")
    if (date_weight < 0).any() or (pooled_weight < 0).any():
        raise StandardVGV2Error("metrics contain negative weights")
    if not math.isclose(date_weight.sum(), 1.0, rel_tol=0.0, abs_tol=1.0e-10):
        raise StandardVGV2Error("date-balanced metric weights do not sum to one")
    if not math.isclose(pooled_weight.sum(), 1.0, rel_tol=0.0, abs_tol=1.0e-10):
        raise StandardVGV2Error("pooled metric weights do not sum to one")
    errors = model - market
    return ErrorMetrics(
        date_balanced_lwrmse=float(np.sqrt(np.dot(date_weight, errors**2))),
        pooled_lwrmse=float(np.sqrt(np.dot(pooled_weight, errors**2))),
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
    config: CalibrationConfig,
    columns: ValidatedV2Columns,
    *,
    return_diagnostics: bool = False,
) -> Any:
    return cos_vg_prices(
        sample[columns.spot].to_numpy(dtype=float),
        sample[columns.strike].to_numpy(dtype=float),
        sample[columns.maturity].to_numpy(dtype=float),
        sample[columns.domestic_rate].to_numpy(dtype=float),
        sample[columns.foreign_rate].to_numpy(dtype=float),
        sample[columns.option_type].to_numpy(),
        parameters.sigma,
        parameters.theta,
        parameters.nu,
        config=config.cos_config,
        return_diagnostics=return_diagnostics,
    )


def price_standard_vg_v2(
    frame: pd.DataFrame,
    parameters: VGParameters,
    cos_config: COSConfig | None = None,
    columns: ValidatedV2Columns | None = None,
) -> pd.DataFrame:
    """Price a contract frame and append model errors.

    Only the pricing fields are validated here; full panel validation is done
    by :func:`validate_model_panel`. The COS pricer checks parameter
    admissibility, input validity and option bounds.
    """

    columns = columns or ValidatedV2Columns()
    cos_config = cos_config or COSConfig()
    required = {
        columns.market_price,
        columns.spot,
        columns.strike,
        columns.maturity,
        columns.domestic_rate,
        columns.foreign_rate,
        columns.option_type,
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise StandardVGV2Error(f"pricing frame lacks columns: {missing}")
    priced = frame.copy()
    model_prices = np.asarray(
        cos_vg_prices(
            priced[columns.spot].to_numpy(dtype=float),
            priced[columns.strike].to_numpy(dtype=float),
            priced[columns.maturity].to_numpy(dtype=float),
            priced[columns.domestic_rate].to_numpy(dtype=float),
            priced[columns.foreign_rate].to_numpy(dtype=float),
            priced[columns.option_type].to_numpy(),
            parameters.sigma,
            parameters.theta,
            parameters.nu,
            config=cos_config,
        ),
        dtype=float,
    )
    market_prices = pd.to_numeric(
        priced[columns.market_price],
        errors="coerce",
    ).to_numpy(dtype=float)
    if (
        model_prices.shape != (len(priced),)
        or not np.isfinite(model_prices).all()
        or not np.isfinite(market_prices).all()
    ):
        raise StandardVGV2Error("pricing produced non-finite values")
    priced["model_price"] = model_prices
    priced["pricing_error"] = model_prices - market_prices
    spot = priced[columns.spot].to_numpy(dtype=float)
    strike = priced[columns.strike].to_numpy(dtype=float)
    maturity = priced[columns.maturity].to_numpy(dtype=float)
    domestic = priced[columns.domestic_rate].to_numpy(dtype=float)
    foreign = priced[columns.foreign_rate].to_numpy(dtype=float)
    kinds = _normalise_option_types(priced[columns.option_type]).to_numpy()
    discounted_spot = spot * np.exp(-foreign * maturity)
    discounted_strike = strike * np.exp(-domestic * maturity)
    parity = discounted_spot - discounted_strike
    priced["model_price_lower_bound"] = np.where(
        kinds == "call",
        np.maximum(parity, 0.0),
        np.maximum(-parity, 0.0),
    )
    priced["model_price_upper_bound"] = np.where(
        kinds == "call",
        discounted_spot,
        discounted_strike,
    )
    priced["model_bound_violation"] = np.maximum.reduce(
        [
            priced["model_price_lower_bound"].to_numpy() - model_prices,
            model_prices - priced["model_price_upper_bound"].to_numpy(),
            np.zeros(len(priced)),
        ]
    )
    return priced


def _maximum_bound_violation(
    sample: pd.DataFrame,
    prices: np.ndarray,
    columns: ValidatedV2Columns,
) -> float:
    spot = sample[columns.spot].to_numpy(dtype=float)
    strike = sample[columns.strike].to_numpy(dtype=float)
    maturity = sample[columns.maturity].to_numpy(dtype=float)
    domestic = sample[columns.domestic_rate].to_numpy(dtype=float)
    foreign = sample[columns.foreign_rate].to_numpy(dtype=float)
    kinds = _normalise_option_types(sample[columns.option_type]).to_numpy()
    discounted_spot = spot * np.exp(-foreign * maturity)
    discounted_strike = strike * np.exp(-domestic * maturity)
    parity = discounted_spot - discounted_strike
    lower = np.where(
        kinds == "call",
        np.maximum(parity, 0.0),
        np.maximum(-parity, 0.0),
    )
    upper = np.where(kinds == "call", discounted_spot, discounted_strike)
    return float(
        max(
            np.max(lower - prices, initial=-np.inf),
            np.max(prices - upper, initial=-np.inf),
            0.0,
        )
    )


def _maximum_parity_residual(
    sample: pd.DataFrame,
    parameters: VGParameters,
    config: CalibrationConfig,
    columns: ValidatedV2Columns,
) -> float:
    market_arguments = (
        sample[columns.spot].to_numpy(dtype=float),
        sample[columns.strike].to_numpy(dtype=float),
        sample[columns.maturity].to_numpy(dtype=float),
        sample[columns.domestic_rate].to_numpy(dtype=float),
        sample[columns.foreign_rate].to_numpy(dtype=float),
    )
    calls = np.asarray(
        cos_vg_prices(
            *market_arguments,
            np.repeat("call", len(sample)),
            parameters.sigma,
            parameters.theta,
            parameters.nu,
            config=config.cos_config,
        ),
        dtype=float,
    )
    puts = np.asarray(
        cos_vg_prices(
            *market_arguments,
            np.repeat("put", len(sample)),
            parameters.sigma,
            parameters.theta,
            parameters.nu,
            config=config.cos_config,
        ),
        dtype=float,
    )
    spot, strike, maturity, domestic, foreign = market_arguments
    parity = spot * np.exp(-foreign * maturity) - strike * np.exp(
        -domestic * maturity
    )
    return float(np.max(np.abs(calls - puts - parity), initial=0.0))


def _post_validate_candidate(
    sample: pd.DataFrame,
    parameters: VGParameters,
    config: CalibrationConfig,
    columns: ValidatedV2Columns,
) -> tuple[
    pd.DataFrame,
    ErrorMetrics,
    COSPricingDiagnostics,
    float,
    float,
]:
    bounds = config.parameter_bounds
    if not bounds.contains(parameters):
        raise StandardVGV2Error("candidate parameters are outside box bounds")
    validate_vg_parameters(
        parameters.sigma,
        parameters.theta,
        parameters.nu,
        admissibility_buffer=bounds.admissibility_buffer,
    )
    price_output, pricing_diagnostics = _price_sample(
        sample,
        parameters,
        config,
        columns,
        return_diagnostics=True,
    )
    prices = np.asarray(price_output, dtype=float)
    if prices.shape != (len(sample),) or not np.isfinite(prices).all():
        raise StandardVGV2Error("candidate produced invalid fitted prices")
    fitted = sample.copy()
    fitted["model_price"] = prices
    fitted["pricing_error"] = (
        fitted["model_price"] - fitted[columns.market_price]
    )
    metrics = calculate_error_metrics(fitted, columns=columns)
    bound_violation = _maximum_bound_violation(fitted, prices, columns)
    if bound_violation > config.cos_config.bound_tolerance:
        raise StandardVGV2Error(
            f"candidate option-bound violation is {bound_violation:.16g}"
        )
    parity_residual = _maximum_parity_residual(
        fitted,
        parameters,
        config,
        columns,
    )
    if parity_residual > config.parity_tolerance:
        raise StandardVGV2Error(
            f"candidate put-call parity residual is {parity_residual:.16g}"
        )
    return (
        fitted,
        metrics,
        pricing_diagnostics,
        bound_violation,
        parity_residual,
    )


def calibrate_standard_vg_v2(
    sample: pd.DataFrame,
    config: CalibrationConfig | None = None,
    previous: VGParameters | None = None,
    columns: ValidatedV2Columns | None = None,
) -> CalibrationResult:
    """Calibrate Standard VG by multistart optimisation.

    Invalid or inadmissible objective evaluations return a fixed penalty so the
    optimiser can continue, but they are never accepted. A candidate is
    accepted only when SLSQP reports success and the post-fit checks confirm
    finite prices, admissibility, bounds and put-call parity.
    """

    config = config or CalibrationConfig()
    columns = columns or ValidatedV2Columns()
    config.validate()
    if not config.pricing_configuration_validated:
        raise StandardVGV2Error(
            "COS production configuration has not been marked validated"
        )
    required = {
        columns.trade_date,
        columns.market_price,
        columns.spot,
        columns.strike,
        columns.maturity,
        columns.domestic_rate,
        columns.foreign_rate,
        columns.option_type,
        "date_balanced_weight",
        "pooled_liquidity_weight",
        "raw_liquidity_weight",
        "within_date_liquidity_weight",
    }
    missing = sorted(required - set(sample.columns))
    if missing:
        raise StandardVGV2Error(f"calibration sample lacks columns: {missing}")
    calibration_sample = add_calibration_weights(
        sample,
        columns=columns,
    )
    if calibration_sample[columns.trade_date].nunique() != 60:
        raise StandardVGV2Error(
            "Standard VG v2 calibration requires exactly 60 training dates"
        )

    bounds = config.parameter_bounds
    starts = list(config.multistarts)
    if previous is not None:
        if not bounds.contains(previous):
            raise StandardVGV2Error("previous warm start is outside bounds")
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
    weights = calibration_sample["date_balanced_weight"].to_numpy(dtype=float)
    market = calibration_sample[columns.market_price].to_numpy(dtype=float)
    diagnostics_rows: list[dict[str, Any]] = []
    accepted: list[dict[str, Any]] = []
    total_start_time = time.perf_counter()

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
                    raise VGPricingError("objective parameters outside bounds")
                margin = validate_vg_parameters(
                    parameters.sigma,
                    parameters.theta,
                    parameters.nu,
                    admissibility_buffer=bounds.admissibility_buffer,
                )
                if margin <= bounds.admissibility_buffer:
                    raise VGPricingError("objective parameters are inadmissible")
                prices = np.asarray(
                    _price_sample(
                        calibration_sample,
                        parameters,
                        config,
                        columns,
                    ),
                    dtype=float,
                )
                if prices.shape != market.shape or not np.isfinite(prices).all():
                    raise VGPricingError("objective produced non-finite prices")
                value = float(np.sqrt(np.dot(weights, (prices - market) ** 2)))
                if not math.isfinite(value):
                    raise VGPricingError("objective value is non-finite")
                return value
            except (VGPricingError, StandardVGV2Error, ValueError) as exc:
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
        optimiser_exception = ""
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
            final_parameters = VGParameters.from_array(result.x)
            optimiser_success = bool(result.success)
            optimiser_message = str(result.message)
            reported_objective = float(result.fun)
            iterations = int(getattr(result, "nit", 0))
            function_evaluations = int(getattr(result, "nfev", evaluation_count))
        except Exception as exc:  # SciPy may raise numerical errors from the callback
            optimiser_exception = f"{type(exc).__name__}: {exc}"
            final_parameters = start
            optimiser_success = False
            optimiser_message = optimiser_exception
            reported_objective = float("nan")
            iterations = 0
            function_evaluations = evaluation_count
        start_runtime = time.perf_counter() - start_time

        accepted_candidate = False
        validation_failure = ""
        fitted: pd.DataFrame | None = None
        metrics: ErrorMetrics | None = None
        pricing_diagnostics: COSPricingDiagnostics | None = None
        bound_violation = float("nan")
        parity_residual = float("nan")
        margin = vg_admissibility_margin(*final_parameters.as_array())
        boundary_flags = bounds.boundary_flags(final_parameters)
        if optimiser_success and math.isfinite(reported_objective):
            try:
                (
                    fitted,
                    metrics,
                    pricing_diagnostics,
                    bound_violation,
                    parity_residual,
                ) = _post_validate_candidate(
                    calibration_sample,
                    final_parameters,
                    config,
                    columns,
                )
                if reported_objective >= config.objective_failure_value:
                    raise StandardVGV2Error(
                        "optimizer stopped at the objective failure value"
                    )
                objective_difference = abs(
                    reported_objective - metrics.date_balanced_lwrmse
                )
                objective_tolerance = max(
                    10.0 * config.function_tolerance,
                    1.0e-9
                    * max(1.0, metrics.date_balanced_lwrmse),
                )
                if objective_difference > objective_tolerance:
                    raise StandardVGV2Error(
                        "optimizer and independently recomputed objectives "
                        f"differ by {objective_difference:.16g}"
                    )
                accepted_candidate = True
            except (VGPricingError, StandardVGV2Error, ValueError) as exc:
                validation_failure = str(exc)
        elif optimiser_exception:
            validation_failure = optimiser_exception
        else:
            validation_failure = (
                "optimizer did not report success with a finite objective"
            )

        row: dict[str, Any] = {
            "start_index": start_index,
            "start_sigma": start.sigma,
            "start_theta": start.theta,
            "start_nu": start.nu,
            "final_sigma": final_parameters.sigma,
            "final_theta": final_parameters.theta,
            "final_nu": final_parameters.nu,
            "reported_objective": reported_objective,
            "validated_objective": (
                metrics.date_balanced_lwrmse if metrics is not None else np.nan
            ),
            "optimizer_success": optimiser_success,
            "accepted": accepted_candidate,
            "optimizer_message": optimiser_message,
            "iterations": iterations,
            "function_evaluations": function_evaluations,
            "objective_evaluations": evaluation_count,
            "failed_objective_evaluations": failed_evaluations,
            "last_objective_failure": last_failure,
            "validation_failure": validation_failure,
            "runtime_seconds": start_runtime,
            "admissibility_margin": margin,
            "maximum_bound_violation": bound_violation,
            "maximum_parity_residual": parity_residual,
            **boundary_flags,
        }
        diagnostics_rows.append(row)
        if accepted_candidate:
            accepted.append(
                {
                    "start_index": start_index,
                    "parameters": final_parameters,
                    "fitted": fitted,
                    "metrics": metrics,
                    "pricing_diagnostics": pricing_diagnostics,
                    "bound_violation": bound_violation,
                    "parity_residual": parity_residual,
                    "message": optimiser_message,
                    "iterations": iterations,
                    "function_evaluations": function_evaluations,
                }
            )

    diagnostics = pd.DataFrame(diagnostics_rows)
    if not accepted:
        raise VGCalibrationError(
            "no multistart candidate passed every success criterion",
            diagnostics,
        )
    chosen = min(
        accepted,
        key=lambda item: (
            item["metrics"].date_balanced_lwrmse,
            item["start_index"],
        ),
    )
    diagnostics["chosen"] = diagnostics["start_index"].eq(chosen["start_index"])
    runtime = time.perf_counter() - total_start_time
    parameters = chosen["parameters"]
    return CalibrationResult(
        parameters=parameters,
        metrics=chosen["metrics"],
        fitted_sample=chosen["fitted"],
        multistart_diagnostics=diagnostics,
        selected_start_index=int(chosen["start_index"]),
        optimiser_message=str(chosen["message"]),
        iterations=int(chosen["iterations"]),
        function_evaluations=int(chosen["function_evaluations"]),
        runtime_seconds=float(runtime),
        admissibility_margin=vg_admissibility_margin(
            *parameters.as_array()
        ),
        parameter_boundary_flags=bounds.boundary_flags(parameters),
        maximum_bound_violation=float(chosen["bound_violation"]),
        maximum_parity_residual=float(chosen["parity_residual"]),
        pricing_diagnostics=chosen["pricing_diagnostics"],
    )
