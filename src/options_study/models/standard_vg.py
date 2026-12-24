"""Standard Variance Gamma benchmark for USD/INR options.

The module prepares the data, calibrates one daily Standard VG parameter
set, prices a test date, and runs the rolling out-of-sample loop.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import warnings

import numpy as np
import pandas as pd

try:
    from scipy.optimize import minimize
except ImportError:
    minimize = None


MODEL_NAME = "Standard VG"
LARGE_PENALTY = 1.0e10


@dataclass(frozen=True)
class ColumnConfig:
    """Column names used by the Standard VG workflow."""

    trade_date: str = "trade_date"
    expiry_date: str = "expiry_date"
    option_type: str = "option_type"
    strike: str = "strike"
    spot: str = "spot_usdinr"
    maturity: str = "years_to_expiry"
    market_price: str = "settlement_price"
    domestic_rate: str = "india_rate"
    foreign_rate: str = "us_rate"
    volume: str = "volume"
    open_interest: str = "open_interest"


@dataclass(frozen=True)
class VGConfig:
    """Numerical and optimizer settings for the Standard VG benchmark."""

    sigma_bounds: tuple[float, float] = (0.001, 2.0)
    theta_bounds: tuple[float, float] = (-2.0, 2.0)
    nu_bounds: tuple[float, float] = (0.001, 5.0)
    quadrature_points: int = 64
    integration_lower_bound: float = 1.0e-8
    integration_upper_bound: float = 100.0
    # Legacy fields kept so older notebooks that set them do not break.
    integration_limit: int = 100
    integration_eps: float = 1.0e-6
    maxiter: int = 200
    calibration_sample_size: int = 1000


def _unique_columns(column_names: list[str]) -> list[str]:
    """Return column names without duplicates while preserving order."""

    seen: set[str] = set()
    unique: list[str] = []
    for column_name in column_names:
        if column_name not in seen:
            seen.add(column_name)
            unique.append(column_name)
    return unique


def _required_columns(columns: ColumnConfig) -> list[str]:
    """List all input columns required by this workflow."""

    return _unique_columns(
        [
            columns.trade_date,
            columns.expiry_date,
            columns.option_type,
            columns.strike,
            columns.spot,
            columns.maturity,
            columns.market_price,
            columns.domestic_rate,
            columns.foreign_rate,
            columns.volume,
            columns.open_interest,
        ]
    )


def _numeric_columns(columns: ColumnConfig) -> list[str]:
    """List input columns that should be numeric."""

    return _unique_columns(
        [
            columns.strike,
            columns.spot,
            columns.maturity,
            columns.market_price,
            columns.domestic_rate,
            columns.foreign_rate,
            columns.volume,
            columns.open_interest,
        ]
    )


def _check_required_columns(df: pd.DataFrame, columns: ColumnConfig) -> None:
    """Raise a clear error if a required input column is missing."""

    missing_columns = [
        column_name
        for column_name in _required_columns(columns)
        if column_name not in df.columns
    ]
    if missing_columns:
        raise ValueError(
            "Missing required VG columns: " + ", ".join(missing_columns)
        )


def prepare_vg_data(
    df: pd.DataFrame,
    columns: ColumnConfig | None = None,
) -> pd.DataFrame:
    """Clean an option dataframe for Standard VG calibration and pricing."""

    columns = columns or ColumnConfig()
    _check_required_columns(df, columns)

    data = df.copy()

    # Parse dates and numeric fields before removing unusable rows.
    data[columns.trade_date] = pd.to_datetime(
        data[columns.trade_date],
        errors="coerce",
    )
    data[columns.expiry_date] = pd.to_datetime(
        data[columns.expiry_date],
        errors="coerce",
    )
    for column_name in _numeric_columns(columns):
        data[column_name] = pd.to_numeric(data[column_name], errors="coerce")

    data = data.dropna(subset=_required_columns(columns)).copy()

    # Keep only economically meaningful option observations.
    data = data[
        (data[columns.market_price] > 0.0)
        & (data[columns.spot] > 0.0)
        & (data[columns.strike] > 0.0)
        & (data[columns.maturity] > 0.0)
    ].copy()

    # Liquidity weights follow the study's empirical design.
    with np.errstate(invalid="ignore", divide="ignore"):
        liquidity_weight = (
            np.log1p(data[columns.volume].to_numpy(dtype=float))
            + np.log1p(data[columns.open_interest].to_numpy(dtype=float))
        )
    liquidity_weight = np.where(
        np.isfinite(liquidity_weight) & (liquidity_weight > 0.0),
        liquidity_weight,
        1.0,
    )
    data["liquidity_weight"] = liquidity_weight

    return data.sort_values(columns.trade_date).reset_index(drop=True)


def _as_float(value: Any) -> float:
    """Convert scalar-like values to float, returning nan if conversion fails."""

    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def _option_kind(option_type: Any) -> str | None:
    """Normalize common call/put labels used in option datasets."""

    label = str(option_type).strip().upper()
    if label in {"C", "CALL", "CE"}:
        return "call"
    if label in {"P", "PUT", "PE"}:
        return "put"
    return None


def _vg_omega(sigma: float, theta: float, nu: float) -> float:
    """Risk-neutral martingale correction for the VG log-price process."""

    inside_log = 1.0 - theta * nu - 0.5 * sigma * sigma * nu
    if not np.isfinite(inside_log) or inside_log <= 0.0 or nu <= 0.0:
        return float("nan")
    return float(np.log(inside_log) / nu)


def _valid_vg_parameters(sigma: float, theta: float, nu: float) -> bool:
    """Check parameter finiteness, positivity, and martingale validity."""

    parameter_values = np.array([sigma, theta, nu], dtype=float)
    return bool(
        np.all(np.isfinite(parameter_values))
        and sigma > 0.0
        and nu > 0.0
        and np.isfinite(_vg_omega(sigma, theta, nu))
    )


def vg_log_char_func(
    u: complex,
    S: float,
    T: float,
    rd: float,
    rf: float,
    sigma: float,
    theta: float,
    nu: float,
) -> complex:
    """Risk-neutral VG characteristic function for the FX log spot price."""

    inputs = np.array([S, T, rd, rf, sigma, theta, nu], dtype=float)
    if (
        not np.all(np.isfinite(inputs))
        or S <= 0.0
        or T <= 0.0
        or not _valid_vg_parameters(sigma, theta, nu)
    ):
        return complex(np.nan, np.nan)

    omega = _vg_omega(sigma, theta, nu)
    u_complex = complex(u)

    # Under the domestic risk-neutral measure:
    # log(S_T) = log(S) + (rd - rf + omega)T + theta G_T + sigma W(G_T).
    drift = np.log(S) + (rd - rf + omega) * T
    vg_base = (
        1.0
        - 1j * theta * nu * u_complex
        + 0.5 * sigma * sigma * nu * u_complex * u_complex
    )
    if abs(vg_base) == 0.0:
        return complex(np.nan, np.nan)

    value = np.exp(1j * u_complex * drift) * np.power(vg_base, -T / nu)
    if not np.isfinite(value.real) or not np.isfinite(value.imag):
        return complex(np.nan, np.nan)
    return complex(value)


def _is_finite_complex(value: complex) -> bool:
    """Return True if both real and imaginary parts are finite."""

    return bool(np.isfinite(value.real) and np.isfinite(value.imag))


def _gauss_legendre_nodes_weights(config: VGConfig) -> tuple[np.ndarray, np.ndarray]:
    """Return fixed Gauss-Legendre nodes and weights for the VG integrals."""

    try:
        point_count = int(config.quadrature_points)
        lower_bound = float(config.integration_lower_bound)
        upper_bound = float(config.integration_upper_bound)
    except (TypeError, ValueError) as error:
        raise ValueError("Invalid Gauss-Legendre quadrature settings.") from error

    if point_count <= 0:
        raise ValueError("quadrature_points must be positive.")
    if (
        not np.isfinite([lower_bound, upper_bound]).all()
        or upper_bound <= lower_bound
    ):
        raise ValueError(
            "integration_upper_bound must be greater than integration_lower_bound."
        )

    # Fixed Gauss-Legendre quadrature uses a fixed integration grid instead of
    # adaptive scipy quad. This is faster during calibration because the
    # optimizer prices many options repeatedly.
    raw_nodes, raw_weights = np.polynomial.legendre.leggauss(point_count)

    nodes = 0.5 * (upper_bound - lower_bound) * raw_nodes + 0.5 * (
        upper_bound + lower_bound
    )
    weights = 0.5 * (upper_bound - lower_bound) * raw_weights
    return nodes.astype(float), weights.astype(float)


def vg_call_price(
    S: float,
    K: float,
    T: float,
    rd: float,
    rf: float,
    sigma: float,
    theta: float,
    nu: float,
    config: VGConfig | None = None,
) -> float:
    """Price an FX call option with the Standard VG characteristic function."""

    config = config or VGConfig()
    inputs = np.array([S, K, T, rd, rf, sigma, theta, nu], dtype=float)
    if (
        not np.all(np.isfinite(inputs))
        or S <= 0.0
        or K <= 0.0
        or T <= 0.0
        or not _valid_vg_parameters(sigma, theta, nu)
    ):
        return float("nan")

    log_strike = float(np.log(K))
    phi_minus_i = vg_log_char_func(-1j, S, T, rd, rf, sigma, theta, nu)
    if not _is_finite_complex(phi_minus_i) or abs(phi_minus_i) <= 1.0e-14:
        return float("nan")

    try:
        nodes, weights = _gauss_legendre_nodes_weights(config)
    except ValueError:
        return float("nan")

    def p1_integrand(u_value: float) -> float:
        u_complex = complex(u_value)
        numerator = np.exp(-1j * u_complex * log_strike) * vg_log_char_func(
            u_complex - 1j,
            S,
            T,
            rd,
            rf,
            sigma,
            theta,
            nu,
        )
        denominator = 1j * u_complex * phi_minus_i
        value = numerator / denominator
        return float(np.real(value))

    def p2_integrand(u_value: float) -> float:
        u_complex = complex(u_value)
        numerator = np.exp(-1j * u_complex * log_strike) * vg_log_char_func(
            u_complex,
            S,
            T,
            rd,
            rf,
            sigma,
            theta,
            nu,
        )
        denominator = 1j * u_complex
        value = numerator / denominator
        return float(np.real(value))

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            p1_values = np.array([p1_integrand(node) for node in nodes])
            p2_values = np.array([p2_integrand(node) for node in nodes])
    except (FloatingPointError, OverflowError, ValueError, ZeroDivisionError):
        return float("nan")

    if not np.all(np.isfinite(p1_values)) or not np.all(np.isfinite(p2_values)):
        return float("nan")

    p1_integral = float(np.sum(weights * p1_values))
    p2_integral = float(np.sum(weights * p2_values))
    if not np.isfinite(p1_integral) or not np.isfinite(p2_integral):
        return float("nan")

    p1 = 0.5 + p1_integral / np.pi
    p2 = 0.5 + p2_integral / np.pi
    call_price = S * np.exp(-rf * T) * p1 - K * np.exp(-rd * T) * p2

    if not np.isfinite(call_price):
        return float("nan")
    return float(max(call_price, 0.0))


def vg_option_price(
    S: float,
    K: float,
    T: float,
    rd: float,
    rf: float,
    option_type: Any,
    sigma: float,
    theta: float,
    nu: float,
    config: VGConfig | None = None,
) -> float:
    """Price a call or put option under Standard VG."""

    option_kind = _option_kind(option_type)
    if option_kind is None:
        return float("nan")

    call_price = vg_call_price(S, K, T, rd, rf, sigma, theta, nu, config)
    if not np.isfinite(call_price):
        return float("nan")

    if option_kind == "call":
        return call_price

    put_price = call_price - S * np.exp(-rf * T) + K * np.exp(-rd * T)
    if not np.isfinite(put_price):
        return float("nan")
    return float(max(put_price, 0.0))


def price_vg_dataframe(
    df: pd.DataFrame,
    params: dict[str, Any],
    columns: ColumnConfig | None = None,
    config: VGConfig | None = None,
) -> pd.DataFrame:
    """Return a copy of ``df`` with Standard VG prices and pricing errors."""

    columns = columns or ColumnConfig()
    config = config or VGConfig()
    _check_required_columns(df, columns)

    data = df.copy()
    sigma = _as_float(params.get("sigma"))
    theta = _as_float(params.get("theta"))
    nu = _as_float(params.get("nu"))

    model_prices: list[float] = []
    for _, row in data.iterrows():
        model_prices.append(
            vg_option_price(
                S=_as_float(row[columns.spot]),
                K=_as_float(row[columns.strike]),
                T=_as_float(row[columns.maturity]),
                rd=_as_float(row[columns.domestic_rate]),
                rf=_as_float(row[columns.foreign_rate]),
                option_type=row[columns.option_type],
                sigma=sigma,
                theta=theta,
                nu=nu,
                config=config,
            )
        )

    data["model_price"] = model_prices
    market_prices = pd.to_numeric(data[columns.market_price], errors="coerce")
    data["pricing_error"] = market_prices - data["model_price"]
    data["absolute_error"] = data["pricing_error"].abs()
    data["squared_error"] = data["pricing_error"] ** 2
    data["model_name"] = MODEL_NAME
    return data


def liquidity_weighted_rmse(
    market_prices: Any,
    model_prices: Any,
    weights: Any,
) -> float:
    """Compute sqrt(sum(weights * error^2) / sum(weights))."""

    market_array = np.asarray(market_prices, dtype=float)
    model_array = np.asarray(model_prices, dtype=float)
    weight_array = np.asarray(weights, dtype=float)

    valid_mask = (
        np.isfinite(market_array)
        & np.isfinite(model_array)
        & np.isfinite(weight_array)
        & (weight_array > 0.0)
    )
    if not np.any(valid_mask):
        return float("nan")

    valid_weights = weight_array[valid_mask]
    weight_sum = float(np.sum(valid_weights))
    if weight_sum <= 0.0 or not np.isfinite(weight_sum):
        return float("nan")

    errors = market_array[valid_mask] - model_array[valid_mask]
    weighted_mse = float(np.sum(valid_weights * errors * errors) / weight_sum)
    if not np.isfinite(weighted_mse):
        return float("nan")
    return float(np.sqrt(weighted_mse))


def _default_initial_guess(config: VGConfig) -> np.ndarray:
    """Choose a simple valid starting point inside the configured bounds."""

    bounds = [config.sigma_bounds, config.theta_bounds, config.nu_bounds]
    candidates = [
        np.array([0.2, 0.0, 0.2], dtype=float),
        np.array(
            [
                np.mean(config.sigma_bounds),
                np.mean(config.theta_bounds),
                np.mean(config.nu_bounds),
            ],
            dtype=float,
        ),
        np.array(
            [
                config.sigma_bounds[0],
                0.0,
                config.nu_bounds[0],
            ],
            dtype=float,
        ),
    ]

    for candidate in candidates:
        clipped = np.array(
            [
                np.clip(candidate[index], lower, upper)
                for index, (lower, upper) in enumerate(bounds)
            ],
            dtype=float,
        )
        if _valid_vg_parameters(clipped[0], clipped[1], clipped[2]):
            return clipped

    fallback = np.array(
        [
            np.clip(candidates[0][index], lower, upper)
            for index, (lower, upper) in enumerate(bounds)
        ],
        dtype=float,
    )
    return fallback


def _coerce_initial_guess(
    initial_guess: tuple[float, float, float] | list[float] | np.ndarray | None,
    config: VGConfig,
) -> np.ndarray:
    """Validate and clip an optional optimizer starting point."""

    if initial_guess is None:
        return _default_initial_guess(config)

    try:
        initial_guess_length = len(initial_guess)
    except TypeError:
        return _default_initial_guess(config)

    if initial_guess_length != 3:
        return _default_initial_guess(config)

    candidate = np.asarray(initial_guess, dtype=float)
    if not np.all(np.isfinite(candidate)):
        return _default_initial_guess(config)

    bounds = [config.sigma_bounds, config.theta_bounds, config.nu_bounds]
    clipped = np.array(
        [
            np.clip(candidate[index], lower, upper)
            for index, (lower, upper) in enumerate(bounds)
        ],
        dtype=float,
    )
    if not _valid_vg_parameters(clipped[0], clipped[1], clipped[2]):
        return _default_initial_guess(config)
    return clipped


def _model_prices_for_calibration(
    data: pd.DataFrame,
    sigma: float,
    theta: float,
    nu: float,
    columns: ColumnConfig,
    config: VGConfig,
) -> np.ndarray:
    """Price calibration rows for a trial VG parameter vector."""

    return np.array(
        [
            vg_option_price(
                S=_as_float(row[columns.spot]),
                K=_as_float(row[columns.strike]),
                T=_as_float(row[columns.maturity]),
                rd=_as_float(row[columns.domestic_rate]),
                rf=_as_float(row[columns.foreign_rate]),
                option_type=row[columns.option_type],
                sigma=sigma,
                theta=theta,
                nu=nu,
                config=config,
            )
            for _, row in data.iterrows()
        ],
        dtype=float,
    )


def _calibration_failure_result(message: str, n_contracts: int) -> dict[str, Any]:
    """Return a failure result instead of raising."""

    return {
        "sigma": np.nan,
        "theta": np.nan,
        "nu": np.nan,
        "calibration_lwrmse": np.nan,
        "success": False,
        "message": message,
        "n_contracts": n_contracts,
        "objective_value": np.nan,
    }


def calibrate_standard_vg(
    calibration_df: pd.DataFrame,
    columns: ColumnConfig | None = None,
    config: VGConfig | None = None,
    initial_guess: tuple[float, float, float] | list[float] | np.ndarray | None = None,
) -> dict[str, Any]:
    """Calibrate Standard VG parameters by liquidity-weighted RMSE."""

    columns = columns or ColumnConfig()
    config = config or VGConfig()

    try:
        data = prepare_vg_data(calibration_df, columns)
    except (TypeError, ValueError) as error:
        return _calibration_failure_result(str(error), 0)

    if data.empty:
        return _calibration_failure_result("No valid calibration rows.", 0)

    # Use the most liquid observations if the calibration set is very large.
    if (
        config.calibration_sample_size > 0
        and len(data) > config.calibration_sample_size
    ):
        data = (
            data.sort_values("liquidity_weight", ascending=False)
            .head(config.calibration_sample_size)
            .copy()
        )

    n_contracts = int(len(data))
    market_prices = data[columns.market_price].to_numpy(dtype=float)
    weights = data["liquidity_weight"].to_numpy(dtype=float)

    if minimize is None:
        return _calibration_failure_result(
            "SciPy is required for Standard VG calibration.",
            n_contracts,
        )

    def objective(parameter_vector: np.ndarray) -> float:
        sigma, theta, nu = parameter_vector
        if not _valid_vg_parameters(float(sigma), float(theta), float(nu)):
            return LARGE_PENALTY

        try:
            model_prices = _model_prices_for_calibration(
                data,
                float(sigma),
                float(theta),
                float(nu),
                columns,
                config,
            )
        except (FloatingPointError, OverflowError, ValueError, ZeroDivisionError):
            return LARGE_PENALTY

        if not np.all(np.isfinite(model_prices)):
            return LARGE_PENALTY

        rmse = liquidity_weighted_rmse(market_prices, model_prices, weights)
        if not np.isfinite(rmse):
            return LARGE_PENALTY
        return float(rmse)

    x0 = _coerce_initial_guess(initial_guess, config)
    bounds = [config.sigma_bounds, config.theta_bounds, config.nu_bounds]

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            result = minimize(
                objective,
                x0,
                method="L-BFGS-B",
                bounds=bounds,
                options={"maxiter": config.maxiter},
            )
    except (FloatingPointError, OverflowError, ValueError, ZeroDivisionError) as error:
        return _calibration_failure_result(
            f"Calibration failed with numerical error: {error}",
            n_contracts,
        )

    estimated_params = np.asarray(result.x, dtype=float)
    objective_value = float(objective(estimated_params))
    success = bool(
        result.success
        and np.isfinite(objective_value)
        and objective_value < LARGE_PENALTY
    )

    if not np.all(np.isfinite(estimated_params)):
        estimated_params = np.array([np.nan, np.nan, np.nan], dtype=float)
        success = False

    calibration_lwrmse = (
        objective_value
        if np.isfinite(objective_value) and objective_value < LARGE_PENALTY
        else np.nan
    )

    return {
        "sigma": float(estimated_params[0]),
        "theta": float(estimated_params[1]),
        "nu": float(estimated_params[2]),
        "calibration_lwrmse": float(calibration_lwrmse),
        "success": success,
        "message": str(result.message),
        "n_contracts": n_contracts,
        "objective_value": objective_value,
    }


def run_rolling_standard_vg(
    df: pd.DataFrame,
    columns: ColumnConfig | None = None,
    config: VGConfig | None = None,
    window_size: int = 60,
    test_start: str | pd.Timestamp | None = None,
    test_end: str | pd.Timestamp | None = None,
    use_previous_params_as_initial_guess: bool = True,
    verbose: bool = True,
    save_every: int | None = None,
    output_dir: str | None = None,
) -> dict[str, pd.DataFrame]:
    """Run daily rolling-window Standard VG calibration and OOS pricing."""

    columns = columns or ColumnConfig()
    config = config or VGConfig()
    if window_size <= 0:
        raise ValueError("window_size must be positive.")
    if save_every is not None and save_every <= 0:
        raise ValueError("save_every must be positive when provided.")

    data = prepare_vg_data(df, columns)
    trade_dates = pd.DatetimeIndex(data[columns.trade_date].dropna().unique())
    trade_dates = trade_dates.sort_values()

    start_date = pd.to_datetime(test_start) if test_start is not None else None
    end_date = pd.to_datetime(test_end) if test_end is not None else None

    pricing_frames: list[pd.DataFrame] = []
    parameter_rows: list[dict[str, Any]] = []
    previous_initial_guess: tuple[float, float, float] | None = None
    completed_test_dates = 0

    for date_position in range(window_size, len(trade_dates)):
        test_date = pd.Timestamp(trade_dates[date_position])
        if start_date is not None and test_date < start_date:
            continue
        if end_date is not None and test_date > end_date:
            continue

        calibration_dates = trade_dates[date_position - window_size : date_position]
        window_start = pd.Timestamp(calibration_dates[0])
        window_end = pd.Timestamp(calibration_dates[-1])

        calibration_data = data[
            data[columns.trade_date].isin(calibration_dates)
        ].copy()
        test_data = data[data[columns.trade_date] == test_date].copy()
        if test_data.empty:
            continue

        if verbose:
            print(
                "Running Standard VG for "
                f"{test_date:%Y-%m-%d} | window "
                f"{window_start:%Y-%m-%d} to {window_end:%Y-%m-%d}"
            )

        params = calibrate_standard_vg(
            calibration_data,
            columns=columns,
            config=config,
            initial_guess=(
                previous_initial_guess
                if use_previous_params_as_initial_guess
                else None
            ),
        )
        if params["success"] and np.all(
            np.isfinite([params["sigma"], params["theta"], params["nu"]])
        ):
            previous_initial_guess = (
                float(params["sigma"]),
                float(params["theta"]),
                float(params["nu"]),
            )

        priced_test = price_vg_dataframe(
            test_data,
            params=params,
            columns=columns,
            config=config,
        )
        pricing_frames.append(priced_test)

        test_lwrmse = liquidity_weighted_rmse(
            priced_test[columns.market_price],
            priced_test["model_price"],
            priced_test["liquidity_weight"],
        )

        parameter_rows.append(
            {
                "test_date": test_date,
                "window_start": window_start,
                "window_end": window_end,
                "model_name": MODEL_NAME,
                "sigma": params["sigma"],
                "theta": params["theta"],
                "nu": params["nu"],
                "calibration_lwrmse": params["calibration_lwrmse"],
                "test_lwrmse": test_lwrmse,
                "success": params["success"],
                "message": params["message"],
                "n_calibration_contracts": params["n_contracts"],
                "n_test_contracts": int(len(test_data)),
            }
        )

        completed_test_dates += 1
        if verbose:
            print(
                f"Done {test_date:%Y-%m-%d} | "
                f"success={params['success']} | test_lwrmse={test_lwrmse}"
            )

        if (
            save_every is not None
            and output_dir is not None
            and completed_test_dates % save_every == 0
        ):
            output_path = Path(output_dir)
            output_path.mkdir(parents=True, exist_ok=True)
            pd.concat(pricing_frames, ignore_index=True).to_csv(
                output_path / "standard_vg_pricing_partial.csv",
                index=False,
            )
            pd.DataFrame(parameter_rows).to_csv(
                output_path / "standard_vg_parameters_partial.csv",
                index=False,
            )

    pricing_results = (
        pd.concat(pricing_frames, ignore_index=True)
        if pricing_frames
        else pd.DataFrame()
    )
    parameter_results = pd.DataFrame(parameter_rows)

    return {
        "pricing_results": pricing_results,
        "parameter_results": parameter_results,
    }


if __name__ == "__main__":
    example_path = "data/processed/independent_complete/main data final.csv"
    example_columns = ColumnConfig()
    example_config = VGConfig(calibration_sample_size=1000, maxiter=200)

    try:
        example_header = pd.read_csv(example_path, nrows=0)
    except FileNotFoundError:
        print(f"Example data file not found: {example_path}")
    else:
        missing = [
            column_name
            for column_name in _required_columns(example_columns)
            if column_name not in example_header.columns
        ]
        if missing:
            print(
                "Example not run because the data file is missing columns: "
                + ", ".join(missing)
            )
        else:
            example_df = pd.read_csv(example_path)
            example_results = run_rolling_standard_vg(
                example_df,
                columns=example_columns,
                config=example_config,
                window_size=60,
                test_start="2024-01-01",
                test_end="2024-03-28",
            )
            print(example_results["pricing_results"].head())
            print(example_results["parameter_results"].head())
