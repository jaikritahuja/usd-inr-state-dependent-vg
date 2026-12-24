"""Pricing functions for the FX Variance Gamma model.

Production pricing uses the Fourier-cosine (COS) expansion of Fang and
Oosterlee. An adaptive Carr--Madan integral is provided as a reference
pricer for validation and is not used in calibration.

The model is

``G_T ~ Gamma(shape=T/nu, scale=nu)`` and

``log(S_T) = log(S) + (r_d-r_f+omega)T + theta G_T + sigma W_{G_T}``,

where ``omega = log(1-theta*nu-.5*sigma**2*nu)/nu``.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from scipy.integrate import IntegrationWarning, quad
from scipy.special import ndtr


class VGPricingError(RuntimeError):
    """Raised when model inputs or numerical output fail validation."""


@dataclass(frozen=True)
class COSConfig:
    """Configuration for the production Fourier-cosine pricer."""

    terms: int = 8192
    truncation_l: float = 10.0
    bound_tolerance: float = 1.0e-9
    admissibility_buffer: float = 1.0e-10
    chunk_size: int = 256

    def validate(self) -> None:
        """Reject malformed numerical settings."""

        if self.terms < 2:
            raise ValueError("COS terms must be at least two")
        if not math.isfinite(self.truncation_l) or self.truncation_l <= 0:
            raise ValueError("COS truncation_l must be finite and positive")
        if (
            not math.isfinite(self.bound_tolerance)
            or self.bound_tolerance < 0
        ):
            raise ValueError("COS bound_tolerance must be finite and nonnegative")
        if (
            not math.isfinite(self.admissibility_buffer)
            or self.admissibility_buffer < 0
        ):
            raise ValueError(
                "COS admissibility_buffer must be finite and nonnegative"
            )
        if self.chunk_size < 1:
            raise ValueError("COS chunk_size must be positive")


@dataclass(frozen=True)
class OracleConfig:
    """Settings for the adaptive Carr--Madan reference pricer."""

    absolute_tolerance: float = 2.0e-10
    relative_tolerance: float = 2.0e-10
    subdivision_limit: int = 800
    alpha_cap: float = 1.5
    alpha_fraction_of_moment_range: float = 0.5
    minimum_alpha: float = 1.0e-3
    moment_safety_margin: float = 1.0e-10
    bound_tolerance: float = 1.0e-8
    fourier_cycle_limit: int = 800
    chebyshev_moments: int = 200
    minimum_oscillatory_frequency: float = 1.0e-5

    def validate(self) -> None:
        """Reject malformed oracle settings."""

        positive_values = (
            self.absolute_tolerance,
            self.relative_tolerance,
            self.alpha_cap,
            self.alpha_fraction_of_moment_range,
            self.minimum_alpha,
        )
        if not all(math.isfinite(value) and value > 0 for value in positive_values):
            raise ValueError("oracle tolerances and alpha controls must be positive")
        if self.alpha_fraction_of_moment_range >= 1:
            raise ValueError("oracle alpha fraction must be below one")
        if self.subdivision_limit < 50:
            raise ValueError("oracle subdivision_limit must be at least 50")
        if self.fourier_cycle_limit < 50:
            raise ValueError("oracle fourier_cycle_limit must be at least 50")
        if self.chebyshev_moments < 50:
            raise ValueError("oracle chebyshev_moments must be at least 50")
        if (
            not math.isfinite(self.minimum_oscillatory_frequency)
            or self.minimum_oscillatory_frequency < 0
        ):
            raise ValueError(
                "minimum_oscillatory_frequency must be finite and nonnegative"
            )
        if (
            not math.isfinite(self.moment_safety_margin)
            or self.moment_safety_margin < 0
        ):
            raise ValueError(
                "oracle moment_safety_margin must be finite and nonnegative"
            )
        if not math.isfinite(self.bound_tolerance) or self.bound_tolerance < 0:
            raise ValueError(
                "oracle bound_tolerance must be finite and nonnegative"
            )


@dataclass(frozen=True)
class VGCumulants:
    """First, second, and fourth cumulants of ``log(S_T/K)``."""

    c1: Any
    c2: Any
    c4: Any


@dataclass(frozen=True)
class COSPricingDiagnostics:
    """Summary of one vectorised COS pricing call."""

    terms: int
    truncation_l: float
    price_count: int
    direct_call_count: int
    direct_put_count: int
    minimum_interval_width: float
    maximum_interval_width: float
    maximum_bound_correction: float
    maximum_parity_residual: float

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-serialisable diagnostics."""

        return asdict(self)


@dataclass(frozen=True)
class OracleDiagnostics:
    """Diagnostics returned by the reference pricer."""

    alpha: float
    damping_moment_order: float
    damping_moment_margin: float
    directly_integrated_side: str
    integration_mode: str
    estimated_integral_error: float
    function_evaluations: int
    subintervals: int
    fourier_cycles: int
    bound_correction: float

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-serialisable diagnostics."""

        return asdict(self)


def vg_admissibility_margin(
    sigma: float,
    theta: float,
    nu: float,
) -> float:
    """Return ``1-theta*nu-.5*sigma**2*nu``."""

    values = np.asarray([sigma, theta, nu], dtype=float)
    if not np.isfinite(values).all() or sigma <= 0 or nu <= 0:
        return float("nan")
    return float(1.0 - theta * nu - 0.5 * sigma * sigma * nu)


def validate_vg_parameters(
    sigma: float,
    theta: float,
    nu: float,
    *,
    admissibility_buffer: float = 0.0,
) -> float:
    """Validate model parameters and return their admissibility margin."""

    if not math.isfinite(admissibility_buffer) or admissibility_buffer < 0:
        raise ValueError("admissibility_buffer must be finite and nonnegative")
    margin = vg_admissibility_margin(sigma, theta, nu)
    if not math.isfinite(margin):
        raise VGPricingError("sigma and nu must be finite and positive")
    if margin <= admissibility_buffer:
        raise VGPricingError(
            "VG martingale admissibility margin is not above the configured "
            f"buffer: margin={margin:.16g}, buffer={admissibility_buffer:.16g}"
        )
    return margin


def vg_omega(
    sigma: float,
    theta: float,
    nu: float,
    *,
    admissibility_buffer: float = 0.0,
) -> float:
    """Return the VG martingale correction, computed to avoid cancellation."""

    validate_vg_parameters(
        sigma,
        theta,
        nu,
        admissibility_buffer=admissibility_buffer,
    )
    decrement = -nu * (theta + 0.5 * sigma * sigma)
    return float(np.log1p(decrement) / nu)


def _validate_market_arrays(
    spot: np.ndarray,
    strike: np.ndarray,
    maturity: np.ndarray,
    domestic_rate: np.ndarray,
    foreign_rate: np.ndarray,
) -> None:
    stacked = np.vstack(
        [spot, strike, maturity, domestic_rate, foreign_rate]
    )
    if not np.isfinite(stacked).all():
        raise VGPricingError("market inputs must all be finite")
    if np.any(spot <= 0):
        raise VGPricingError("spot must be positive")
    if np.any(strike <= 0):
        raise VGPricingError("strike must be positive")
    if np.any(maturity <= 0):
        raise VGPricingError("maturity must be positive")


def _broadcast_market_inputs(
    spot: Any,
    strike: Any,
    maturity: Any,
    domestic_rate: Any,
    foreign_rate: Any,
) -> tuple[tuple[int, ...], tuple[np.ndarray, ...]]:
    arrays = np.broadcast_arrays(
        np.asarray(spot, dtype=float),
        np.asarray(strike, dtype=float),
        np.asarray(maturity, dtype=float),
        np.asarray(domestic_rate, dtype=float),
        np.asarray(foreign_rate, dtype=float),
    )
    shape = arrays[0].shape
    flattened = tuple(np.asarray(array, dtype=float).reshape(-1) for array in arrays)
    _validate_market_arrays(*flattened)
    return shape, flattened


def _normalise_option_types(option_type: Any, shape: tuple[int, ...]) -> np.ndarray:
    labels = np.asarray(option_type, dtype=object)
    try:
        labels = np.broadcast_to(labels, shape)
    except ValueError as exc:
        raise VGPricingError(
            "option_type cannot be broadcast to the market-input shape"
        ) from exc
    normalised = np.char.upper(np.char.strip(labels.astype(str))).reshape(-1)
    calls = np.isin(normalised, ["C", "CALL", "CE"])
    puts = np.isin(normalised, ["P", "PUT", "PE"])
    if not np.all(calls | puts):
        invalid = sorted(set(normalised[~(calls | puts)].tolist()))
        raise VGPricingError(f"invalid option type labels: {invalid}")
    return np.where(calls, "call", "put")


def vg_log_price_characteristic(
    u: Any,
    spot: Any,
    maturity: Any,
    domestic_rate: Any,
    foreign_rate: Any,
    sigma: float,
    theta: float,
    nu: float,
    *,
    admissibility_buffer: float = 0.0,
) -> Any:
    """Characteristic function of ``log(S_T)`` under the domestic measure."""

    validate_vg_parameters(
        sigma,
        theta,
        nu,
        admissibility_buffer=admissibility_buffer,
    )
    u_array = np.asarray(u, dtype=complex)
    spot_array = np.asarray(spot, dtype=float)
    maturity_array = np.asarray(maturity, dtype=float)
    domestic_array = np.asarray(domestic_rate, dtype=float)
    foreign_array = np.asarray(foreign_rate, dtype=float)
    if (
        not np.isfinite(spot_array).all()
        or not np.isfinite(maturity_array).all()
        or not np.isfinite(domestic_array).all()
        or not np.isfinite(foreign_array).all()
        or np.any(spot_array <= 0)
        or np.any(maturity_array <= 0)
    ):
        raise VGPricingError("invalid characteristic-function market inputs")
    omega = vg_omega(
        sigma,
        theta,
        nu,
        admissibility_buffer=admissibility_buffer,
    )
    location = np.log(spot_array) + (
        domestic_array - foreign_array + omega
    ) * maturity_array
    log_base = np.log1p(
        -1j * theta * nu * u_array
        + 0.5 * sigma * sigma * nu * u_array * u_array
    )
    log_value = 1j * u_array * location - (maturity_array / nu) * log_base
    value = np.exp(log_value)
    if not np.isfinite(value.real).all() or not np.isfinite(value.imag).all():
        raise VGPricingError("non-finite VG characteristic-function value")
    return complex(value) if value.ndim == 0 else value


def vg_log_moneyness_characteristic(
    u: Any,
    spot: Any,
    strike: Any,
    maturity: Any,
    domestic_rate: Any,
    foreign_rate: Any,
    sigma: float,
    theta: float,
    nu: float,
    *,
    admissibility_buffer: float = 0.0,
) -> Any:
    """Characteristic function of ``log(S_T/K)``."""

    value = vg_log_price_characteristic(
        u,
        spot,
        maturity,
        domestic_rate,
        foreign_rate,
        sigma,
        theta,
        nu,
        admissibility_buffer=admissibility_buffer,
    )
    strike_array = np.asarray(strike, dtype=float)
    if not np.isfinite(strike_array).all() or np.any(strike_array <= 0):
        raise VGPricingError("strike must be finite and positive")
    shifted = np.asarray(value) * np.exp(-1j * np.asarray(u) * np.log(strike_array))
    return complex(shifted) if shifted.ndim == 0 else shifted


def vg_log_moneyness_cumulants(
    spot: Any,
    strike: Any,
    maturity: Any,
    domestic_rate: Any,
    foreign_rate: Any,
    sigma: float,
    theta: float,
    nu: float,
    *,
    admissibility_buffer: float = 0.0,
) -> VGCumulants:
    """Return analytic c1, c2, and c4 for ``log(S_T/K)``.

    The stochastic VG cumulants are

    ``c2=T(sigma^2+theta^2 nu)`` and

    ``c4=T(3 sigma^4 nu + 12 sigma^2 theta^2 nu^2
           + 6 theta^4 nu^3)``.
    """

    validate_vg_parameters(
        sigma,
        theta,
        nu,
        admissibility_buffer=admissibility_buffer,
    )
    spot_array, strike_array, maturity_array, rd_array, rf_array = (
        np.broadcast_arrays(
            np.asarray(spot, dtype=float),
            np.asarray(strike, dtype=float),
            np.asarray(maturity, dtype=float),
            np.asarray(domestic_rate, dtype=float),
            np.asarray(foreign_rate, dtype=float),
        )
    )
    flattened = tuple(
        np.asarray(item, dtype=float).reshape(-1)
        for item in (
            spot_array,
            strike_array,
            maturity_array,
            rd_array,
            rf_array,
        )
    )
    _validate_market_arrays(*flattened)
    omega = vg_omega(
        sigma,
        theta,
        nu,
        admissibility_buffer=admissibility_buffer,
    )
    c1 = np.log(spot_array / strike_array) + maturity_array * (
        rd_array - rf_array + omega + theta
    )
    c2 = maturity_array * (sigma * sigma + theta * theta * nu)
    c4 = maturity_array * (
        3.0 * sigma**4 * nu
        + 12.0 * sigma * sigma * theta * theta * nu * nu
        + 6.0 * theta**4 * nu**3
    )
    if c1.ndim == 0:
        return VGCumulants(float(c1), float(c2), float(c4))
    return VGCumulants(c1, c2, c4)


def vg_positive_moment_limit(
    sigma: float,
    theta: float,
    nu: float,
) -> float:
    """Return the positive root delimiting finite VG exponential moments."""

    validate_vg_parameters(sigma, theta, nu)
    discriminant = theta * theta + 2.0 * sigma * sigma / nu
    return float((-theta + math.sqrt(discriminant)) / (sigma * sigma))


def vg_moment_margin(
    moment_order: float,
    sigma: float,
    theta: float,
    nu: float,
) -> float:
    """Return the quadratic VG moment-domain margin at ``moment_order``."""

    if not math.isfinite(moment_order):
        return float("nan")
    return float(
        1.0
        - theta * nu * moment_order
        - 0.5 * sigma * sigma * nu * moment_order * moment_order
    )


def _cos_payoff_coefficients(
    a: np.ndarray,
    b: np.ndarray,
    strike: np.ndarray,
    *,
    terms: int,
    call: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Return COS frequencies and analytic call/put payoff coefficients."""

    width = b - a
    frequencies = (
        np.arange(terms, dtype=float)[None, :] * np.pi / width[:, None]
    )
    if call:
        c = np.maximum(a, 0.0)
        d = b.copy()
    else:
        c = a.copy()
        d = np.minimum(b, 0.0)
    active = d > c
    coefficient = np.zeros((len(a), terms), dtype=float)
    if not np.any(active):
        return frequencies, coefficient

    selected = np.flatnonzero(active)
    u = frequencies[selected]
    a_selected = a[selected, None]
    c_selected = c[selected, None]
    d_selected = d[selected, None]
    if np.any(d_selected > 700) or np.any(c_selected > 700):
        raise VGPricingError(
            "COS payoff coefficients overflow on the truncation interval"
        )
    angle_c = u * (c_selected - a_selected)
    angle_d = u * (d_selected - a_selected)
    exp_c = np.exp(c_selected)
    exp_d = np.exp(d_selected)
    chi = (
        exp_d * (np.cos(angle_d) + u * np.sin(angle_d))
        - exp_c * (np.cos(angle_c) + u * np.sin(angle_c))
    ) / (1.0 + u * u)
    psi = np.empty_like(chi)
    psi[:, 0] = (d_selected - c_selected)[:, 0]
    psi[:, 1:] = (
        np.sin(angle_d[:, 1:]) - np.sin(angle_c[:, 1:])
    ) / u[:, 1:]
    payoff = chi - psi if call else psi - chi
    coefficient[selected] = (
        2.0
        * strike[selected, None]
        / width[selected, None]
        * payoff
    )
    if not np.isfinite(coefficient).all():
        raise VGPricingError("non-finite COS payoff coefficient")
    return frequencies, coefficient


def _cos_direct_prices(
    spot: np.ndarray,
    strike: np.ndarray,
    maturity: np.ndarray,
    domestic_rate: np.ndarray,
    foreign_rate: np.ndarray,
    sigma: float,
    theta: float,
    nu: float,
    *,
    call: bool,
    config: COSConfig,
) -> tuple[np.ndarray, np.ndarray]:
    cumulants = vg_log_moneyness_cumulants(
        spot,
        strike,
        maturity,
        domestic_rate,
        foreign_rate,
        sigma,
        theta,
        nu,
        admissibility_buffer=config.admissibility_buffer,
    )
    c1 = np.asarray(cumulants.c1, dtype=float)
    c2 = np.asarray(cumulants.c2, dtype=float)
    c4 = np.asarray(cumulants.c4, dtype=float)
    half_width = config.truncation_l * np.sqrt(c2 + np.sqrt(c4))
    if (
        not np.isfinite(half_width).all()
        or np.any(half_width <= 0)
    ):
        raise VGPricingError("invalid COS cumulant truncation width")
    a = c1 - half_width
    b = c1 + half_width
    frequencies, payoff = _cos_payoff_coefficients(
        a,
        b,
        strike,
        terms=config.terms,
        call=call,
    )
    characteristic = vg_log_moneyness_characteristic(
        frequencies,
        spot[:, None],
        strike[:, None],
        maturity[:, None],
        domestic_rate[:, None],
        foreign_rate[:, None],
        sigma,
        theta,
        nu,
        admissibility_buffer=config.admissibility_buffer,
    )
    density_coefficients = np.real(
        characteristic * np.exp(-1j * frequencies * a[:, None])
    )
    terms = density_coefficients * payoff
    terms[:, 0] *= 0.5
    prices = np.exp(-domestic_rate * maturity) * np.sum(terms, axis=1)
    if not np.isfinite(prices).all():
        raise VGPricingError("non-finite COS price")
    return prices, b - a


def _price_bounds(
    spot: np.ndarray,
    strike: np.ndarray,
    maturity: np.ndarray,
    domestic_rate: np.ndarray,
    foreign_rate: np.ndarray,
    option_kind: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    discounted_spot = spot * np.exp(-foreign_rate * maturity)
    discounted_strike = strike * np.exp(-domestic_rate * maturity)
    parity = discounted_spot - discounted_strike
    calls = option_kind == "call"
    lower = np.where(calls, np.maximum(parity, 0.0), np.maximum(-parity, 0.0))
    upper = np.where(calls, discounted_spot, discounted_strike)
    return lower, upper, parity


def _enforce_bounds(
    prices: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    *,
    tolerance: float,
    label: str,
) -> tuple[np.ndarray, float]:
    low_violation = lower - prices
    high_violation = prices - upper
    maximum_violation = float(
        max(
            np.max(low_violation, initial=-np.inf),
            np.max(high_violation, initial=-np.inf),
            0.0,
        )
    )
    if maximum_violation > tolerance:
        raise VGPricingError(
            f"{label} violates an FX option bound by {maximum_violation:.16g}"
        )
    corrected = np.minimum(np.maximum(prices, lower), upper)
    correction = float(np.max(np.abs(corrected - prices), initial=0.0))
    return corrected, correction


def cos_vg_prices(
    spot: Any,
    strike: Any,
    maturity: Any,
    domestic_rate: Any,
    foreign_rate: Any,
    option_type: Any,
    sigma: float,
    theta: float,
    nu: float,
    *,
    config: COSConfig | None = None,
    return_diagnostics: bool = False,
) -> Any:
    """Price European FX options with the COS method.

    The bounded put payoff is always expanded directly. When the forward is
    above the strike this prices the out-of-the-money side directly; for
    out-of-the-money calls the in-the-money put is priced and converted by
    parity, because the unbounded call coefficients lose precision on wide VG
    truncation intervals. Prices outside their bounds by more than
    ``bound_tolerance`` raise errors; smaller floating-point deviations are
    corrected.
    """

    config = config or COSConfig()
    config.validate()
    validate_vg_parameters(
        sigma,
        theta,
        nu,
        admissibility_buffer=config.admissibility_buffer,
    )
    shape, flattened = _broadcast_market_inputs(
        spot,
        strike,
        maturity,
        domestic_rate,
        foreign_rate,
    )
    spot_flat, strike_flat, maturity_flat, rd_flat, rf_flat = flattened
    option_kind = _normalise_option_types(option_type, shape)
    output = np.empty(len(spot_flat), dtype=float)
    interval_widths: list[np.ndarray] = []
    direct_call_total = 0
    direct_put_total = 0
    maximum_correction = 0.0

    for chunk_start in range(0, len(output), config.chunk_size):
        chunk_end = min(chunk_start + config.chunk_size, len(output))
        selector = slice(chunk_start, chunk_end)
        s = spot_flat[selector]
        k = strike_flat[selector]
        t = maturity_flat[selector]
        rd = rd_flat[selector]
        rf = rf_flat[selector]
        kinds = option_kind[selector]
        put_price, chunk_widths = _cos_direct_prices(
            s,
            k,
            t,
            rd,
            rf,
            sigma,
            theta,
            nu,
            call=False,
            config=config,
        )
        parity = (
            s * np.exp(-rf * t) - k * np.exp(-rd * t)
        )
        chunk_prices = np.where(
            kinds == "put",
            put_price,
            put_price + parity,
        )
        direct_put_total += len(s)

        lower, upper, _ = _price_bounds(s, k, t, rd, rf, kinds)
        chunk_prices, correction = _enforce_bounds(
            chunk_prices,
            lower,
            upper,
            tolerance=config.bound_tolerance,
            label="COS price",
        )
        maximum_correction = max(maximum_correction, correction)
        output[selector] = chunk_prices
        interval_widths.append(np.asarray(chunk_widths))

    all_widths = np.concatenate(interval_widths)
    diagnostics = COSPricingDiagnostics(
        terms=config.terms,
        truncation_l=config.truncation_l,
        price_count=len(output),
        direct_call_count=direct_call_total,
        direct_put_count=direct_put_total,
        minimum_interval_width=float(all_widths.min()),
        maximum_interval_width=float(all_widths.max()),
        maximum_bound_correction=maximum_correction,
        maximum_parity_residual=0.0,
    )
    reshaped = output.reshape(shape)
    price_result: Any = float(reshaped) if reshaped.ndim == 0 else reshaped
    if return_diagnostics:
        return price_result, diagnostics
    return price_result


def garman_kohlhagen_prices(
    spot: Any,
    strike: Any,
    maturity: Any,
    domestic_rate: Any,
    foreign_rate: Any,
    option_type: Any,
    volatility: float,
    *,
    bound_tolerance: float = 1.0e-12,
) -> Any:
    """Return vectorised Garman--Kohlhagen prices for validation."""

    if not math.isfinite(volatility) or volatility <= 0:
        raise VGPricingError("volatility must be finite and positive")
    shape, flattened = _broadcast_market_inputs(
        spot,
        strike,
        maturity,
        domestic_rate,
        foreign_rate,
    )
    s, k, t, rd, rf = flattened
    kinds = _normalise_option_types(option_type, shape)
    root_t = np.sqrt(t)
    d1 = (
        np.log(s / k) + (rd - rf + 0.5 * volatility**2) * t
    ) / (volatility * root_t)
    d2 = d1 - volatility * root_t
    discounted_spot = s * np.exp(-rf * t)
    discounted_strike = k * np.exp(-rd * t)
    call = discounted_spot * ndtr(d1) - discounted_strike * ndtr(d2)
    put = discounted_strike * ndtr(-d2) - discounted_spot * ndtr(-d1)
    prices = np.where(kinds == "call", call, put)
    lower, upper, _ = _price_bounds(s, k, t, rd, rf, kinds)
    prices, _ = _enforce_bounds(
        prices,
        lower,
        upper,
        tolerance=bound_tolerance,
        label="Garman-Kohlhagen price",
    )
    reshaped = prices.reshape(shape)
    return float(reshaped) if reshaped.ndim == 0 else reshaped


def _vg_moment_limits(
    sigma: float,
    theta: float,
    nu: float,
) -> tuple[float, float]:
    discriminant = theta * theta + 2.0 * sigma * sigma / nu
    root = math.sqrt(discriminant)
    return (
        float((-theta - root) / (sigma * sigma)),
        float((-theta + root) / (sigma * sigma)),
    )


def _select_carr_madan_alpha(
    sigma: float,
    theta: float,
    nu: float,
    config: OracleConfig,
    *,
    direct_side: str,
) -> tuple[float, float]:
    negative_limit, positive_limit = _vg_moment_limits(sigma, theta, nu)
    if direct_side == "call":
        available_alpha = positive_limit - 1.0
        alpha = min(
            config.alpha_cap,
            config.alpha_fraction_of_moment_range * available_alpha,
        )
        if not math.isfinite(alpha) or alpha < config.minimum_alpha:
            raise VGPricingError(
                "no adequately conditioned positive Carr-Madan damping moment"
            )
    elif direct_side == "put":
        negative_moment_magnitude = min(
            config.alpha_cap,
            config.alpha_fraction_of_moment_range * (-negative_limit),
        )
        if (
            not math.isfinite(negative_moment_magnitude)
            or negative_moment_magnitude < config.minimum_alpha
        ):
            raise VGPricingError(
                "no adequately conditioned negative Carr-Madan damping moment"
            )
        alpha = -1.0 - negative_moment_magnitude
    else:
        raise ValueError(f"unsupported Carr-Madan direct side: {direct_side}")
    moment_order = alpha + 1.0
    margin = vg_moment_margin(moment_order, sigma, theta, nu)
    if margin <= config.moment_safety_margin:
        raise VGPricingError(
            "Carr-Madan damping moment lacks the configured safety margin"
        )
    return float(alpha), float(margin)


def carr_madan_vg_price(
    spot: float,
    strike: float,
    maturity: float,
    domestic_rate: float,
    foreign_rate: float,
    option_type: Any,
    sigma: float,
    theta: float,
    nu: float,
    *,
    config: OracleConfig | None = None,
    return_diagnostics: bool = False,
) -> Any:
    """Price one option with adaptive Carr--Madan Fourier integration.

    The infinite oscillatory integral is evaluated with QUADPACK's adaptive
    Fourier routine (QAWF), separately for its cosine and sine parts. When the
    log-moneyness phase is below ``minimum_oscillatory_frequency``, the same
    integral is evaluated with ordinary adaptive quadrature and explicit sine
    and cosine factors, because QAWF cycle lengths grow without bound as the
    phase approaches zero. Neither branch truncates the integral at a finite
    frequency.
    """

    config = config or OracleConfig()
    config.validate()
    shape, flattened = _broadcast_market_inputs(
        spot,
        strike,
        maturity,
        domestic_rate,
        foreign_rate,
    )
    if shape != ():
        raise VGPricingError("Carr-Madan oracle accepts scalar inputs only")
    s, k, t, rd, rf = (float(item[0]) for item in flattened)
    kind = str(_normalise_option_types(option_type, shape)[0])
    validate_vg_parameters(
        sigma,
        theta,
        nu,
        admissibility_buffer=config.moment_safety_margin,
    )
    forward = s * math.exp((rd - rf) * t)
    direct_side = "call" if k >= forward else "put"
    alpha, moment_margin = _select_carr_madan_alpha(
        sigma,
        theta,
        nu,
        config,
        direct_side=direct_side,
    )

    omega = vg_omega(
        sigma,
        theta,
        nu,
        admissibility_buffer=config.moment_safety_margin,
    )
    location = math.log(s / k) + (rd - rf + omega) * t
    moment_order = alpha + 1.0

    def amplitude(frequency: float) -> complex:
        shifted = frequency - 1j * moment_order
        log_base = np.log1p(
            -1j * theta * nu * shifted
            + 0.5 * sigma * sigma * nu * shifted * shifted
        )
        characteristic_without_linear_phase = np.exp(
            moment_order * location - (t / nu) * log_base
        )
        denominator = (
            alpha * alpha
            + alpha
            - frequency * frequency
            + 1j * (2.0 * alpha + 1.0) * frequency
        )
        return complex(characteristic_without_linear_phase / denominator)

    frequency = abs(location)
    phase_sign = 1.0 if location >= 0 else -1.0
    use_oscillatory_quadrature = (
        frequency > config.minimum_oscillatory_frequency
    )
    discount_scale = k * math.exp(-rd * t) / math.pi
    component_tolerance = (
        config.absolute_tolerance / max(discount_scale, 1.0e-12)
    )

    def integrate_component(
        component: str,
    ) -> tuple[float, float, dict[str, Any]]:
        if not use_oscillatory_quadrature and component == "sin" and (
            frequency <= 1.0e-14
        ):
            return 0.0, 0.0, {"neval": 0, "lst": 0, "last": 0}
        if use_oscillatory_quadrature:
            function = (
                (lambda value: float(np.real(amplitude(value))))
                if component == "cos"
                else (lambda value: float(np.imag(amplitude(value))))
            )
        elif component == "cos":
            def explicit_cosine_integrand(value: float) -> float:
                return float(
                    np.real(amplitude(value)) * math.cos(frequency * value)
                )

            function = explicit_cosine_integrand
        else:
            def explicit_sine_integrand(value: float) -> float:
                return float(
                    np.imag(amplitude(value)) * math.sin(frequency * value)
                )

            function = explicit_sine_integrand
        with warnings.catch_warnings():
            warnings.simplefilter("error", IntegrationWarning)
            try:
                if not use_oscillatory_quadrature:
                    result = quad(
                        function,
                        0.0,
                        np.inf,
                        epsabs=component_tolerance,
                        epsrel=config.relative_tolerance,
                        limit=config.subdivision_limit,
                        full_output=1,
                    )
                else:
                    result = quad(
                        function,
                        0.0,
                        np.inf,
                        epsabs=component_tolerance,
                        epsrel=config.relative_tolerance,
                        limit=config.subdivision_limit,
                        full_output=1,
                        weight=component,
                        wvar=frequency,
                        limlst=config.fourier_cycle_limit,
                        maxp1=config.chebyshev_moments,
                    )
            except (
                IntegrationWarning,
                FloatingPointError,
                OverflowError,
            ) as exc:
                raise VGPricingError(
                    f"Carr-Madan {component} integration failed: {exc}"
                ) from exc
        if len(result) != 3:
            message = str(result[3]) if len(result) > 3 else "unknown failure"
            raise VGPricingError(
                f"Carr-Madan {component} integration did not converge: "
                f"{message}"
            )
        value, error, information = result
        if not math.isfinite(value) or not math.isfinite(error):
            raise VGPricingError(
                f"Carr-Madan {component} component is non-finite"
            )
        return float(value), float(error), information

    cosine_value, cosine_error, cosine_info = integrate_component("cos")
    sine_value, sine_error, sine_info = integrate_component("sin")
    integral = cosine_value - phase_sign * sine_value
    estimated_error = cosine_error + sine_error
    if estimated_error * discount_scale > max(
        10.0 * config.absolute_tolerance,
        10.0 * config.relative_tolerance * abs(integral * discount_scale),
    ):
        raise VGPricingError(
            "Carr-Madan accumulated integration error exceeds tolerance"
        )
    direct_price = k * math.exp(-rd * t) * integral / math.pi
    parity = s * math.exp(-rf * t) - k * math.exp(-rd * t)
    if direct_side == "call":
        price = direct_price if kind == "call" else direct_price - parity
    else:
        price = direct_price if kind == "put" else direct_price + parity
    lower, upper, _ = _price_bounds(
        np.asarray([s]),
        np.asarray([k]),
        np.asarray([t]),
        np.asarray([rd]),
        np.asarray([rf]),
        np.asarray([kind]),
    )
    corrected, correction = _enforce_bounds(
        np.asarray([price]),
        lower,
        upper,
        tolerance=config.bound_tolerance,
        label="Carr-Madan price",
    )
    diagnostics = OracleDiagnostics(
        alpha=alpha,
        damping_moment_order=alpha + 1.0,
        damping_moment_margin=moment_margin,
        directly_integrated_side=direct_side,
        integration_mode=(
            "adaptive_qawf"
            if use_oscillatory_quadrature
            else "adaptive_nonoscillatory_limit"
        ),
        estimated_integral_error=float(estimated_error),
        function_evaluations=int(
            cosine_info.get("neval", 0) + sine_info.get("neval", 0)
        ),
        subintervals=int(
            cosine_info.get("last", 0) + sine_info.get("last", 0)
        ),
        fourier_cycles=int(
            max(cosine_info.get("lst", 0), sine_info.get("lst", 0))
        ),
        bound_correction=correction,
    )
    if return_diagnostics:
        return float(corrected[0]), diagnostics
    return float(corrected[0])
