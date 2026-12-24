"""Variance Gamma pricing with an observed forward as input.

The version-3 convention is

``S_T = F * exp(omega*T + X_T)``

with domestic discount factor ``D_d = exp(-r_d*T)``, so

``C - P = D_d * (F - K)``.

FBIL spot and the US rate are not inputs here. The COS pricer and the
adaptive Carr--Madan reference pricer from the version-2 module are reused
through the substitution ``spot=F, foreign_rate=domestic_rate``. With that
substitution the version-2 carry is zero, the characteristic-function
location is ``log(F)+omega*T``, and discounted parity equals the forward
parity above. Spot is not reconstructed and covered interest parity is not
used.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.special import ndtr

from options_study.models.vg_pricing import (
    COSConfig,
    COSPricingDiagnostics,
    OracleConfig,
    OracleDiagnostics,
    VGCumulants,
    VGPricingError,
    carr_madan_vg_price,
    cos_vg_prices,
    validate_vg_parameters,
    vg_admissibility_margin,
    vg_moment_margin,
    vg_omega,
)


def _broadcast_forward_inputs(
    forward: Any,
    strike: Any,
    maturity: Any,
    domestic_rate: Any,
) -> tuple[tuple[int, ...], tuple[np.ndarray, ...]]:
    arrays = np.broadcast_arrays(
        np.asarray(forward, dtype=float),
        np.asarray(strike, dtype=float),
        np.asarray(maturity, dtype=float),
        np.asarray(domestic_rate, dtype=float),
    )
    shape = arrays[0].shape
    flattened = tuple(
        np.asarray(array, dtype=float).reshape(-1) for array in arrays
    )
    forward_flat, strike_flat, maturity_flat, domestic_flat = flattened
    if not np.isfinite(
        np.vstack(flattened)
    ).all():
        raise VGPricingError("forward market inputs must all be finite")
    if np.any(forward_flat <= 0.0):
        raise VGPricingError("pricing forward must be positive")
    if np.any(strike_flat <= 0.0):
        raise VGPricingError("strike must be positive")
    if np.any(maturity_flat < 0.0):
        raise VGPricingError("maturity must be nonnegative")
    return shape, flattened


def _normalise_option_types(
    option_type: Any,
    shape: tuple[int, ...],
) -> np.ndarray:
    labels = np.asarray(option_type, dtype=object)
    try:
        labels = np.broadcast_to(labels, shape)
    except ValueError as exc:
        raise VGPricingError(
            "option_type cannot be broadcast to the forward-input shape"
        ) from exc
    normalised = np.char.upper(np.char.strip(labels.astype(str))).reshape(-1)
    calls = np.isin(normalised, ("C", "CALL", "CE"))
    puts = np.isin(normalised, ("P", "PUT", "PE"))
    if not np.all(calls | puts):
        invalid = sorted(set(normalised[~(calls | puts)].tolist()))
        raise VGPricingError(f"invalid option type labels: {invalid}")
    return np.where(calls, "call", "put")


def forward_vg_log_characteristic(
    u: Any,
    forward: Any,
    maturity: Any,
    sigma: float,
    theta: float,
    nu: float,
    *,
    admissibility_buffer: float = 0.0,
) -> Any:
    """Return the characteristic function of ``log(S_T)``.

    ``phi(u) = exp(i*u*(log(F)+omega*T)) *
    (1-i*theta*nu*u+0.5*sigma^2*nu*u^2)^(-T/nu)``.
    In particular, ``phi(0)=1`` and ``phi(-i)=F``.
    """

    validate_vg_parameters(
        sigma,
        theta,
        nu,
        admissibility_buffer=admissibility_buffer,
    )
    u_array = np.asarray(u, dtype=complex)
    forward_array = np.asarray(forward, dtype=float)
    maturity_array = np.asarray(maturity, dtype=float)
    if (
        not np.isfinite(forward_array).all()
        or not np.isfinite(maturity_array).all()
        or np.any(forward_array <= 0.0)
        or np.any(maturity_array < 0.0)
    ):
        raise VGPricingError(
            "invalid forward characteristic-function inputs"
        )
    omega = vg_omega(
        sigma,
        theta,
        nu,
        admissibility_buffer=admissibility_buffer,
    )
    location = np.log(forward_array) + omega * maturity_array
    log_base = np.log1p(
        -1j * theta * nu * u_array
        + 0.5 * sigma * sigma * nu * u_array * u_array
    )
    value = np.exp(
        1j * u_array * location - (maturity_array / nu) * log_base
    )
    if not np.isfinite(value.real).all() or not np.isfinite(value.imag).all():
        raise VGPricingError(
            "non-finite forward VG characteristic-function value"
        )
    return complex(value) if value.ndim == 0 else value


def forward_vg_log_moneyness_characteristic(
    u: Any,
    forward: Any,
    strike: Any,
    maturity: Any,
    sigma: float,
    theta: float,
    nu: float,
    *,
    admissibility_buffer: float = 0.0,
) -> Any:
    """Return the characteristic function of ``log(S_T/K)``."""

    value = forward_vg_log_characteristic(
        u,
        forward,
        maturity,
        sigma,
        theta,
        nu,
        admissibility_buffer=admissibility_buffer,
    )
    strike_array = np.asarray(strike, dtype=float)
    if not np.isfinite(strike_array).all() or np.any(strike_array <= 0.0):
        raise VGPricingError("strike must be finite and positive")
    shifted = np.asarray(value) * np.exp(
        -1j * np.asarray(u) * np.log(strike_array)
    )
    return complex(shifted) if shifted.ndim == 0 else shifted


def forward_vg_log_moneyness_cumulants(
    forward: Any,
    strike: Any,
    maturity: Any,
    sigma: float,
    theta: float,
    nu: float,
    *,
    admissibility_buffer: float = 0.0,
) -> VGCumulants:
    """Return analytic c1, c2 and c4 for ``log(S_T/K)``."""

    validate_vg_parameters(
        sigma,
        theta,
        nu,
        admissibility_buffer=admissibility_buffer,
    )
    forward_array, strike_array, maturity_array = np.broadcast_arrays(
        np.asarray(forward, dtype=float),
        np.asarray(strike, dtype=float),
        np.asarray(maturity, dtype=float),
    )
    _broadcast_forward_inputs(
        forward_array,
        strike_array,
        maturity_array,
        np.zeros_like(maturity_array),
    )
    omega = vg_omega(
        sigma,
        theta,
        nu,
        admissibility_buffer=admissibility_buffer,
    )
    c1 = (
        np.log(forward_array / strike_array)
        + maturity_array * (omega + theta)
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


def forward_option_bounds(
    forward: Any,
    strike: Any,
    maturity: Any,
    domestic_rate: Any,
    option_type: Any,
) -> tuple[Any, Any, Any]:
    """Return lower bound, upper bound and forward-parity value."""

    shape, flattened = _broadcast_forward_inputs(
        forward,
        strike,
        maturity,
        domestic_rate,
    )
    forward_flat, strike_flat, maturity_flat, domestic_flat = flattened
    kinds = _normalise_option_types(option_type, shape)
    discount = np.exp(-domestic_flat * maturity_flat)
    parity = discount * (forward_flat - strike_flat)
    calls = kinds == "call"
    lower = np.where(
        calls,
        np.maximum(parity, 0.0),
        np.maximum(-parity, 0.0),
    )
    upper = np.where(
        calls,
        discount * forward_flat,
        discount * strike_flat,
    )
    outputs: list[Any] = []
    for value in (lower, upper, parity):
        reshaped = value.reshape(shape)
        outputs.append(float(reshaped) if reshaped.ndim == 0 else reshaped)
    return tuple(outputs)


def _expiry_prices(
    forward: np.ndarray,
    strike: np.ndarray,
    kinds: np.ndarray,
) -> np.ndarray:
    return np.where(
        kinds == "call",
        np.maximum(forward - strike, 0.0),
        np.maximum(strike - forward, 0.0),
    )


def cos_forward_vg_prices(
    forward: Any,
    strike: Any,
    maturity: Any,
    domestic_rate: Any,
    option_type: Any,
    sigma: float,
    theta: float,
    nu: float,
    *,
    config: COSConfig | None = None,
    return_diagnostics: bool = False,
) -> Any:
    """Price European options from an observed forward.

    Rows with positive maturity use the COS pricer with the zero-carry
    substitution described in the module docstring. Rows at expiry return
    intrinsic value. Negative maturities, invalid parameters, non-finite prices
    and bound violations beyond tolerance raise errors.
    """

    config = config or COSConfig()
    config.validate()
    validate_vg_parameters(
        sigma,
        theta,
        nu,
        admissibility_buffer=config.admissibility_buffer,
    )
    shape, flattened = _broadcast_forward_inputs(
        forward,
        strike,
        maturity,
        domestic_rate,
    )
    forward_flat, strike_flat, maturity_flat, domestic_flat = flattened
    kinds = _normalise_option_types(option_type, shape)
    prices = np.empty(len(forward_flat), dtype=float)
    positive = maturity_flat > 0.0
    expiry = ~positive
    if np.any(expiry):
        prices[expiry] = _expiry_prices(
            forward_flat[expiry],
            strike_flat[expiry],
            kinds[expiry],
        )

    underlying_diagnostics: COSPricingDiagnostics | None = None
    if np.any(positive):
        priced, underlying_diagnostics = cos_vg_prices(
            forward_flat[positive],
            strike_flat[positive],
            maturity_flat[positive],
            domestic_flat[positive],
            domestic_flat[positive],
            kinds[positive],
            sigma,
            theta,
            nu,
            config=config,
            return_diagnostics=True,
        )
        prices[positive] = np.asarray(priced, dtype=float)
    if not np.isfinite(prices).all():
        raise VGPricingError("forward COS pricing produced a non-finite value")

    lower, upper, _ = forward_option_bounds(
        forward_flat,
        strike_flat,
        maturity_flat,
        domestic_flat,
        kinds,
    )
    lower_array = np.asarray(lower, dtype=float)
    upper_array = np.asarray(upper, dtype=float)
    maximum_violation = float(
        max(
            np.max(lower_array - prices, initial=-np.inf),
            np.max(prices - upper_array, initial=-np.inf),
            0.0,
        )
    )
    if maximum_violation > config.bound_tolerance:
        raise VGPricingError(
            "forward COS price violates an option bound by "
            f"{maximum_violation:.16g}"
        )

    if underlying_diagnostics is None:
        diagnostics = COSPricingDiagnostics(
            terms=config.terms,
            truncation_l=config.truncation_l,
            price_count=len(prices),
            direct_call_count=0,
            direct_put_count=0,
            minimum_interval_width=0.0,
            maximum_interval_width=0.0,
            maximum_bound_correction=0.0,
            maximum_parity_residual=0.0,
        )
    else:
        diagnostics = COSPricingDiagnostics(
            terms=underlying_diagnostics.terms,
            truncation_l=underlying_diagnostics.truncation_l,
            price_count=len(prices),
            direct_call_count=underlying_diagnostics.direct_call_count,
            direct_put_count=underlying_diagnostics.direct_put_count,
            minimum_interval_width=(
                0.0
                if np.any(expiry)
                else underlying_diagnostics.minimum_interval_width
            ),
            maximum_interval_width=(
                underlying_diagnostics.maximum_interval_width
            ),
            maximum_bound_correction=(
                underlying_diagnostics.maximum_bound_correction
            ),
            maximum_parity_residual=0.0,
        )
    reshaped = prices.reshape(shape)
    result: Any = float(reshaped) if reshaped.ndim == 0 else reshaped
    if return_diagnostics:
        return result, diagnostics
    return result


def black_forward_prices(
    forward: Any,
    strike: Any,
    maturity: Any,
    domestic_rate: Any,
    option_type: Any,
    volatility: float,
) -> Any:
    """Return Black/Garman--Kohlhagen prices in forward convention."""

    if not math.isfinite(volatility) or volatility <= 0.0:
        raise VGPricingError("volatility must be finite and positive")
    shape, flattened = _broadcast_forward_inputs(
        forward,
        strike,
        maturity,
        domestic_rate,
    )
    forward_flat, strike_flat, maturity_flat, domestic_flat = flattened
    kinds = _normalise_option_types(option_type, shape)
    prices = _expiry_prices(forward_flat, strike_flat, kinds)
    positive = maturity_flat > 0.0
    if np.any(positive):
        root_t = np.sqrt(maturity_flat[positive])
        d1 = (
            np.log(forward_flat[positive] / strike_flat[positive])
            + 0.5 * volatility * volatility * maturity_flat[positive]
        ) / (volatility * root_t)
        d2 = d1 - volatility * root_t
        discount = np.exp(
            -domestic_flat[positive] * maturity_flat[positive]
        )
        calls = discount * (
            forward_flat[positive] * ndtr(d1)
            - strike_flat[positive] * ndtr(d2)
        )
        puts = discount * (
            strike_flat[positive] * ndtr(-d2)
            - forward_flat[positive] * ndtr(-d1)
        )
        prices[positive] = np.where(
            kinds[positive] == "call", calls, puts
        )
    if not np.isfinite(prices).all():
        raise VGPricingError("Black forward price is non-finite")
    reshaped = prices.reshape(shape)
    return float(reshaped) if reshaped.ndim == 0 else reshaped


def carr_madan_forward_vg_price(
    forward: float,
    strike: float,
    maturity: float,
    domestic_rate: float,
    option_type: Any,
    sigma: float,
    theta: float,
    nu: float,
    *,
    config: OracleConfig | None = None,
    return_diagnostics: bool = False,
) -> Any:
    """Price one option with the adaptive Carr--Madan reference pricer."""

    config = config or OracleConfig()
    config.validate()
    shape, flattened = _broadcast_forward_inputs(
        forward,
        strike,
        maturity,
        domestic_rate,
    )
    if shape != ():
        raise VGPricingError(
            "forward Carr-Madan oracle accepts scalar inputs only"
        )
    forward_value, strike_value, maturity_value, domestic_value = (
        float(array[0]) for array in flattened
    )
    kind = str(_normalise_option_types(option_type, shape)[0])
    validate_vg_parameters(
        sigma,
        theta,
        nu,
        admissibility_buffer=config.moment_safety_margin,
    )
    if maturity_value == 0.0:
        price = float(
            _expiry_prices(
                np.asarray([forward_value]),
                np.asarray([strike_value]),
                np.asarray([kind]),
            )[0]
        )
        diagnostics = OracleDiagnostics(
            alpha=float("nan"),
            damping_moment_order=float("nan"),
            damping_moment_margin=float("nan"),
            directly_integrated_side="analytic",
            integration_mode="analytic_expiry",
            estimated_integral_error=0.0,
            function_evaluations=0,
            subintervals=0,
            fourier_cycles=0,
            bound_correction=0.0,
        )
        if return_diagnostics:
            return price, diagnostics
        return price

    result = carr_madan_vg_price(
        forward_value,
        strike_value,
        maturity_value,
        domestic_value,
        domestic_value,
        kind,
        sigma,
        theta,
        nu,
        config=config,
        return_diagnostics=return_diagnostics,
    )
    return result


__all__ = [
    "COSConfig",
    "COSPricingDiagnostics",
    "OracleConfig",
    "OracleDiagnostics",
    "VGCumulants",
    "VGPricingError",
    "black_forward_prices",
    "carr_madan_forward_vg_price",
    "cos_forward_vg_prices",
    "forward_option_bounds",
    "forward_vg_log_characteristic",
    "forward_vg_log_moneyness_characteristic",
    "forward_vg_log_moneyness_cumulants",
    "validate_vg_parameters",
    "vg_admissibility_margin",
    "vg_moment_margin",
    "vg_omega",
]
