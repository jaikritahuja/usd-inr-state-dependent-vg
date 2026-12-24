"""Numerical tests for the forward-input VG pricer."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from options_study.models.vg_forward_pricing import (
    COSConfig,
    VGPricingError,
    black_forward_prices,
    carr_madan_forward_vg_price,
    cos_forward_vg_prices,
    forward_option_bounds,
    forward_vg_log_characteristic,
    forward_vg_log_moneyness_characteristic,
    forward_vg_log_moneyness_cumulants,
)
from options_study.models.vg_forward_validation import (
    COS_ORACLE_TOLERANCE,
    run_forward_vg_validation,
)

from options_study.paths import PROJECT_ROOT  # noqa: E402
PRIMARY_PANEL = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "validated_v3"
    / "usdinr_option_primary_liquid_otm_v3.csv"
)
PRODUCTION_COS = COSConfig(terms=8192, truncation_l=10.0)


def test_forward_characteristic_martingale_and_cumulants() -> None:
    forward = 83.25
    strike = 82.75
    maturity = 37.0 / 365.0
    sigma = 0.20
    theta = -0.12
    nu = 0.70
    phi_zero = forward_vg_log_characteristic(
        0.0, forward, maturity, sigma, theta, nu
    )
    phi_minus_i = forward_vg_log_characteristic(
        -1j, forward, maturity, sigma, theta, nu
    )
    assert phi_zero == pytest.approx(1.0 + 0.0j, abs=2.0e-14)
    assert phi_minus_i == pytest.approx(forward, rel=2.0e-13)

    cumulants = forward_vg_log_moneyness_cumulants(
        forward, strike, maturity, sigma, theta, nu
    )
    omega = math.log1p(-nu * (theta + 0.5 * sigma**2)) / nu
    assert cumulants.c1 == pytest.approx(
        math.log(forward / strike) + maturity * (omega + theta),
        abs=2.0e-15,
    )
    assert cumulants.c2 == pytest.approx(
        maturity * (sigma**2 + theta**2 * nu), abs=2.0e-15
    )
    assert cumulants.c4 == pytest.approx(
        maturity
        * (
            3.0 * sigma**4 * nu
            + 12.0 * sigma**2 * theta**2 * nu**2
            + 6.0 * theta**4 * nu**3
        ),
        abs=2.0e-15,
    )

    radius = 0.10
    point_count = 256
    angles = 2.0 * np.pi * np.arange(point_count) / point_count
    derivative_points = radius * np.exp(1j * angles)
    log_mgf = np.log(
        forward_vg_log_moneyness_characteristic(
            -1j * derivative_points,
            forward,
            strike,
            maturity,
            sigma,
            theta,
            nu,
        )
    )
    numerical: dict[int, complex] = {}
    for order in (1, 2, 4):
        coefficient = np.mean(
            log_mgf * np.exp(-1j * order * angles)
        ) / radius**order
        numerical[order] = math.factorial(order) * coefficient
    assert numerical[1].real == pytest.approx(cumulants.c1, abs=2.0e-12)
    assert numerical[2].real == pytest.approx(cumulants.c2, abs=2.0e-11)
    assert numerical[4].real == pytest.approx(cumulants.c4, abs=2.0e-10)
    assert max(abs(value.imag) for value in numerical.values()) <= 2.0e-11


def test_forward_vector_scalar_parity_bounds_and_expiry() -> None:
    forward = np.array([83.0, 83.0, 83.0])
    strike = np.array([78.0, 83.0, 88.0])
    maturity = np.array([7.0 / 365.0, 30.0 / 365.0, 90.0 / 365.0])
    domestic = np.repeat(0.065, 3)
    parameters = (0.18, -0.08, 0.50)
    calls = cos_forward_vg_prices(
        forward,
        strike,
        maturity,
        domestic,
        np.array(["CE", "CALL", "C"]),
        *parameters,
        config=PRODUCTION_COS,
    )
    puts = cos_forward_vg_prices(
        forward,
        strike,
        maturity,
        domestic,
        np.array(["PE", "PUT", "P"]),
        *parameters,
        config=PRODUCTION_COS,
    )
    scalar = np.array(
        [
            cos_forward_vg_prices(
                forward[index],
                strike[index],
                maturity[index],
                domestic[index],
                "call",
                *parameters,
                config=PRODUCTION_COS,
            )
            for index in range(3)
        ]
    )
    np.testing.assert_allclose(calls, scalar, rtol=0.0, atol=1.0e-14)
    _, _, parity = forward_option_bounds(
        forward, strike, maturity, domestic, "call"
    )
    assert np.max(np.abs(calls - puts - parity)) <= 1.0e-12
    call_lower, call_upper, _ = forward_option_bounds(
        forward, strike, maturity, domestic, "call"
    )
    put_lower, put_upper, _ = forward_option_bounds(
        forward, strike, maturity, domestic, "put"
    )
    assert np.all(calls >= call_lower - 1.0e-12)
    assert np.all(calls <= call_upper + 1.0e-12)
    assert np.all(puts >= put_lower - 1.0e-12)
    assert np.all(puts <= put_upper + 1.0e-12)
    expiry = cos_forward_vg_prices(
        np.array([82.0, 82.0]),
        np.array([81.0, 83.0]),
        0.0,
        0.065,
        np.array(["call", "put"]),
        *parameters,
        config=PRODUCTION_COS,
    )
    np.testing.assert_array_equal(expiry, np.array([1.0, 1.0]))


def test_forward_cos_matches_adaptive_oracle_and_convergence_gate() -> None:
    panel = pd.read_csv(PRIMARY_PANEL, low_memory=False)
    run = run_forward_vg_validation(panel)
    assert run.summary["overall_validation_pass"] is True
    assert run.selected_config.terms == 8192
    assert run.selected_config.truncation_l == 10.0
    assert (
        run.summary["maximum_cos_oracle_absolute_error"]
        <= COS_ORACLE_TOLERANCE
    )
    assert (
        run.summary["maximum_difference_vs_n16384_same_l"]
        <= COS_ORACLE_TOLERANCE
    )
    assert (
        run.summary["maximum_difference_vs_same_n_wider_l"]
        <= COS_ORACLE_TOLERANCE
    )
    assert run.summary["maximum_parity_residual"] <= 1.0e-9
    assert run.summary["maximum_bound_violation"] <= 1.0e-9
    assert run.summary["brownian_errors_strictly_decrease"] is True
    assert (
        run.summary["brownian_smallest_nu_maximum_absolute_error"]
        <= 2.5e-6
    )
    passing = run.configuration_summary.loc[
        run.configuration_summary["passes_all_gates"]
    ]
    assert passing[["terms", "truncation_l"]].to_dict(
        orient="records"
    ) == [{"terms": 8192, "truncation_l": 10.0}]


def test_forward_brownian_limit_and_oracle_directly() -> None:
    arguments = (83.0, 84.0, 60.0 / 365.0, 0.065, "call")
    sigma = 0.20
    black = black_forward_prices(*arguments, sigma)
    errors = []
    for nu in (1.0e-3, 1.0e-4, 1.0e-5, 1.0e-6):
        price = cos_forward_vg_prices(
            *arguments,
            sigma,
            -0.05,
            nu,
            config=PRODUCTION_COS,
        )
        errors.append(abs(price - black))
    assert all(later < earlier for earlier, later in zip(errors, errors[1:]))
    assert errors[-1] <= 2.5e-6

    cos_price = cos_forward_vg_prices(
        82.94,
        82.25,
        7.0 / 365.0,
        0.065,
        "put",
        0.14,
        -0.20,
        0.15,
        config=PRODUCTION_COS,
    )
    oracle = carr_madan_forward_vg_price(
        82.94,
        82.25,
        7.0 / 365.0,
        0.065,
        "put",
        0.14,
        -0.20,
        0.15,
    )
    assert abs(cos_price - oracle) <= COS_ORACLE_TOLERANCE


def test_invalid_forward_inputs_and_parameters_are_hard_failures() -> None:
    arguments = (83.0, 83.0, 30.0 / 365.0, 0.065, "call")
    with pytest.raises(VGPricingError):
        cos_forward_vg_prices(
            *arguments, 0.20, 1.981, 0.50, config=PRODUCTION_COS
        )
    with pytest.raises(VGPricingError, match="forward"):
        cos_forward_vg_prices(
            -83.0,
            83.0,
            30.0 / 365.0,
            0.065,
            "call",
            0.20,
            -0.10,
            0.50,
            config=PRODUCTION_COS,
        )
    with pytest.raises(VGPricingError, match="nonnegative"):
        cos_forward_vg_prices(
            83.0,
            83.0,
            -1.0 / 365.0,
            0.065,
            "call",
            0.20,
            -0.10,
            0.50,
            config=PRODUCTION_COS,
        )
