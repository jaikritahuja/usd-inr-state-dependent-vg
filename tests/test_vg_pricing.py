"""Mathematical and numerical tests for the Standard VG v2 pricer."""

from __future__ import annotations

import math

import numpy as np
import pytest

from options_study.models.vg_pricing import (
    COSConfig,
    OracleConfig,
    VGPricingError,
    carr_madan_vg_price,
    cos_vg_prices,
    garman_kohlhagen_prices,
    validate_vg_parameters,
    vg_admissibility_margin,
    vg_log_moneyness_characteristic,
    vg_log_moneyness_cumulants,
    vg_log_price_characteristic,
    vg_moment_margin,
    vg_omega,
)
from options_study.models.vg_validation import run_vg_pricer_validation


PRODUCTION_COS = COSConfig(
    terms=8192,
    truncation_l=10.0,
    bound_tolerance=1.0e-9,
    chunk_size=64,
)
TIGHTER_COS = COSConfig(
    terms=16384,
    truncation_l=10.0,
    bound_tolerance=1.0e-9,
    chunk_size=64,
)
WIDER_COS = COSConfig(
    terms=8192,
    truncation_l=12.0,
    bound_tolerance=1.0e-9,
    chunk_size=64,
)


def _validation_cases() -> list[dict[str, float | str]]:
    cases: list[dict[str, float | str]] = []

    def extend(
        name: str,
        *,
        spot: float,
        maturity: float,
        domestic_rate: float,
        foreign_rate: float,
        sigma: float,
        theta: float,
        nu: float,
        forward_ratios: tuple[float, ...],
    ) -> None:
        forward = spot * math.exp(
            (domestic_rate - foreign_rate) * maturity
        )
        for ratio in forward_ratios:
            cases.append(
                {
                    "name": name,
                    "spot": spot,
                    "strike": forward * ratio,
                    "maturity": maturity,
                    "domestic_rate": domestic_rate,
                    "foreign_rate": foreign_rate,
                    "sigma": sigma,
                    "theta": theta,
                    "nu": nu,
                }
            )

    extend(
        "seven_day_low_sigma",
        spot=82.5,
        maturity=7 / 365,
        domestic_rate=0.065,
        foreign_rate=0.052,
        sigma=0.12,
        theta=-0.05,
        nu=0.20,
        forward_ratios=(0.94, 1.00, 1.06),
    )
    extend(
        "positive_theta",
        spot=82.5,
        maturity=30 / 365,
        domestic_rate=0.065,
        foreign_rate=0.052,
        sigma=0.12,
        theta=0.14,
        nu=0.20,
        forward_ratios=(0.95, 1.05),
    )
    extend(
        "moderate_sigma_nu",
        spot=82.5,
        maturity=60 / 365,
        domestic_rate=0.065,
        foreign_rate=0.052,
        sigma=0.25,
        theta=-0.25,
        nu=0.80,
        forward_ratios=(0.90, 1.10),
    )
    extend(
        "large_nu",
        spot=82.5,
        maturity=90 / 365,
        domestic_rate=0.065,
        foreign_rate=0.052,
        sigma=0.18,
        theta=-0.10,
        nu=2.00,
        forward_ratios=(0.90, 1.00, 1.10),
    )
    extend(
        "near_admissibility_boundary",
        spot=82.5,
        maturity=90 / 365,
        domestic_rate=0.065,
        foreign_rate=0.052,
        sigma=0.20,
        theta=1.88,
        nu=0.50,
        forward_ratios=(0.95, 1.00, 1.05),
    )
    cases.append(
        {
            "name": "legacy_worst_case_style",
            "spot": 82.94,
            "strike": 82.25,
            "maturity": 7 / 365,
            "domestic_rate": 0.065,
            "foreign_rate": 0.052,
            "sigma": 0.12,
            "theta": -0.05,
            "nu": 0.20,
        }
    )
    return cases


def _cos(case: dict[str, float | str], option_type: str, config: COSConfig) -> float:
    return float(
        cos_vg_prices(
            case["spot"],
            case["strike"],
            case["maturity"],
            case["domestic_rate"],
            case["foreign_rate"],
            option_type,
            case["sigma"],
            case["theta"],
            case["nu"],
            config=config,
        )
    )


def _oracle(case: dict[str, float | str], option_type: str) -> float:
    return float(
        carr_madan_vg_price(
            float(case["spot"]),
            float(case["strike"]),
            float(case["maturity"]),
            float(case["domestic_rate"]),
            float(case["foreign_rate"]),
            option_type,
            float(case["sigma"]),
            float(case["theta"]),
            float(case["nu"]),
        )
    )


def test_characteristic_function_normalisation_and_martingale() -> None:
    parameter_sets = [
        (0.12, -0.05, 0.20),
        (0.12, 0.14, 0.20),
        (0.25, -0.25, 0.80),
        (0.20, 1.88, 0.50),
    ]
    for sigma, theta, nu in parameter_sets:
        phi_zero = vg_log_price_characteristic(
            0.0,
            82.94,
            7 / 365,
            0.065,
            0.052,
            sigma,
            theta,
            nu,
        )
        phi_minus_i = vg_log_price_characteristic(
            -1j,
            82.94,
            7 / 365,
            0.065,
            0.052,
            sigma,
            theta,
            nu,
        )
        expected = 82.94 * math.exp((0.065 - 0.052) * 7 / 365)
        assert phi_zero == pytest.approx(1.0 + 0.0j, abs=2.0e-14)
        assert phi_minus_i == pytest.approx(expected, rel=2.0e-13)

        frequencies = np.array([0.1, 1.0, 7.0])
        positive = vg_log_moneyness_characteristic(
            frequencies,
            82.94,
            82.25,
            7 / 365,
            0.065,
            0.052,
            sigma,
            theta,
            nu,
        )
        negative = vg_log_moneyness_characteristic(
            -frequencies,
            82.94,
            82.25,
            7 / 365,
            0.065,
            0.052,
            sigma,
            theta,
            nu,
        )
        np.testing.assert_allclose(negative, np.conjugate(positive), atol=2e-14)


def test_cumulants_match_formula_and_numerical_cf_derivatives() -> None:
    spot = 82.0
    strike = 83.0
    maturity = 0.20
    domestic_rate = 0.06
    foreign_rate = 0.05
    sigma = 0.20
    theta = -0.12
    nu = 0.70
    cumulants = vg_log_moneyness_cumulants(
        spot,
        strike,
        maturity,
        domestic_rate,
        foreign_rate,
        sigma,
        theta,
        nu,
    )
    omega = math.log1p(-nu * (theta + 0.5 * sigma**2)) / nu
    assert cumulants.c1 == pytest.approx(
        math.log(spot / strike)
        + maturity * (domestic_rate - foreign_rate + omega + theta),
        rel=0,
        abs=2e-15,
    )
    assert cumulants.c2 == pytest.approx(
        maturity * (sigma**2 + theta**2 * nu),
        rel=0,
        abs=2e-15,
    )
    assert cumulants.c4 == pytest.approx(
        maturity
        * (
            3 * sigma**4 * nu
            + 12 * sigma**2 * theta**2 * nu**2
            + 6 * theta**4 * nu**3
        ),
        rel=0,
        abs=2e-15,
    )

    radius = 0.10
    point_count = 256
    indices = np.arange(point_count)
    angles = 2.0 * np.pi * indices / point_count
    derivative_points = radius * np.exp(1j * angles)
    log_mgf = np.log(
        vg_log_moneyness_characteristic(
            -1j * derivative_points,
            spot,
            strike,
            maturity,
            domestic_rate,
            foreign_rate,
            sigma,
            theta,
            nu,
        )
    )
    numerical = {}
    for order in (1, 2, 4):
        taylor_coefficient = np.mean(
            log_mgf * np.exp(-1j * order * angles)
        ) / radius**order
        numerical[order] = math.factorial(order) * taylor_coefficient
    assert numerical[1].real == pytest.approx(cumulants.c1, abs=2e-12)
    assert numerical[2].real == pytest.approx(cumulants.c2, abs=2e-11)
    assert numerical[4].real == pytest.approx(cumulants.c4, abs=2e-10)
    assert max(abs(value.imag) for value in numerical.values()) <= 2e-11


def test_production_cos_matches_independent_adaptive_oracle() -> None:
    errors = []
    for case in _validation_cases():
        for option_type in ("CE", "PE"):
            errors.append(
                abs(
                    _cos(case, option_type, PRODUCTION_COS)
                    - _oracle(case, option_type)
                )
            )
    assert max(errors) <= 2.5e-5


def test_production_cos_is_converged_in_order_and_truncation() -> None:
    order_differences = []
    truncation_differences = []
    for case in _validation_cases():
        production = _cos(case, "CE", PRODUCTION_COS)
        order_differences.append(
            abs(production - _cos(case, "CE", TIGHTER_COS))
        )
        truncation_differences.append(
            abs(production - _cos(case, "CE", WIDER_COS))
        )
    assert max(order_differences) <= 2.5e-5
    assert max(truncation_differences) <= 2.5e-5


def test_brownian_limit_converges_to_garman_kohlhagen() -> None:
    arguments = (82.0, 83.0, 60 / 365, 0.065, 0.052, "CE")
    volatility = 0.20
    benchmark = garman_kohlhagen_prices(*arguments, volatility)
    errors = []
    for nu in (1.0e-3, 1.0e-4, 1.0e-5, 1.0e-6):
        price = cos_vg_prices(
            *arguments,
            volatility,
            -0.05,
            nu,
            config=PRODUCTION_COS,
        )
        errors.append(abs(price - benchmark))
    assert all(later < earlier for earlier, later in zip(errors, errors[1:]))
    assert errors[-1] <= 2.5e-6


def test_vector_scalar_parity_bounds_and_determinism() -> None:
    spot = np.array([82.0, 82.0, 82.0])
    strike = np.array([78.0, 82.0, 88.0])
    maturity = np.array([7 / 365, 30 / 365, 90 / 365])
    domestic = np.array([0.065, 0.065, 0.065])
    foreign = np.array([0.052, 0.052, 0.052])
    parameters = (0.18, -0.08, 0.50)
    calls = cos_vg_prices(
        spot,
        strike,
        maturity,
        domestic,
        foreign,
        np.array(["CE", "CALL", "C"]),
        *parameters,
        config=PRODUCTION_COS,
    )
    puts = cos_vg_prices(
        spot,
        strike,
        maturity,
        domestic,
        foreign,
        np.array(["PE", "PUT", "P"]),
        *parameters,
        config=PRODUCTION_COS,
    )
    scalar_calls = np.array(
        [
            cos_vg_prices(
                spot[index],
                strike[index],
                maturity[index],
                domestic[index],
                foreign[index],
                "CE",
                *parameters,
                config=PRODUCTION_COS,
            )
            for index in range(3)
        ]
    )
    np.testing.assert_allclose(calls, scalar_calls, rtol=0.0, atol=1.0e-14)
    repeated = cos_vg_prices(
        spot,
        strike,
        maturity,
        domestic,
        foreign,
        np.array(["CE", "CALL", "C"]),
        *parameters,
        config=PRODUCTION_COS,
    )
    np.testing.assert_array_equal(calls, repeated)

    discounted_spot = spot * np.exp(-foreign * maturity)
    discounted_strike = strike * np.exp(-domestic * maturity)
    parity = discounted_spot - discounted_strike
    assert np.max(np.abs(calls - puts - parity)) <= 1.0e-12
    assert np.all(calls >= np.maximum(parity, 0.0) - 1.0e-12)
    assert np.all(calls <= discounted_spot + 1.0e-12)
    assert np.all(puts >= np.maximum(-parity, 0.0) - 1.0e-12)
    assert np.all(puts <= discounted_strike + 1.0e-12)


def test_invalid_parameters_inputs_and_numerical_failures_are_not_clipped() -> None:
    assert vg_admissibility_margin(0.2, 1.98, 0.5) == pytest.approx(0.0)
    with pytest.raises(VGPricingError, match="admissibility"):
        validate_vg_parameters(0.2, 1.981, 0.5)
    with pytest.raises(VGPricingError, match="spot"):
        cos_vg_prices(0.0, 82.0, 30 / 365, 0.06, 0.05, "CE", 0.2, 0, 0.2)
    with pytest.raises(VGPricingError, match="option type"):
        cos_vg_prices(82.0, 82.0, 30 / 365, 0.06, 0.05, "X", 0.2, 0, 0.2)
    with pytest.raises(ValueError, match="terms"):
        COSConfig(terms=1).validate()
    with pytest.raises(VGPricingError, match="bound"):
        cos_vg_prices(
            82.5,
            90.0,
            7 / 365,
            0.065,
            0.052,
            "PE",
            0.12,
            -0.05,
            0.20,
            config=COSConfig(terms=2, truncation_l=1.0),
        )
    with pytest.raises(VGPricingError, match="damping"):
        carr_madan_vg_price(
            82.0,
            90.0,
            30 / 365,
            0.06,
            0.05,
            "CE",
            0.2,
            1.979,
            0.5,
            config=OracleConfig(minimum_alpha=0.01),
        )


def test_omega_and_moment_margin_are_explicit() -> None:
    sigma, theta, nu = 0.12, -0.05, 0.20
    margin = validate_vg_parameters(sigma, theta, nu)
    assert margin == pytest.approx(
        1.0 - theta * nu - 0.5 * sigma**2 * nu
    )
    assert vg_omega(sigma, theta, nu) == pytest.approx(
        math.log(margin) / nu,
        rel=2e-15,
    )
    assert vg_moment_margin(1.0, sigma, theta, nu) == pytest.approx(margin)


def test_full_validation_grid_and_required_candidate_sweep_pass() -> None:
    validation = run_vg_pricer_validation()
    assert validation.summary["overall_validation_pass"] is True
    assert validation.summary["validation_grid_rows"] == 26
    assert validation.summary["candidate_configuration_rows"] == 416
    assert validation.summary["candidate_configurations_evaluated"] == 16
    assert (
        validation.summary["candidate_configurations_meeting_tolerance"] == 0
    )
    assert (
        validation.summary["maximum_cos_oracle_absolute_error"]
        <= 2.5e-5
    )
    assert (
        validation.summary["maximum_production_configuration_change"]
        <= 2.5e-5
    )
    assert validation.summary["maximum_parity_residual"] <= 1.0e-9
    assert validation.summary["maximum_bound_violation"] <= 1.0e-9


def test_oracle_uses_stable_adaptive_limit_for_near_zero_phase() -> None:
    arguments = (
        83.3282,
        83.375,
        0.0739726027397,
        0.068806441342,
        0.0536387476397,
        "CE",
        0.029551078401669491,
        0.0070925965280891302,
        0.11503143122625026,
    )
    oracle, diagnostics = carr_madan_vg_price(
        *arguments,
        return_diagnostics=True,
    )
    production = cos_vg_prices(*arguments, config=PRODUCTION_COS)
    assert diagnostics.integration_mode == "adaptive_nonoscillatory_limit"
    assert abs(production - oracle) <= 2.5e-5
