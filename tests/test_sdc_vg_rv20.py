"""Mathematical and design tests for Normalised SDC-VG-RV20."""

from __future__ import annotations

import math
import runpy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from options_study.models.experiment_design_v3 import (
    build_rolling_design,
    load_primary_v3_panel,
)
from options_study.models.sdc_vg_rv20 import (
    RV20ClockWindow,
    SDCCalibrationConfig,
    SDCVGRV20Error,
    SDCVGParameters,
    black_sdc_forward_prices,
    carr_madan_sdc_vg_price,
    cos_sdc_vg_prices,
    deterministic_sdc_starts,
    forward_sdc_vg_log_characteristic,
    verify_nested_standard_vg,
)
from options_study.models.standard_vg_v2 import VGParameters
from options_study.models.vg_forward_pricing import (
    COSConfig,
    OracleConfig,
    cos_forward_vg_prices,
    forward_option_bounds,
)

from options_study.paths import PROJECT_ROOT  # noqa: E402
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
STANDARD_PARAMETERS_PATH = (
    PROJECT_ROOT
    / "results"
    / "standard_vg_v3_pilot"
    / "standard_vg_v3_pilot_parameters.csv"
)
STANDARD_CALIBRATION_PATH = (
    PROJECT_ROOT
    / "results"
    / "standard_vg_v3_pilot"
    / "standard_vg_v3_pilot_calibration_sample.csv"
)
STANDARD_PRICING_PATH = (
    PROJECT_ROOT
    / "results"
    / "standard_vg_v3_pilot"
    / "standard_vg_v3_pilot_pricing.csv"
)
COS_CONFIG = COSConfig(
    terms=8192,
    truncation_l=10.0,
    bound_tolerance=1.0e-9,
)
INCREMENT_CONFIG = COSConfig(
    terms=16384,
    truncation_l=10.0,
    bound_tolerance=1.0e-9,
)


@pytest.fixture(scope="module")
def panel() -> pd.DataFrame:
    """Load the comparison panel once."""

    return load_primary_v3_panel(PANEL_PATH, DAILY_STATE_PATH)


def _simple_clock_frame() -> pd.DataFrame:
    dates = pd.bdate_range("2023-01-02", periods=60)
    z = np.linspace(-2.0, 2.0, 60)
    rv20 = np.exp(-4.0 + 0.25 * z)
    return pd.DataFrame(
        {
            "trade_date": dates,
            "lag1_realised_volatility_20d": rv20,
        }
    )


def test_clock_uses_population_standardisation_and_mean_one() -> None:
    frame = _simple_clock_frame()
    window = RV20ClockWindow.from_frame(frame)
    x = np.log(frame["lag1_realised_volatility_20d"].to_numpy())

    assert window.log_rv20_mean == pytest.approx(np.mean(x), abs=1e-15)
    assert window.log_rv20_population_std == pytest.approx(
        np.std(x, ddof=0), abs=1e-15
    )
    assert np.asarray(window.training_z).mean() == pytest.approx(
        0.0, abs=2e-15
    )
    assert np.asarray(window.training_z).std(ddof=0) == pytest.approx(
        1.0, abs=2e-15
    )
    assert np.array_equal(
        window.training_clock_speeds(0.0), np.ones(60)
    )
    for beta in (-1.25, 0.8):
        speeds = window.training_clock_speeds(beta)
        assert speeds.mean() == pytest.approx(1.0, abs=2e-14)
        assert np.isfinite(speeds).all()
        assert (speeds > 0.0).all()


def test_clock_interpretation_and_training_only_test_transform() -> None:
    window = RV20ClockWindow.from_frame(_simple_clock_frame())
    beta = 0.7
    rv_at_mean = math.exp(window.log_rv20_mean)
    rv_one_sd_higher = math.exp(
        window.log_rv20_mean + window.log_rv20_population_std
    )
    speeds = window.clock_speed(
        [rv_at_mean, rv_one_sd_higher], beta
    )

    assert speeds[1] / speeds[0] == pytest.approx(
        math.exp(beta), rel=1e-14
    )
    original = window.log_normaliser(beta)
    _ = window.clock_speed([0.5], beta)
    assert window.log_normaliser(beta) == original


def test_invalid_or_degenerate_clock_states_are_hard_failures() -> None:
    frame = _simple_clock_frame()
    frame["lag1_realised_volatility_20d"] = 0.05
    with pytest.raises(SDCVGRV20Error, match="degenerate"):
        RV20ClockWindow.from_frame(frame)
    bad = _simple_clock_frame()
    bad.loc[0, "lag1_realised_volatility_20d"] = 0.0
    with pytest.raises(SDCVGRV20Error, match="positive"):
        RV20ClockWindow.from_frame(bad)


def test_process_time_is_separate_from_calendar_discount() -> None:
    arguments = {
        "forward": 83.0,
        "strike": 82.5,
        "calendar_maturity": 30.0 / 365.0,
        "domestic_rate": 0.07,
        "option_type": "call",
        "clock_speed": 2.0,
        "sigma": 0.15,
        "theta": -0.1,
        "nu": 0.2,
    }
    price = cos_sdc_vg_prices(**arguments, config=COS_CONFIG)
    undiscounted = cos_forward_vg_prices(
        arguments["forward"],
        arguments["strike"],
        arguments["clock_speed"] * arguments["calendar_maturity"],
        0.0,
        arguments["option_type"],
        arguments["sigma"],
        arguments["theta"],
        arguments["nu"],
        config=COS_CONFIG,
    )
    expected = math.exp(
        -arguments["domestic_rate"] * arguments["calendar_maturity"]
    ) * undiscounted
    incorrectly_tau_discounted = math.exp(
        -arguments["domestic_rate"]
        * arguments["clock_speed"]
        * arguments["calendar_maturity"]
    ) * undiscounted

    assert price == pytest.approx(expected, rel=0.0, abs=1e-14)
    assert abs(price - incorrectly_tau_discounted) > 1e-4


def test_state_clock_pricing_martingale_parity_bounds_and_oracle() -> None:
    for speed in (0.25, 0.5, 1.0, 2.0, 4.0):
        phi_zero = forward_sdc_vg_log_characteristic(
            0.0, 83.0, 30.0 / 365.0, speed, 0.15, -0.1, 0.2
        )
        phi_minus_i = forward_sdc_vg_log_characteristic(
            -1j, 83.0, 30.0 / 365.0, speed, 0.15, -0.1, 0.2
        )
        call = cos_sdc_vg_prices(
            83.0,
            83.25,
            30.0 / 365.0,
            0.065,
            "call",
            speed,
            0.15,
            -0.1,
            0.2,
            config=COS_CONFIG,
        )
        put = cos_sdc_vg_prices(
            83.0,
            83.25,
            30.0 / 365.0,
            0.065,
            "put",
            speed,
            0.15,
            -0.1,
            0.2,
            config=COS_CONFIG,
        )
        oracle = carr_madan_sdc_vg_price(
            83.0,
            83.25,
            30.0 / 365.0,
            0.065,
            "put",
            speed,
            0.15,
            -0.1,
            0.2,
            config=OracleConfig(),
        )
        lower, upper, parity = forward_option_bounds(
            83.0, 83.25, 30.0 / 365.0, 0.065, "put"
        )
        assert phi_zero == pytest.approx(1.0 + 0.0j, abs=1e-14)
        assert phi_minus_i == pytest.approx(83.0 + 0.0j, abs=1e-11)
        assert call - put == pytest.approx(parity, abs=1e-11)
        assert lower - 1e-12 <= put <= upper + 1e-12
        assert abs(put - oracle) <= 2.5e-5


def test_brownian_clock_limit() -> None:
    for speed in (0.25, 1.0, 4.0):
        vg = cos_sdc_vg_prices(
            83.0,
            83.25,
            30.0 / 365.0,
            0.065,
            "put",
            speed,
            0.15,
            -0.05,
            3.0e-7,
            config=COS_CONFIG,
        )
        black = black_sdc_forward_prices(
            83.0,
            83.25,
            30.0 / 365.0,
            0.065,
            "put",
            speed,
            0.15,
        )
        assert abs(vg - black) <= 2.5e-6


def test_saved_standard_samples_and_beta_zero_nesting(
    panel: pd.DataFrame,
) -> None:
    saved_parameters = pd.read_csv(STANDARD_PARAMETERS_PATH)
    saved_calibration = pd.read_csv(
        STANDARD_CALIBRATION_PATH, low_memory=False
    )
    saved_pricing = pd.read_csv(STANDARD_PRICING_PATH, low_memory=False)
    for row in saved_parameters.itertuples(index=False):
        test_date = pd.Timestamp(row.test_date)
        design = build_rolling_design(panel, test_date)
        expected_calibration = saved_calibration.loc[
            pd.to_datetime(saved_calibration["test_date"]).eq(test_date),
            "validated_v3_panel_row_number",
        ].to_numpy()
        expected_test = saved_pricing.loc[
            pd.to_datetime(saved_pricing["test_date"]).eq(test_date),
            "validated_v3_panel_row_number",
        ].to_numpy()
        assert np.array_equal(
            design.calibration_sample[
                "validated_v3_panel_row_number"
            ].to_numpy(),
            expected_calibration,
        )
        assert np.array_equal(
            design.test_contracts[
                "validated_v3_panel_row_number"
            ].to_numpy(),
            expected_test,
        )
        window = RV20ClockWindow.from_frame(design.calibration_sample)
        standard = VGParameters(row.sigma, row.theta, row.nu)
        calibration_nesting = verify_nested_standard_vg(
            design.calibration_sample,
            standard,
            window,
            cos_config=INCREMENT_CONFIG,
            standard_anchor_cos_config=COS_CONFIG,
        )
        test_nesting = verify_nested_standard_vg(
            design.test_contracts,
            standard,
            window,
            cos_config=INCREMENT_CONFIG,
            standard_anchor_cos_config=COS_CONFIG,
        )
        assert (
            calibration_nesting["maximum_absolute_price_difference"]
            <= 5e-12
        )
        assert test_nesting["maximum_absolute_price_difference"] <= 5e-12
        assert (
            calibration_nesting["maximum_absolute_metric_difference"]
            <= 1e-12
        )
        assert test_nesting["maximum_absolute_metric_difference"] <= 1e-12


def test_deterministic_multistarts_span_clock_directions() -> None:
    config = SDCCalibrationConfig(pricing_configuration_validated=True)
    saved = VGParameters(0.03, 0.01, 0.06)
    previous = SDCVGParameters(0.031, 0.012, 0.07, 0.2)
    first = deterministic_sdc_starts(
        saved, config=config, previous=previous
    )
    second = deterministic_sdc_starts(
        saved, config=config, previous=previous
    )

    assert first == second
    betas = [parameters.beta for _, parameters in first]
    assert 0.0 in betas
    assert any(beta < 0.0 for beta in betas)
    assert any(beta > 0.0 for beta in betas)
    assert first[-1] == ("previous_date_warm_start", previous)


def test_pilot_output_is_write_once(tmp_path: Path) -> None:
    runner = runpy.run_path(
        str(PROJECT_ROOT / "scripts/run_sdc_vg_rv20_pilot.py")
    )
    output = tmp_path / "sdc_vg_rv20_pilot"
    output.mkdir()
    runner["_write_output_atomic"].__globals__["OUTPUT_DIRECTORY"] = output

    with pytest.raises(SDCVGRV20Error, match="overwrite"):
        runner["_write_output_atomic"]({"artifact.csv": b"x\n"}, b"{}\n")


def test_comparison_figure_is_deterministic() -> None:
    runner = runpy.run_path(
        str(PROJECT_ROOT / "scripts/run_sdc_vg_rv20_pilot.py")
    )
    daily = pd.DataFrame(
        {
            "test_date": pd.to_datetime(
                ["2024-01-01", "2024-01-02"]
            ),
            "standard_date_balanced_lwrmse": [0.03, 0.04],
            "sdc_date_balanced_lwrmse": [0.028, 0.039],
        }
    )
    rows: list[dict[str, object]] = []
    for test_date, beta in (
        (pd.Timestamp("2024-01-01"), 0.4),
        (pd.Timestamp("2024-01-02"), -0.2),
    ):
        for z in (-1.0, 0.0, 1.0):
            rows.append(
                {
                    "test_date": test_date,
                    "state_role": "training",
                    "standardised_log_rv20": z,
                    "clock_speed": math.exp(beta * z),
                    "beta": beta,
                }
            )
        rows.append(
            {
                "test_date": test_date,
                "state_role": "test",
                "standardised_log_rv20": 0.25,
                "clock_speed": math.exp(beta * 0.25),
                "beta": beta,
            }
        )
    clock = pd.DataFrame.from_records(rows)

    assert runner["_figure_bytes"](daily, clock) == runner[
        "_figure_bytes"
    ](daily, clock)
