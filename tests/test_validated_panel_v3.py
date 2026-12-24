"""Tests for the forward-synchronised version-3 data construction."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from options_study.data.validated_panel_v3 import (
    OPTION_TICK_INR,
    ValidatedV3Error,
    add_universe_weights,
    build_date_coverage,
    build_forward_synchronised_panel,
    build_matched_pair_diagnostics,
    classify_otm,
    forward_option_bounds,
    price_within_bounds,
    validate_daily_state_clone,
)

from options_study.paths import PROJECT_ROOT  # noqa: E402


def _options() -> pd.DataFrame:
    trade_date = pd.Timestamp("2024-03-22")
    expiry_date = pd.Timestamp("2024-04-26")
    maturity = 35.0 / 365.0
    rows: list[dict[str, object]] = []
    for option_type, strike, close, settlement in (
        ("PE", 83.50, 0.30, 0.31),
        ("CE", 83.75, 0.25, 0.26),
    ):
        rows.append(
            {
                "trade_date": trade_date,
                "expiry_date": expiry_date,
                "days_to_expiry": 35,
                "years_to_expiry": maturity,
                "option_type": option_type,
                "strike": strike,
                "market_price": close,
                "close_price": close,
                "settlement_price": settlement,
                "volume": 500.0,
                "open_interest": 800.0,
                "spot_usdinr": 83.3546,
                "india_rate_continuous": 0.068,
                "us_rate_continuous": 0.053,
                "india_rate_availability_date": "2024-03-20",
                "us_rate_assumed_availability_date": "2024-03-21",
                "lag1_realised_volatility_20d": 0.05,
                "source_contract_id": (
                    f"OPTCURUSDINR26-APR-2024{option_type}{strike}"
                ),
                "source_option_file": "synthetic_option.zip",
            }
        )
    return pd.DataFrame(rows)


def _futures(
    *,
    trade_date: str = "2024-03-22",
    expiry_date: str = "2024-04-26",
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "trade_date": [trade_date],
            "expiry_date": [expiry_date],
            "futures_contract_id": ["FUTCURUSDINR26-APR-2024"],
            "futures_close_price": [83.70],
            "futures_settlement_price": [83.71],
            "futures_volume": [10_000.0],
            "futures_open_interest": [20_000.0],
            "source_futures_file": ["synthetic_futures.zip::data.csv"],
            "source_futures_archive_sha256": ["a" * 64],
        }
    )


def _load_runner() -> ModuleType:
    path = PROJECT_ROOT / "scripts" / "build_validated_panel_v3.py"
    spec = importlib.util.spec_from_file_location(
        "_validated_v3_runner_for_tests",
        path,
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_exact_forward_matching_and_explicit_spot_roles() -> None:
    synchronized, rejections = build_forward_synchronised_panel(
        _options(),
        _futures(),
    )
    maturity = 35.0 / 365.0
    expected_rate_forward = 83.3546 * math.exp((0.068 - 0.053) * maturity)

    assert len(synchronized) == 2
    assert rejections["filter_v3_exact_futures_match"].all()
    assert (synchronized["state_spot_fbil"] == 83.3546).all()
    assert (
        synchronized["pricing_forward_futures_close"] == 83.70
    ).all()
    assert (
        synchronized["pricing_forward_futures_settlement"] == 83.71
    ).all()
    assert np.allclose(
        synchronized["diagnostic_forward_rate_implied"],
        expected_rate_forward,
        rtol=0.0,
        atol=1.0e-12,
    )
    assert not any(
        column == "spot_futures" for column in synchronized.columns
    )


def test_missing_exact_expiry_is_rejected_without_nearest_substitution() -> None:
    synchronized, rejections = build_forward_synchronised_panel(
        _options(),
        _futures(expiry_date="2024-05-29"),
    )

    assert synchronized.empty
    assert not rejections["filter_v3_exact_futures_match"].any()
    assert rejections["primary_rejection_reasons"].str.contains(
        "filter_v3_exact_futures_match"
    ).all()


def test_ambiguous_futures_match_is_a_hard_failure() -> None:
    futures = pd.concat([_futures(), _futures()], ignore_index=True)

    with pytest.raises(ValidatedV3Error, match="ambiguous futures"):
        build_forward_synchronised_panel(_options(), futures)


def test_duplicate_option_economic_key_is_a_hard_failure() -> None:
    options = pd.concat([_options(), _options().iloc[[0]]], ignore_index=True)

    with pytest.raises(ValidatedV3Error, match="economic keys"):
        build_forward_synchronised_panel(options, _futures())


def test_otm_rule_uses_put_below_forward_and_call_at_or_above() -> None:
    option_type = pd.Series(["PE", "CE", "PE", "CE"])
    strike = pd.Series([83.69, 83.70, 83.70, 83.69])
    forward = pd.Series([83.70] * 4)

    assert classify_otm(option_type, strike, forward).tolist() == [
        True,
        True,
        False,
        False,
    ]


def test_forward_bounds_and_one_tick_tolerance_do_not_clip() -> None:
    option_type = pd.Series(["CE", "PE"])
    strike = pd.Series([82.0, 84.0])
    forward = pd.Series([83.0, 83.0])
    discount = pd.Series([0.99, 0.99])
    lower, upper = forward_option_bounds(
        option_type,
        strike,
        forward,
        discount,
    )

    assert np.allclose(lower, [0.99, 0.99])
    assert np.allclose(upper, [82.17, 83.16])
    prices = pd.Series(
        [lower.iloc[0] - OPTION_TICK_INR, lower.iloc[1] - 0.0026]
    )
    original = prices.copy()
    within = price_within_bounds(prices, lower, upper)
    assert within.tolist() == [True, False]
    assert prices.equals(original)


def test_future_aligned_rate_is_a_hard_failure() -> None:
    options = _options()
    options["india_rate_availability_date"] = "2024-03-25"

    with pytest.raises(ValidatedV3Error, match="future aligned"):
        build_forward_synchronised_panel(options, _futures())


def test_date_level_state_must_be_constant() -> None:
    options = _options()
    options.loc[1, "spot_usdinr"] = 99.0

    with pytest.raises(ValidatedV3Error, match="not constant"):
        build_forward_synchronised_panel(options, _futures())


def test_build_is_deterministic_and_does_not_mutate_inputs() -> None:
    options = _options()
    futures = _futures()
    options_before = options.copy(deep=True)
    futures_before = futures.copy(deep=True)

    first, first_rejections = build_forward_synchronised_panel(
        options,
        futures,
    )
    second, second_rejections = build_forward_synchronised_panel(
        options.sample(frac=1.0, random_state=2024).reset_index(drop=True),
        futures,
    )

    assert_frame_equal(first, second)
    assert_frame_equal(first_rejections, second_rejections)
    assert_frame_equal(options, options_before)
    assert_frame_equal(futures, futures_before)


def test_universe_weights_are_positive_and_normalized() -> None:
    synchronized, _ = build_forward_synchronised_panel(
        _options(),
        _futures(),
    )
    weighted = add_universe_weights(synchronized)

    weight_columns = [
        "pooled_liquidity_weight_v3",
        "within_date_liquidity_weight_v3",
        "date_balanced_liquidity_weight_v3",
    ]
    assert (weighted[weight_columns] > 0.0).all(axis=None)
    assert weighted["pooled_liquidity_weight_v3"].sum() == pytest.approx(1.0)
    assert weighted["date_balanced_liquidity_weight_v3"].sum() == pytest.approx(
        1.0
    )
    assert np.allclose(
        weighted.groupby("trade_date")[
            "within_date_liquidity_weight_v3"
        ].sum(),
        1.0,
    )


def test_matched_pair_forward_parity_identity() -> None:
    options = _options()
    options.loc[options["option_type"].eq("CE"), "strike"] = 83.50
    options.loc[options["option_type"].eq("CE"), "source_contract_id"] = (
        "call-matched"
    )
    synchronized, _ = build_forward_synchronised_panel(options, _futures())
    pairs = build_matched_pair_diagnostics(synchronized)
    row = pairs.iloc[0]

    expected_forward = row["strike"] + (
        row["option_parity_implied_forward_close"] - row["strike"]
    )
    assert row["option_parity_implied_forward_close"] == pytest.approx(
        expected_forward
    )
    assert row["parity_residual_close_vs_futures_inr"] == pytest.approx(
        row["pricing_discount_factor_india"]
        * row["forward_residual_close_vs_futures_close"],
        abs=1.0e-12,
    )


def test_daily_state_clone_preserves_every_v2_field() -> None:
    v2 = pd.DataFrame(
        {
            "trade_date": ["2024-03-21", "2024-03-22"],
            "spot_usdinr": [83.2, 83.3],
            "lag1_realised_volatility_20d": [0.05, 0.06],
        }
    )
    v3 = v2.copy()
    v3.insert(2, "state_spot_fbil", v3["spot_usdinr"])
    validate_daily_state_clone(v2, v3)

    changed = v3.copy()
    changed.loc[0, "lag1_realised_volatility_20d"] = 9.0
    with pytest.raises(ValidatedV3Error, match="differs"):
        validate_daily_state_clone(v2, changed)


def test_rolling_feasibility_requires_sixty_preceding_eligible_dates() -> None:
    dates = pd.bdate_range("2023-01-02", periods=61)
    repeated_dates = np.repeat(dates.to_numpy(), 10)
    rows = pd.DataFrame(
        {
            "trade_date": repeated_dates,
            "expiry_date": pd.Timestamp("2024-12-31"),
            "option_type": np.tile(["CE", "PE"] * 5, 61),
            "strike": np.tile(np.arange(10, dtype=float), 61),
        }
    )
    daily = pd.DataFrame(
        {
            "trade_date": dates,
            "lag1_realised_volatility_20d": 0.05,
        }
    )

    coverage = build_date_coverage(rows, rows, rows, rows, daily)

    assert coverage["comparison_date_eligible"].all()
    assert not coverage.iloc[59]["supports_preceding_60_eligible_dates"]
    assert coverage.iloc[60]["supports_preceding_60_eligible_dates"]
    assert coverage.iloc[60]["preceding_eligible_date_count"] == 60


def test_write_once_guard_rejects_an_existing_output_directory(
    tmp_path: Path,
) -> None:
    runner = _load_runner()
    data_directory = tmp_path / "validated_v3"
    result_directory = tmp_path / "validation_results"
    data_directory.mkdir()

    with pytest.raises(ValidatedV3Error, match="refusing to overwrite"):
        runner.assert_output_directories_absent(
            data_directory,
            result_directory,
        )
