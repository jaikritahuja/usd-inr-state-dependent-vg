"""Tests for the Standard VG v2 calibration design."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

import options_study.models.standard_vg_v2 as standard_vg_v2_module
from options_study.models.standard_vg_v2 import (
    CalibrationConfig,
    ParameterBounds,
    SIGNED_ERROR_CONVENTION,
    StandardVGV2Error,
    VGCalibrationError,
    VGParameters,
    add_calibration_weights,
    calibrate_standard_vg_v2,
    calculate_error_metrics,
    deterministic_multistarts,
    eligible_comparison_dates,
    first_pilot_test_dates,
    select_date_balanced_sample,
    select_training_dates,
    validate_model_panel,
)
from options_study.models.vg_pricing import COSConfig, vg_admissibility_margin


ECONOMIC_KEY = ["trade_date", "expiry_date", "option_type", "strike"]
from options_study.paths import PROJECT_ROOT  # noqa: E402


def _load_standard_vg_v2_runner() -> ModuleType:
    """Load the command-line runner without running its main function."""

    runner_path = PROJECT_ROOT / "scripts" / "run_standard_vg_v2.py"
    spec = importlib.util.spec_from_file_location(
        "_standard_vg_v2_runner_for_tests",
        runner_path,
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not load runner from {runner_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _synthetic_panel(
    dates: pd.DatetimeIndex,
    *,
    strikes: tuple[float, ...] = (79.0, 80.0, 81.0, 82.0, 83.0, 84.0),
) -> pd.DataFrame:
    """Build a fully eligible panel with deterministic prices and liquidity."""

    rows: list[dict[str, object]] = []
    for date_number, trade_date in enumerate(dates):
        spot = 82.0 + 0.01 * date_number
        maturity_days = 30 + date_number % 4
        maturity = maturity_days / 365.0
        domestic_rate = 0.055
        foreign_rate = 0.042
        forward = spot * np.exp(
            (domestic_rate - foreign_rate) * maturity
        )
        expiry_date = trade_date + pd.Timedelta(days=maturity_days)

        for option_number, option_type in enumerate(("CE", "PE")):
            for strike_number, strike in enumerate(strikes):
                discounted_spot = spot * np.exp(-foreign_rate * maturity)
                discounted_strike = strike * np.exp(
                    -domestic_rate * maturity
                )
                if option_type == "CE":
                    lower_bound = max(
                        discounted_spot - discounted_strike, 0.0
                    )
                    upper_bound = discounted_spot
                else:
                    lower_bound = max(
                        discounted_strike - discounted_spot, 0.0
                    )
                    upper_bound = discounted_strike
                close_price = min(lower_bound + 0.25, upper_bound - 0.01)
                liquidity_rank = (
                    2 * strike_number
                    + option_number
                    + 1
                    + date_number % 3
                )
                contract_id = (
                    f"{trade_date:%Y%m%d}-{option_type}-{strike:.2f}"
                )
                rows.append(
                    {
                        "trade_date": trade_date,
                        "expiry_date": expiry_date,
                        "option_type": option_type,
                        "strike": strike,
                        "spot_usdinr": spot,
                        "years_to_expiry": maturity,
                        "market_price": close_price,
                        "close_price": close_price,
                        # Differs from close_price; it must never be used as the target.
                        "settlement_price": close_price + 0.125,
                        "india_rate_continuous": domestic_rate,
                        "us_rate_continuous": foreign_rate,
                        "volume": float(10 * liquidity_rank),
                        "open_interest": float(100 * liquidity_rank),
                        "lag1_realised_volatility_20d": (
                            0.08 + 0.0001 * date_number
                        ),
                        "forward_usdinr": forward,
                        "india_rate_availability_date": (
                            trade_date - pd.Timedelta(days=1)
                        ),
                        "us_rate_assumed_availability_date": (
                            trade_date - pd.Timedelta(days=1)
                        ),
                        "option_price_lower_bound": lower_bound,
                        "option_price_upper_bound": upper_bound,
                        "close_price_within_bounds": True,
                        "filter_valid_option_type": True,
                        "filter_finite_positive_close": True,
                        "filter_finite_positive_spot": True,
                        "filter_finite_positive_strike": True,
                        "filter_positive_ttm": True,
                        "filter_maturity_7_90d": True,
                        "filter_valid_india_rate": True,
                        "filter_valid_us_rate": True,
                        "filter_valid_volume": True,
                        "filter_valid_open_interest": True,
                        "filter_close_within_bounds": True,
                        "is_primary_eligible": True,
                        "source_contract_id": contract_id,
                    }
                )
    return pd.DataFrame(rows)


def _sorted_selection(frame: pd.DataFrame) -> pd.DataFrame:
    columns = [
        *ECONOMIC_KEY,
        "moneyness_group",
        "selection_rank_within_date",
        "selection_reason",
    ]
    return (
        frame.loc[:, columns]
        .sort_values(ECONOMIC_KEY)
        .reset_index(drop=True)
    )


def test_valid_rv20_universe_and_training_window_are_point_in_time() -> None:
    dates = pd.bdate_range("2023-08-01", periods=70)
    raw = _synthetic_panel(dates)
    invalid_state_date = dates[4]
    raw.loc[
        raw["trade_date"].eq(invalid_state_date),
        "lag1_realised_volatility_20d",
    ] = np.nan

    panel = validate_model_panel(raw)
    eligible_dates = eligible_comparison_dates(panel)
    assert invalid_state_date not in eligible_dates

    test_date = eligible_dates[-2]
    future_date = eligible_dates[-1]
    training_dates = select_training_dates(
        eligible_dates, test_date, window_size=60
    )
    expected = tuple(eligible_dates[eligible_dates < test_date][-60:])

    assert training_dates == expected
    assert len(training_dates) == 60
    assert len(set(training_dates)) == 60
    assert all(date < test_date for date in training_dates)
    assert test_date not in training_dates
    assert future_date not in training_dates


def test_training_window_requires_60_preceding_eligible_unique_dates() -> None:
    dates = pd.bdate_range("2024-01-02", periods=60)

    with pytest.raises(StandardVGV2Error, match="preceding eligible dates"):
        select_training_dates(dates, dates[-1], window_size=60)

    duplicated = dates.insert(10, dates[10])
    with pytest.raises(StandardVGV2Error, match="unique"):
        select_training_dates(duplicated, dates[-1], window_size=20)


def test_first_pilot_dates_use_only_valid_rv20_comparison_universe() -> None:
    dates = pd.bdate_range("2023-09-01", "2024-01-12")
    raw = _synthetic_panel(dates)
    first_2024_date = dates[dates.year == 2024][0]
    raw.loc[
        raw["trade_date"].eq(first_2024_date),
        "lag1_realised_volatility_20d",
    ] = np.nan

    panel = validate_model_panel(raw)
    eligible_dates = eligible_comparison_dates(panel)
    expected = tuple(
        date for date in eligible_dates if date.year == 2024
    )[:3]

    assert first_pilot_test_dates(panel, year=2024, count=3) == expected
    for test_date in expected:
        training_dates = select_training_dates(eligible_dates, test_date)
        assert len(training_dates) == 60
        assert max(training_dates) < test_date


def test_date_balanced_sample_is_deterministic_and_covers_every_date() -> None:
    dates = pd.bdate_range("2023-09-01", periods=60)
    panel = validate_model_panel(_synthetic_panel(dates))
    first = select_date_balanced_sample(
        panel, tuple(dates), max_contracts_per_date=10
    )
    shuffled = panel.sample(frac=1.0, random_state=8675309).reset_index(
        drop=True
    )
    second = select_date_balanced_sample(
        shuffled, tuple(dates), max_contracts_per_date=10
    )

    assert len(first) == 600
    assert first["trade_date"].nunique() == 60
    assert first.groupby("trade_date").size().eq(10).all()
    assert first["selection_reason"].notna().all()
    assert first["moneyness_group"].notna().all()
    assert first.groupby("trade_date")["moneyness_group"].nunique().ge(3).all()
    assert np.isfinite(first["log_forward_moneyness"]).all()
    assert not first.duplicated(ECONOMIC_KEY).any()
    assert_frame_equal(_sorted_selection(first), _sorted_selection(second))


def test_date_balanced_sample_uses_all_contracts_on_a_sparse_date() -> None:
    dates = pd.bdate_range("2024-01-02", periods=3)
    panel = validate_model_panel(_synthetic_panel(dates))
    sparse_date = dates[1]
    sparse_keys = panel.loc[
        panel["trade_date"].eq(sparse_date), ECONOMIC_KEY
    ].head(4)
    keep_keys = pd.MultiIndex.from_frame(sparse_keys)
    panel_keys = pd.MultiIndex.from_frame(panel[ECONOMIC_KEY])
    panel = panel[
        ~panel["trade_date"].eq(sparse_date)
        | panel_keys.isin(keep_keys)
    ].copy()

    selected = select_date_balanced_sample(
        panel, tuple(dates), max_contracts_per_date=10
    )
    counts = selected.groupby("trade_date").size()

    assert counts.loc[sparse_date] == 4
    assert counts.loc[dates[0]] == 10
    assert counts.loc[dates[2]] == 10


def test_calibration_weights_give_every_training_date_equal_total() -> None:
    dates = pd.bdate_range("2024-01-02", periods=3)
    panel = validate_model_panel(_synthetic_panel(dates))
    sample = select_date_balanced_sample(
        panel, tuple(dates), max_contracts_per_date=10
    )
    weighted = add_calibration_weights(sample, tuple(dates))

    expected_raw = np.log1p(weighted["volume"]) + np.log1p(
        weighted["open_interest"]
    )
    np.testing.assert_allclose(
        weighted["raw_liquidity_weight"], expected_raw, rtol=0.0, atol=0.0
    )
    np.testing.assert_allclose(
        weighted.groupby("trade_date")[
            "within_date_liquidity_weight"
        ].sum(),
        1.0,
        rtol=0.0,
        atol=1.0e-14,
    )
    np.testing.assert_allclose(
        weighted.groupby("trade_date")["date_balanced_weight"].sum(),
        1.0 / len(dates),
        rtol=0.0,
        atol=1.0e-14,
    )
    assert weighted["date_balanced_weight"].sum() == pytest.approx(1.0)


def test_calibration_weights_reject_an_absent_training_date() -> None:
    dates = pd.bdate_range("2024-01-02", periods=3)
    panel = validate_model_panel(_synthetic_panel(dates[:2]))

    with pytest.raises(StandardVGV2Error, match="training date"):
        add_calibration_weights(panel, tuple(dates))


def test_metrics_use_market_price_and_match_direct_calculations() -> None:
    dates = pd.bdate_range("2024-01-02", periods=2)
    small_panel = _synthetic_panel(dates).groupby(
        "trade_date", sort=True, group_keys=False
    ).head(2)
    panel = validate_model_panel(small_panel)
    panel["market_price"] = [1.0, 3.0, 2.0, 4.0]
    panel["close_price"] = panel["market_price"]
    panel["settlement_price"] = [100.0, 200.0, 300.0, 400.0]
    panel["model_price"] = [2.0, 1.0, 2.5, 5.0]
    weighted = add_calibration_weights(panel, tuple(dates))
    metrics = calculate_error_metrics(weighted)

    errors = (
        weighted["model_price"].to_numpy()
        - weighted["market_price"].to_numpy()
    )
    raw_weights = weighted["raw_liquidity_weight"].to_numpy()
    balanced_weights = weighted["date_balanced_weight"].to_numpy()
    expected_balanced = np.sqrt(
        np.sum(balanced_weights * errors**2)
        / np.sum(balanced_weights)
    )
    expected_pooled = np.sqrt(
        np.sum(raw_weights * errors**2) / np.sum(raw_weights)
    )

    assert metrics.date_balanced_lwrmse == pytest.approx(expected_balanced)
    assert metrics.pooled_lwrmse == pytest.approx(expected_pooled)
    assert metrics.rmse == pytest.approx(np.sqrt(np.mean(errors**2)))
    assert metrics.mae == pytest.approx(np.mean(np.abs(errors)))
    assert metrics.mean_signed_error == pytest.approx(np.mean(errors))
    assert metrics.mean_signed_error > 0.0
    assert SIGNED_ERROR_CONVENTION == (
        "model_price - market_price; positive means model overpricing and "
        "negative means model underpricing"
    )

    overpriced = weighted.copy()
    overpriced["model_price"] = overpriced["market_price"] + 0.25
    assert calculate_error_metrics(overpriced).mean_signed_error > 0.0
    underpriced = weighted.copy()
    underpriced["model_price"] = underpriced["market_price"] - 0.25
    assert calculate_error_metrics(underpriced).mean_signed_error < 0.0

    changed_settlement = weighted.copy()
    changed_settlement["settlement_price"] *= -1_000.0
    assert calculate_error_metrics(changed_settlement) == metrics


def test_metrics_fail_closed_on_a_nonfinite_model_price() -> None:
    dates = pd.bdate_range("2024-01-02", periods=2)
    panel = validate_model_panel(_synthetic_panel(dates))
    weighted = add_calibration_weights(panel, tuple(dates))
    weighted["model_price"] = weighted["market_price"]
    weighted.loc[weighted.index[0], "model_price"] = np.nan

    with pytest.raises(StandardVGV2Error, match="non-finite"):
        calculate_error_metrics(weighted)


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (
            lambda frame: frame.__setitem__(
                "market_price",
                frame["market_price"].mask(frame.index == 0, np.nan),
            ),
            "market_price",
        ),
        (
            lambda frame: frame.__setitem__(
                "option_type",
                frame["option_type"].mask(frame.index == 0, "INVALID"),
            ),
            "option type",
        ),
        (
            lambda frame: frame.__setitem__(
                "is_primary_eligible",
                frame["is_primary_eligible"].mask(frame.index == 0, False),
            ),
            "eligible",
        ),
        (
            lambda frame: frame.__setitem__(
                "close_price",
                frame["close_price"].mask(
                    frame.index == 0, frame["close_price"] + 0.01
                ),
            ),
            "close_price",
        ),
    ],
)
def test_model_panel_rejects_invalid_rows(mutation, message: str) -> None:
    frame = _synthetic_panel(pd.bdate_range("2024-01-02", periods=2))
    mutation(frame)

    with pytest.raises(StandardVGV2Error, match=message):
        validate_model_panel(frame)


def test_model_panel_rejects_duplicate_economic_keys_and_state_conflicts() -> None:
    frame = _synthetic_panel(pd.bdate_range("2024-01-02", periods=2))
    duplicate = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
    with pytest.raises(StandardVGV2Error, match="duplicate"):
        validate_model_panel(duplicate)

    inconsistent = frame.copy()
    inconsistent.loc[
        inconsistent.index[0], "lag1_realised_volatility_20d"
    ] += 0.01
    with pytest.raises(StandardVGV2Error, match="constant"):
        validate_model_panel(inconsistent)


def test_multistarts_are_deterministic_bounded_and_admissible() -> None:
    bounds = ParameterBounds()
    first = deterministic_multistarts(bounds=bounds)
    second = deterministic_multistarts(bounds=bounds)

    assert first == second
    assert len(first) >= 6
    assert len(set(first)) == len(first)
    assert any(parameters.theta == 0.0 for parameters in first)
    assert any(parameters.theta < 0.0 for parameters in first)
    for parameters in first:
        assert bounds.sigma[0] <= parameters.sigma <= bounds.sigma[1]
        assert bounds.theta[0] <= parameters.theta <= bounds.theta[1]
        assert bounds.nu[0] <= parameters.nu <= bounds.nu[1]
        assert (
            vg_admissibility_margin(
                parameters.sigma, parameters.theta, parameters.nu
            )
            > 0.0
        )

    previous = VGParameters(sigma=0.123, theta=-0.234, nu=0.345)
    with_warm_start = deterministic_multistarts(
        previous=previous, bounds=bounds
    )
    assert with_warm_start[:-1] == first
    assert with_warm_start[-1] == previous


def test_multistarts_reject_an_inadmissible_warm_start() -> None:
    inadmissible = VGParameters(sigma=1.0, theta=2.0, nu=1.0)

    with pytest.raises(ValueError, match="admissible"):
        deterministic_multistarts(previous=inadmissible)


def test_runner_uses_isolated_versioned_outputs_and_refuses_overwrite(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = _load_standard_vg_v2_runner()

    assert runner.PILOT_OUTPUT_DIRECTORY != runner.FULL_OUTPUT_DIRECTORY
    assert runner.PILOT_OUTPUT_DIRECTORY.name == "standard_vg_v2_pilot"
    assert runner.FULL_OUTPUT_DIRECTORY.name == "standard_vg_v2_full"
    pilot_names = runner._artifact_names("pilot")
    full_names = runner._artifact_names("full")
    for key in (
        "parameters",
        "pricing",
        "daily_metrics",
        "training_dates",
        "calibration_sample",
        "multistart",
        "config",
        "report",
    ):
        assert pilot_names[key] != full_names[key]

    temporary_root = tmp_path / "isolated_project"
    (temporary_root / "results").mkdir(parents=True)
    monkeypatch.setattr(runner, "PROJECT_ROOT", temporary_root)
    output_directory = temporary_root / "results" / "standard_vg_v2_full"
    payloads = {"sentinel.txt": b"write-once"}

    runner._write_outputs(output_directory, payloads)
    assert (output_directory / "sentinel.txt").read_bytes() == b"write-once"
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        runner._write_outputs(output_directory, payloads)


def test_pilot_manifest_documents_review_gates_and_matches_artifacts() -> None:
    result_directory = PROJECT_ROOT / "results" / "standard_vg_v2_pilot"
    config_path = (
        result_directory / "standard_vg_v2_pilot_config.json"
    )
    report_path = (
        result_directory / "standard_vg_v2_pilot_report.md"
    )
    config = json.loads(config_path.read_text(encoding="utf-8"))
    report = report_path.read_text(encoding="utf-8")

    candidate_grid = config["pricing"]["candidate_grid"]
    assert candidate_grid["term_counts"] == [128, 256, 512, 1024]
    assert candidate_grid["truncation_levels"] == [8.0, 10.0, 12.0, 14.0]
    assert candidate_grid["configurations_evaluated"] == 16
    assert candidate_grid["configurations_meeting_tolerance"] == 0
    assert (
        candidate_grid["maximum_absolute_cos_oracle_error_tolerance"]
        == 2.5e-5
    )

    acceptance = config["pricing"]["production_acceptance"]
    assert acceptance["separately_escalated_outside_candidate_grid"] is True
    assert acceptance["configuration"]["terms"] == 8192
    assert acceptance["configuration"]["truncation_l"] == 10.0
    assert acceptance["higher_n_configuration"]["terms"] == 16384
    assert acceptance["higher_n_configuration"]["truncation_l"] == 10.0
    assert acceptance["wider_l_configuration"]["terms"] == 8192
    assert acceptance["wider_l_configuration"]["truncation_l"] == 12.0
    assert (
        acceptance["maximum_cos_oracle_absolute_error"]
        <= acceptance["cos_oracle_absolute_error_tolerance"]
    )
    assert (
        acceptance["maximum_higher_n_difference"]
        <= acceptance["configuration_change_tolerance"]
    )
    assert (
        acceptance["maximum_wider_l_difference"]
        <= acceptance["configuration_change_tolerance"]
    )

    assert config["error_conventions"][
        "market_pricing_error_and_mean_signed_error"
    ] == SIGNED_ERROR_CONVENTION
    assert config["randomness"] == {
        "multistart_generation": (
            "fixed ordered start tuple; the preceding date's accepted "
            "estimate is appended deterministically as an optional warm start"
        ),
        "seed": None,
        "used": False,
    }
    conclusion = (
        "No material identification instability was found on the three "
        "pilot dates; this conclusion does not extend to the full 2024 period."
    )
    assert config["result_summary"]["identification_conclusion"] == conclusion
    assert conclusion in report
    assert "positive means model overpricing" in report
    assert "evaluated separately as an escalated production candidate" in report
    assert "Higher-N check: N=16384, L=10" in report
    assert "Wider-L check: N=8192, L=12" in report

    input_record = config["inputs"]["validated_option_panel"]
    input_path = PROJECT_ROOT / input_record["path"]
    assert hashlib.sha256(input_path.read_bytes()).hexdigest() == input_record[
        "sha256"
    ]
    for relative_path, expected_hash in config[
        "implementation_files"
    ].items():
        assert (
            hashlib.sha256((PROJECT_ROOT / relative_path).read_bytes())
            .hexdigest()
            == expected_hash
        )
    for output_record in config["outputs"].values():
        output_path = PROJECT_ROOT / output_record["path"]
        assert hashlib.sha256(output_path.read_bytes()).hexdigest() == (
            output_record["sha256"]
        )


def _sixty_date_calibration_sample() -> pd.DataFrame:
    dates = pd.bdate_range("2023-09-01", periods=60)
    panel = validate_model_panel(_synthetic_panel(dates))
    sample = panel.groupby(
        "trade_date", sort=True, group_keys=False
    ).head(1)
    return add_calibration_weights(sample, tuple(dates))


def test_calibration_rejects_optimizer_success_with_inadmissible_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sample = _sixty_date_calibration_sample()

    def fake_minimize(*args, **kwargs) -> SimpleNamespace:
        return SimpleNamespace(
            x=np.array([1.0, 2.0, 1.0]),
            success=True,
            fun=0.01,
            message="synthetic optimizer success",
            nit=1,
            nfev=1,
        )

    monkeypatch.setattr(standard_vg_v2_module, "minimize", fake_minimize)
    config = CalibrationConfig(
        cos_config=COSConfig(terms=128, truncation_l=10.0),
        multistarts=(VGParameters(0.10, -0.10, 0.10),),
        pricing_configuration_validated=True,
    )
    with pytest.raises(VGCalibrationError) as exc_info:
        calibrate_standard_vg_v2(sample, config=config)

    diagnostics = exc_info.value.diagnostics
    assert diagnostics["optimizer_success"].eq(True).all()
    assert diagnostics["accepted"].eq(False).all()
    assert diagnostics["validation_failure"].str.contains(
        "admissibility"
    ).all()


def test_calibration_requires_an_independently_validated_pricer() -> None:
    sample = _sixty_date_calibration_sample()
    config = CalibrationConfig(
        cos_config=COSConfig(terms=128, truncation_l=10.0),
        multistarts=(VGParameters(0.10, -0.10, 0.10),),
        pricing_configuration_validated=False,
    )

    with pytest.raises(ValueError, match="not been marked validated"):
        calibrate_standard_vg_v2(sample, config=config)
