"""Tests for the version-3 design and Standard VG v3 calibration."""

from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from options_study.models.experiment_design_v3 import (
    ECONOMIC_KEY,
    ExperimentDesignV3Error,
    build_rolling_design,
    eligible_v3_dates,
    load_primary_v3_panel,
    pilot_test_dates,
    select_calibration_sample,
    select_preceding_dates,
)
from options_study.models.standard_vg_v3 import (
    SIGNED_ERROR_CONVENTION,
    StandardVGV3Error,
    calculate_error_metrics_v3,
)

from options_study.paths import PROJECT_ROOT  # noqa: E402
PRIMARY_PANEL = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "validated_v3"
    / "usdinr_option_primary_liquid_otm_v3.csv"
)
DAILY_STATE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "validated_v3"
    / "daily_market_state_v3.csv"
)
PROTECTED_SAMPLE = (
    PROJECT_ROOT
    / "results"
    / "standard_vg_v2_pilot"
    / "standard_vg_v2_pilot_config.json"
)


def _load_runner() -> ModuleType:
    path = PROJECT_ROOT / "scripts" / "run_standard_vg_v3_pilot.py"
    spec = importlib.util.spec_from_file_location(
        "_standard_vg_v3_pilot_runner_for_tests", path
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not load runner from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def validated_panel() -> pd.DataFrame:
    return load_primary_v3_panel(PRIMARY_PANEL, DAILY_STATE)


def _selection_identity(frame: pd.DataFrame) -> pd.DataFrame:
    columns = [
        *ECONOMIC_KEY,
        "selection_rank_within_date",
        "selection_rank_within_option_type",
        "selection_reason",
    ]
    return frame[columns].sort_values(list(ECONOMIC_KEY)).reset_index(
        drop=True
    )


def test_actual_pilot_dates_counts_and_point_in_time_windows(
    validated_panel: pd.DataFrame,
) -> None:
    dates = pilot_test_dates(validated_panel)
    assert dates == tuple(
        pd.Timestamp(value)
        for value in ("2024-01-01", "2024-01-02", "2024-01-03")
    )
    designs = [build_rolling_design(validated_panel, date) for date in dates]
    assert [len(design.test_contracts) for design in designs] == [52, 56, 59]
    assert sum(len(design.test_contracts) for design in designs) == 167
    for design in designs:
        assert len(design.training_dates) == 60
        assert len(set(design.training_dates)) == 60
        assert max(design.training_dates) < design.test_date
        assert len(design.calibration_sample) == 600
        assert (
            design.calibration_sample.groupby("trade_date").size().eq(10).all()
        )
        assert not set(
            design.calibration_sample["validated_v3_panel_row_number"]
        ).intersection(
            design.test_contracts["validated_v3_panel_row_number"]
        )


def test_selection_is_deterministic_and_preserves_both_option_types(
    validated_panel: pd.DataFrame,
) -> None:
    eligible = eligible_v3_dates(validated_panel)
    training_dates = select_preceding_dates(
        eligible, pd.Timestamp("2024-01-01")
    )
    first = select_calibration_sample(validated_panel, training_dates)
    shuffled = validated_panel.sample(
        frac=1.0, random_state=314159
    ).reset_index(drop=True)
    second = select_calibration_sample(shuffled, training_dates)
    assert_frame_equal(_selection_identity(first), _selection_identity(second))
    per_type = first.groupby(["trade_date", "normalised_option_type"]).size()
    assert per_type.eq(5).all()
    assert first["selection_reason"].eq(
        "nearest_to_fixed_maturity_moneyness_target;"
        "liquidity_used_only_after_coverage_distance"
    ).all()
    assert first.groupby("trade_date")["years_to_expiry"].nunique().ge(2).all()
    assert (
        first.groupby("trade_date")[
            "log_forward_moneyness_futures_close"
        ].nunique().ge(5).all()
    )


def test_equal_date_and_within_date_weights(
    validated_panel: pd.DataFrame,
) -> None:
    design = build_rolling_design(
        validated_panel, pd.Timestamp("2024-01-01")
    )
    sample = design.calibration_sample
    np.testing.assert_allclose(
        sample.groupby("trade_date")[
            "within_date_liquidity_weight"
        ].sum(),
        1.0,
        rtol=0.0,
        atol=1.0e-12,
    )
    np.testing.assert_allclose(
        sample.groupby("trade_date")["date_balanced_weight"].sum(),
        1.0 / 60.0,
        rtol=0.0,
        atol=1.0e-12,
    )
    assert sample["pooled_liquidity_weight"].sum() == pytest.approx(
        1.0, abs=1.0e-12
    )
    assert np.isfinite(
        sample[
            [
                "within_date_liquidity_weight",
                "date_balanced_weight",
                "pooled_liquidity_weight",
            ]
        ]
    ).all(axis=None)


def test_window_rejects_insufficient_duplicate_or_future_dates() -> None:
    dates = pd.bdate_range("2023-01-02", periods=61)
    with pytest.raises(ExperimentDesignV3Error, match="preceding"):
        select_preceding_dates(dates, dates[59])
    duplicate = dates.insert(10, dates[10])
    with pytest.raises(ExperimentDesignV3Error, match="duplicated"):
        select_preceding_dates(duplicate, dates[-1])
    selected = select_preceding_dates(dates, dates[-1])
    assert len(selected) == 60
    assert max(selected) < dates[-1]


def test_signed_error_metrics_are_model_minus_market(
    validated_panel: pd.DataFrame,
) -> None:
    test = build_rolling_design(
        validated_panel, pd.Timestamp("2024-01-01")
    ).test_contracts
    priced = test.copy()
    priced["model_price"] = priced["market_price"] + 0.125
    metrics = calculate_error_metrics_v3(priced)
    assert metrics.date_balanced_lwrmse == pytest.approx(0.125)
    assert metrics.pooled_lwrmse == pytest.approx(0.125)
    assert metrics.rmse == pytest.approx(0.125)
    assert metrics.mae == pytest.approx(0.125)
    assert metrics.mean_signed_error == pytest.approx(0.125)
    assert "positive means model overpricing" in SIGNED_ERROR_CONVENTION
    priced.loc[priced.index[0], "model_price"] = np.nan
    with pytest.raises(StandardVGV3Error, match="non-finite"):
        calculate_error_metrics_v3(priced)


def test_loading_and_design_do_not_mutate_frozen_inputs(
    validated_panel: pd.DataFrame,
) -> None:
    del validated_panel
    before = {
        path: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (PRIMARY_PANEL, DAILY_STATE, PROTECTED_SAMPLE)
    }
    panel = load_primary_v3_panel(PRIMARY_PANEL, DAILY_STATE)
    build_rolling_design(panel, pd.Timestamp("2024-01-01"))
    after = {
        path: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in before
    }
    assert after == before


def test_pilot_output_directory_is_write_once(tmp_path: Path) -> None:
    runner = _load_runner()
    assert runner.PARAMETER_BOUNDARY_COLUMNS == (
        "sigma_at_lower_bound",
        "sigma_at_upper_bound",
        "theta_at_lower_bound",
        "theta_at_upper_bound",
        "nu_at_lower_bound",
        "nu_at_upper_bound",
    )
    output = tmp_path / "new-pilot-output"
    runner.ensure_new_output_directory(output)
    assert output.is_dir()
    marker = output / "preserve.txt"
    marker.write_text("unchanged", encoding="utf-8")
    with pytest.raises(StandardVGV3Error, match="refusing to overwrite"):
        runner.ensure_new_output_directory(output)
    assert marker.read_text(encoding="utf-8") == "unchanged"
