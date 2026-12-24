"""Rolling experiment design shared by the version-3 models.

The module defines the information set, the 60-date rolling split, the
selection of ten calibration contracts per date, and the liquidity
weighting used by both Standard VG v3 and SDC-VG-RV20. It contains no
model prices or parameters.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

WINDOW_SIZE = 60
CONTRACTS_PER_TRAINING_DATE = 10
ECONOMIC_KEY = ("trade_date", "expiry_date", "option_type", "strike")
SIGNED_ERROR_CONVENTION = (
    "model_price - market_price; positive means model overpricing and "
    "negative means model underpricing"
)


class ExperimentDesignV3Error(ValueError):
    """Raised when the version-3 experiment design is violated."""


@dataclass(frozen=True)
class ValidatedV3Columns:
    """Mapping from model concepts to validated version-3 columns."""

    trade_date: str = "trade_date"
    expiry_date: str = "expiry_date"
    option_type: str = "option_type"
    strike: str = "strike"
    market_price: str = "market_price"
    close_price: str = "close_price"
    maturity: str = "years_to_expiry"
    forward: str = "pricing_forward_futures_close"
    domestic_rate: str = "india_rate_continuous"
    discount: str = "pricing_discount_factor_india"
    forward_moneyness: str = "forward_moneyness_futures_close"
    log_forward_moneyness: str = "log_forward_moneyness_futures_close"
    state_spot: str = "state_spot_fbil"
    diagnostic_rate_forward: str = "diagnostic_forward_rate_implied"
    volume: str = "volume"
    open_interest: str = "open_interest"
    lagged_rv20: str = "lag1_realised_volatility_20d"
    domestic_availability_date: str = "india_rate_availability_date"
    source_contract_id: str = "source_contract_id"
    source_futures_hash: str = "source_futures_archive_sha256"
    lower_bound: str = "close_forward_bound_lower"
    upper_bound: str = "close_forward_bound_upper"
    primary_eligible: str = "is_primary_eligible_v3"
    close_otm: str = "filter_v3_close_otm"
    close_within_bounds: str = "filter_v3_close_within_forward_bounds"
    exact_futures_match: str = "filter_v3_exact_futures_match"

    def required_columns(self) -> tuple[str, ...]:
        return (
            self.trade_date,
            self.expiry_date,
            self.option_type,
            self.strike,
            self.market_price,
            self.close_price,
            self.maturity,
            self.forward,
            self.domestic_rate,
            self.discount,
            self.forward_moneyness,
            self.log_forward_moneyness,
            self.state_spot,
            self.diagnostic_rate_forward,
            self.volume,
            self.open_interest,
            self.lagged_rv20,
            self.domestic_availability_date,
            self.source_contract_id,
            self.source_futures_hash,
            self.lower_bound,
            self.upper_bound,
            self.primary_eligible,
            self.close_otm,
            self.close_within_bounds,
            self.exact_futures_match,
        )


@dataclass(frozen=True)
class RollingDesign:
    """One test date with its preceding window, calibration sample and test contracts."""

    test_date: pd.Timestamp
    training_dates: tuple[pd.Timestamp, ...]
    calibration_sample: pd.DataFrame
    test_contracts: pd.DataFrame


def _boolean(series: pd.Series, name: str) -> pd.Series:
    if pd.api.types.is_bool_dtype(series.dtype):
        return series.astype(bool)
    mapped = series.astype(str).str.strip().str.lower().map(
        {"true": True, "false": False, "1": True, "0": False}
    )
    if mapped.isna().any():
        raise ExperimentDesignV3Error(f"{name} contains invalid booleans")
    return mapped.astype(bool)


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
        raise ExperimentDesignV3Error(
            f"invalid option type labels: {invalid}"
        )
    return normalised


def validate_primary_v3_panel(
    frame: pd.DataFrame,
    daily_state: pd.DataFrame | None = None,
    columns: ValidatedV3Columns | None = None,
) -> pd.DataFrame:
    """Validate the primary liquid out-of-the-money version-3 panel."""

    columns = columns or ValidatedV3Columns()
    missing = sorted(set(columns.required_columns()) - set(frame.columns))
    if missing:
        raise ExperimentDesignV3Error(
            f"validated-v3 panel lacks columns: {missing}"
        )
    if frame.empty:
        raise ExperimentDesignV3Error("validated-v3 panel is empty")
    panel = frame.copy()
    for name in (
        columns.trade_date,
        columns.expiry_date,
        columns.domestic_availability_date,
    ):
        panel[name] = pd.to_datetime(
            panel[name], errors="coerce"
        ).dt.normalize()
        if panel[name].isna().any():
            raise ExperimentDesignV3Error(
                f"invalid or missing dates in {name}"
            )
    numeric_columns = (
        columns.strike,
        columns.market_price,
        columns.close_price,
        columns.maturity,
        columns.forward,
        columns.domestic_rate,
        columns.discount,
        columns.forward_moneyness,
        columns.log_forward_moneyness,
        columns.state_spot,
        columns.diagnostic_rate_forward,
        columns.volume,
        columns.open_interest,
        columns.lagged_rv20,
        columns.lower_bound,
        columns.upper_bound,
    )
    for name in numeric_columns:
        panel[name] = pd.to_numeric(panel[name], errors="coerce")
    required_finite = tuple(
        name for name in numeric_columns if name != columns.lagged_rv20
    )
    for name in required_finite:
        if not np.isfinite(panel[name].to_numpy(dtype=float)).all():
            raise ExperimentDesignV3Error(
                f"non-finite primary input in {name}"
            )
    for name in (
        columns.strike,
        columns.market_price,
        columns.close_price,
        columns.maturity,
        columns.forward,
        columns.discount,
        columns.state_spot,
        columns.diagnostic_rate_forward,
    ):
        if not panel[name].gt(0.0).all():
            raise ExperimentDesignV3Error(
                f"nonpositive primary input in {name}"
            )
    if panel[columns.volume].lt(100.0).any():
        raise ExperimentDesignV3Error("primary volume is below 100")
    if panel[columns.open_interest].lt(100.0).any():
        raise ExperimentDesignV3Error(
            "primary open interest is below 100"
        )
    if not np.array_equal(
        panel[columns.market_price].to_numpy(dtype=float),
        panel[columns.close_price].to_numpy(dtype=float),
    ):
        raise ExperimentDesignV3Error(
            "v3 market_price is not exactly close_price"
        )
    panel["normalised_option_type"] = _normalise_option_types(
        panel[columns.option_type]
    )
    expected_discount = np.exp(
        -panel[columns.domestic_rate] * panel[columns.maturity]
    )
    if not np.allclose(
        panel[columns.discount],
        expected_discount,
        rtol=0.0,
        atol=2.0e-14,
    ):
        raise ExperimentDesignV3Error(
            "stored India discount factor is inconsistent"
        )
    expected_moneyness = panel[columns.strike] / panel[columns.forward]
    if not np.allclose(
        panel[columns.forward_moneyness],
        expected_moneyness,
        rtol=0.0,
        atol=2.0e-14,
    ):
        raise ExperimentDesignV3Error(
            "stored futures-forward moneyness is inconsistent"
        )
    if not np.allclose(
        panel[columns.log_forward_moneyness],
        np.log(expected_moneyness),
        rtol=0.0,
        atol=2.0e-14,
    ):
        raise ExperimentDesignV3Error(
            "stored log futures-forward moneyness is inconsistent"
        )
    expected_otm = (
        (
            panel["normalised_option_type"].eq("put")
            & panel[columns.strike].lt(panel[columns.forward])
        )
        | (
            panel["normalised_option_type"].eq("call")
            & panel[columns.strike].ge(panel[columns.forward])
        )
    )
    flags = (
        columns.primary_eligible,
        columns.close_otm,
        columns.close_within_bounds,
        columns.exact_futures_match,
    )
    for name in flags:
        panel[name] = _boolean(panel[name], name)
        if not panel[name].all():
            raise ExperimentDesignV3Error(
                f"primary panel contains rows failing {name}"
            )
    if not panel[columns.close_otm].equals(expected_otm):
        raise ExperimentDesignV3Error(
            "stored OTM classification is inconsistent"
        )
    if (
        panel[columns.market_price]
        < panel[columns.lower_bound] - 0.0025
    ).any() or (
        panel[columns.market_price]
        > panel[columns.upper_bound] + 0.0025
    ).any():
        raise ExperimentDesignV3Error(
            "primary market price violates stored forward bounds"
        )
    if panel.duplicated(list(ECONOMIC_KEY)).any():
        raise ExperimentDesignV3Error(
            "duplicate primary economic contract keys"
        )
    if (
        panel[columns.domestic_availability_date]
        > panel[columns.trade_date]
    ).any():
        raise ExperimentDesignV3Error(
            "future India rate selected for a v3 row"
        )
    if (
        panel[columns.expiry_date] <= panel[columns.trade_date]
    ).any():
        raise ExperimentDesignV3Error(
            "option expiry is not after trade date"
        )
    if panel[columns.source_contract_id].isna().any():
        raise ExperimentDesignV3Error("missing option contract identifier")
    if panel[columns.source_futures_hash].isna().any():
        raise ExperimentDesignV3Error("missing futures source hash")

    date_level_fields = (
        columns.state_spot,
        columns.domestic_rate,
        columns.lagged_rv20,
    )
    for name in date_level_fields:
        counts = panel.groupby(columns.trade_date)[name].nunique(
            dropna=False
        )
        if counts.gt(1).any():
            raise ExperimentDesignV3Error(
                f"date-level field is not constant: {name}"
            )
    panel = panel.sort_values(
        [
            columns.trade_date,
            columns.expiry_date,
            columns.option_type,
            columns.strike,
            columns.source_contract_id,
        ],
        kind="stable",
    ).reset_index(drop=True)
    panel.insert(
        0,
        "validated_v3_panel_row_number",
        np.arange(len(panel), dtype=int),
    )
    if daily_state is not None:
        validate_daily_state_alignment(panel, daily_state, columns)
    return panel


def validate_daily_state_alignment(
    panel: pd.DataFrame,
    daily_state: pd.DataFrame,
    columns: ValidatedV3Columns | None = None,
) -> None:
    """Check that the panel's state values match the daily state table."""

    columns = columns or ValidatedV3Columns()
    required = {
        columns.trade_date,
        columns.state_spot,
        columns.lagged_rv20,
    }
    missing = sorted(required - set(daily_state.columns))
    if missing:
        raise ExperimentDesignV3Error(
            f"daily state lacks columns: {missing}"
        )
    state = daily_state[list(required)].copy()
    state[columns.trade_date] = pd.to_datetime(
        state[columns.trade_date], errors="coerce"
    ).dt.normalize()
    if (
        state[columns.trade_date].isna().any()
        or state[columns.trade_date].duplicated().any()
    ):
        raise ExperimentDesignV3Error(
            "daily state dates are invalid or duplicated"
        )
    collapsed = panel.groupby(
        columns.trade_date, as_index=False, sort=True
    )[[columns.state_spot, columns.lagged_rv20]].first()
    comparison = collapsed.merge(
        state,
        on=columns.trade_date,
        how="left",
        suffixes=("_panel", "_daily"),
        validate="one_to_one",
    )
    if comparison[
        f"{columns.state_spot}_daily"
    ].isna().any():
        raise ExperimentDesignV3Error(
            "a panel date is absent from daily state"
        )
    for name in (columns.state_spot, columns.lagged_rv20):
        left = comparison[f"{name}_panel"].to_numpy(dtype=float)
        right = comparison[f"{name}_daily"].to_numpy(dtype=float)
        if not np.array_equal(left, right, equal_nan=True):
            raise ExperimentDesignV3Error(
                f"panel and daily state disagree on {name}"
            )


def load_primary_v3_panel(
    panel_path: str | Path,
    daily_state_path: str | Path,
) -> pd.DataFrame:
    """Load and validate both version-3 model inputs."""

    panel_file = Path(panel_path)
    state_file = Path(daily_state_path)
    if not panel_file.is_file() or not state_file.is_file():
        raise ExperimentDesignV3Error(
            "validated-v3 panel or daily state file is missing"
        )
    panel = pd.read_csv(panel_file, low_memory=False)
    state = pd.read_csv(state_file, low_memory=False)
    return validate_primary_v3_panel(panel, state)


def eligible_v3_dates(
    panel: pd.DataFrame,
    columns: ValidatedV3Columns | None = None,
) -> pd.DatetimeIndex:
    """Return dates usable by both Standard VG and SDC-VG."""

    columns = columns or ValidatedV3Columns()
    counts = panel.groupby(columns.trade_date, sort=True).size()
    rv20 = panel.groupby(columns.trade_date, sort=True)[
        columns.lagged_rv20
    ].first()
    valid = (
        counts.ge(CONTRACTS_PER_TRAINING_DATE)
        & np.isfinite(rv20.to_numpy(dtype=float))
        & rv20.gt(0.0)
    )
    return pd.DatetimeIndex(counts.index[valid]).sort_values()


def select_preceding_dates(
    eligible_dates: Iterable[Any],
    test_date: Any,
    *,
    window_size: int = WINDOW_SIZE,
) -> tuple[pd.Timestamp, ...]:
    """Select exactly the preceding eligible unique dates."""

    dates = pd.DatetimeIndex(
        pd.to_datetime(list(eligible_dates), errors="coerce")
    ).normalize()
    if dates.isna().any() or dates.duplicated().any():
        raise ExperimentDesignV3Error(
            "eligible dates are invalid or duplicated"
        )
    if not dates.is_monotonic_increasing:
        raise ExperimentDesignV3Error("eligible dates are not ordered")
    test = pd.Timestamp(test_date).normalize()
    position = int(dates.searchsorted(test, side="left"))
    if position >= len(dates) or dates[position] != test:
        raise ExperimentDesignV3Error(
            "test date is not in the eligible universe"
        )
    if position < window_size:
        raise ExperimentDesignV3Error(
            f"test date has only {position} preceding eligible dates"
        )
    selected = dates[position - window_size : position]
    if len(selected) != window_size or np.any(selected >= test):
        raise ExperimentDesignV3Error(
            "rolling window contains the test or a future date"
        )
    return tuple(pd.Timestamp(value) for value in selected)


def pilot_test_dates(
    panel: pd.DataFrame,
    *,
    year: int = 2024,
    count: int = 3,
) -> tuple[pd.Timestamp, ...]:
    """Return the first eligible calendar-year dates with full windows."""

    eligible = eligible_v3_dates(panel)
    selected: list[pd.Timestamp] = []
    for candidate in eligible[eligible.year == year]:
        try:
            select_preceding_dates(eligible, candidate)
        except ExperimentDesignV3Error:
            continue
        selected.append(pd.Timestamp(candidate))
        if len(selected) == count:
            break
    if len(selected) != count:
        raise ExperimentDesignV3Error(
            f"only {len(selected)} eligible {year} pilot dates were found"
        )
    return tuple(selected)


_COVERAGE_TARGETS = (
    (0.0, 0.0),
    (1.0, 1.0),
    (0.0, 1.0),
    (1.0, 0.0),
    (0.5, 0.5),
    (0.25, 0.75),
    (0.75, 0.25),
    (0.25, 0.25),
    (0.75, 0.75),
    (0.5, 0.0),
)


def _percentile_rank(
    values: pd.Series,
) -> pd.Series:
    if len(values) == 1:
        return pd.Series(0.5, index=values.index, dtype=float)
    ranks = values.rank(method="average", ascending=True)
    return (ranks - 1.0) / (len(values) - 1.0)


def _select_type_coverage(
    frame: pd.DataFrame,
    quota: int,
    columns: ValidatedV3Columns,
) -> pd.DataFrame:
    if quota < 1 or quota > len(_COVERAGE_TARGETS):
        raise ExperimentDesignV3Error("unsupported option-type quota")
    candidates = frame.copy()
    candidates["_moneyness_percentile"] = _percentile_rank(
        candidates[columns.log_forward_moneyness]
    )
    candidates["_maturity_percentile"] = _percentile_rank(
        candidates[columns.maturity]
    )
    candidates["_selection_liquidity"] = np.log1p(
        candidates[columns.volume]
    ) + np.log1p(candidates[columns.open_interest])
    if not np.isfinite(
        candidates[
            [
                "_moneyness_percentile",
                "_maturity_percentile",
                "_selection_liquidity",
            ]
        ].to_numpy(dtype=float)
    ).all():
        raise ExperimentDesignV3Error(
            "selection features are non-finite"
        )
    available = candidates.copy()
    chosen: list[pd.DataFrame] = []
    for selection_rank, (moneyness_target, maturity_target) in enumerate(
        _COVERAGE_TARGETS[:quota],
        start=1,
    ):
        if available.empty:
            raise ExperimentDesignV3Error(
                "coverage selection exhausted candidates"
            )
        available["_coverage_distance"] = (
            (
                available["_moneyness_percentile"]
                - moneyness_target
            )
            ** 2
            + (
                available["_maturity_percentile"] - maturity_target
            )
            ** 2
        )
        ranked = available.sort_values(
            [
                "_coverage_distance",
                "_selection_liquidity",
                columns.expiry_date,
                columns.strike,
                columns.source_contract_id,
            ],
            ascending=[True, False, True, True, True],
            kind="stable",
        )
        winner = ranked.iloc[[0]].copy()
        winner["selection_rank_within_option_type"] = selection_rank
        winner["selection_target_moneyness_percentile"] = (
            moneyness_target
        )
        winner["selection_target_maturity_percentile"] = maturity_target
        winner["selection_distance"] = winner["_coverage_distance"]
        winner["selection_reason"] = (
            "nearest_to_fixed_maturity_moneyness_target;"
            "liquidity_used_only_after_coverage_distance"
        )
        chosen.append(winner)
        available = available.drop(index=winner.index)
    return pd.concat(chosen, ignore_index=True).drop(
        columns=[
            "_moneyness_percentile",
            "_maturity_percentile",
            "_selection_liquidity",
            "_coverage_distance",
        ],
        errors="ignore",
    )


def add_objective_weights(
    sample: pd.DataFrame,
    expected_dates: Iterable[Any] | None = None,
    columns: ValidatedV3Columns | None = None,
) -> pd.DataFrame:
    """Add within-date, equal-date and pooled liquidity weights."""

    columns = columns or ValidatedV3Columns()
    required = {
        columns.trade_date,
        columns.volume,
        columns.open_interest,
    }
    missing = sorted(required - set(sample.columns))
    if missing:
        raise ExperimentDesignV3Error(
            f"weight sample lacks columns: {missing}"
        )
    if sample.empty:
        raise ExperimentDesignV3Error("cannot weight an empty sample")
    weighted = sample.copy()
    weighted[columns.trade_date] = pd.to_datetime(
        weighted[columns.trade_date], errors="coerce"
    ).dt.normalize()
    raw = np.log1p(weighted[columns.volume]) + np.log1p(
        weighted[columns.open_interest]
    )
    if not np.isfinite(raw.to_numpy(dtype=float)).all() or raw.le(0).any():
        raise ExperimentDesignV3Error(
            "raw objective weights are not finite and positive"
        )
    observed_dates = pd.DatetimeIndex(
        weighted[columns.trade_date].drop_duplicates().sort_values()
    )
    if expected_dates is None:
        dates = observed_dates
    else:
        dates = pd.DatetimeIndex(
            pd.to_datetime(list(expected_dates), errors="coerce")
        ).normalize()
        if (
            dates.isna().any()
            or dates.duplicated().any()
            or not dates.is_monotonic_increasing
            or not observed_dates.equals(dates)
        ):
            raise ExperimentDesignV3Error(
                "weighted rows do not represent expected dates exactly"
            )
    weighted["raw_liquidity_weight"] = raw
    date_total = raw.groupby(
        weighted[columns.trade_date], sort=False
    ).transform("sum")
    weighted["within_date_liquidity_weight"] = raw / date_total
    weighted["date_balanced_weight"] = (
        weighted["within_date_liquidity_weight"] / len(dates)
    )
    weighted["pooled_liquidity_weight"] = raw / raw.sum()
    within = weighted.groupby(columns.trade_date)[
        "within_date_liquidity_weight"
    ].sum()
    equal_date = weighted.groupby(columns.trade_date)[
        "date_balanced_weight"
    ].sum()
    if not np.allclose(within, 1.0, rtol=0.0, atol=1.0e-12):
        raise ExperimentDesignV3Error(
            "within-date liquidity weights do not sum to one"
        )
    if not np.allclose(
        equal_date,
        1.0 / len(dates),
        rtol=0.0,
        atol=1.0e-12,
    ):
        raise ExperimentDesignV3Error(
            "training dates do not have equal objective weight"
        )
    if not math.isclose(
        float(weighted["pooled_liquidity_weight"].sum()),
        1.0,
        rel_tol=0.0,
        abs_tol=1.0e-12,
    ):
        raise ExperimentDesignV3Error(
            "pooled liquidity weights do not sum to one"
        )
    return weighted


def select_calibration_sample(
    panel: pd.DataFrame,
    training_dates: Iterable[Any],
    columns: ValidatedV3Columns | None = None,
) -> pd.DataFrame:
    """Select ten calibration contracts per date, spread across moneyness."""

    columns = columns or ValidatedV3Columns()
    dates = pd.DatetimeIndex(
        pd.to_datetime(list(training_dates), errors="coerce")
    ).normalize()
    if (
        len(dates) != WINDOW_SIZE
        or dates.isna().any()
        or dates.duplicated().any()
        or not dates.is_monotonic_increasing
    ):
        raise ExperimentDesignV3Error(
            "calibration selection requires 60 ordered unique dates"
        )
    training = panel.loc[
        panel[columns.trade_date].isin(dates)
    ].copy()
    if training[columns.trade_date].nunique() != WINDOW_SIZE:
        raise ExperimentDesignV3Error(
            "one or more training dates are absent from the panel"
        )
    rv20 = training[columns.lagged_rv20].to_numpy(dtype=float)
    if not np.isfinite(rv20).all() or np.any(rv20 <= 0.0):
        raise ExperimentDesignV3Error(
            "training contains invalid lagged RV20"
        )
    selected_dates: list[pd.DataFrame] = []
    for trade_date, date_frame in training.groupby(
        columns.trade_date, sort=True
    ):
        type_counts = date_frame["normalised_option_type"].value_counts()
        if not {"call", "put"}.issubset(type_counts.index):
            raise ExperimentDesignV3Error(
                f"CE/PE representation is absent on {trade_date}"
            )
        if type_counts[["call", "put"]].lt(5).any():
            raise ExperimentDesignV3Error(
                f"fewer than five contracts per option type on {trade_date}"
            )
        per_type: list[pd.DataFrame] = []
        for option_kind in ("call", "put"):
            chosen = _select_type_coverage(
                date_frame.loc[
                    date_frame["normalised_option_type"].eq(option_kind)
                ],
                5,
                columns,
            )
            chosen["option_type_quota"] = 5
            chosen["option_type_available_contracts"] = int(
                type_counts[option_kind]
            )
            per_type.append(chosen)
        selected = pd.concat(per_type, ignore_index=True)
        selected = selected.sort_values(
            [
                "normalised_option_type",
                "selection_rank_within_option_type",
                columns.expiry_date,
                columns.strike,
                columns.source_contract_id,
            ],
            kind="stable",
        ).reset_index(drop=True)
        selected["selection_rank_within_date"] = (
            np.arange(len(selected), dtype=int) + 1
        )
        if len(selected) != CONTRACTS_PER_TRAINING_DATE:
            raise ExperimentDesignV3Error(
                f"date {trade_date} did not select exactly ten rows"
            )
        selected_dates.append(selected)
    combined = pd.concat(selected_dates, ignore_index=True)
    counts = combined.groupby(columns.trade_date).size()
    if (
        len(combined)
        != WINDOW_SIZE * CONTRACTS_PER_TRAINING_DATE
        or not counts.eq(CONTRACTS_PER_TRAINING_DATE).all()
    ):
        raise ExperimentDesignV3Error(
            "calibration sample is not exactly 600 rows"
        )
    if combined.duplicated(list(ECONOMIC_KEY)).any():
        raise ExperimentDesignV3Error(
            "calibration sample contains duplicate contracts"
        )
    return add_objective_weights(combined, dates, columns)


def build_rolling_design(
    panel: pd.DataFrame,
    test_date: Any,
    columns: ValidatedV3Columns | None = None,
) -> RollingDesign:
    """Build the 60-date, 600-contract split for one test date."""

    columns = columns or ValidatedV3Columns()
    test = pd.Timestamp(test_date).normalize()
    eligible = eligible_v3_dates(panel, columns)
    training_dates = select_preceding_dates(eligible, test)
    sample = select_calibration_sample(panel, training_dates, columns)
    test_contracts = panel.loc[
        panel[columns.trade_date].eq(test)
    ].copy()
    if test_contracts.empty:
        raise ExperimentDesignV3Error(
            "test date has no primary contracts"
        )
    test_contracts = add_objective_weights(
        test_contracts,
        (test,),
        columns,
    )
    if (
        test_contracts[columns.trade_date].le(
            sample[columns.trade_date].max()
        ).any()
        or any(date >= test for date in training_dates)
    ):
        raise ExperimentDesignV3Error(
            "test or future information entered calibration"
        )
    overlap = set(sample["validated_v3_panel_row_number"]).intersection(
        test_contracts["validated_v3_panel_row_number"]
    )
    if overlap:
        raise ExperimentDesignV3Error(
            "a contract row entered both training and test"
        )
    return RollingDesign(
        test_date=test,
        training_dates=training_dates,
        calibration_sample=sample,
        test_contracts=test_contracts,
    )
