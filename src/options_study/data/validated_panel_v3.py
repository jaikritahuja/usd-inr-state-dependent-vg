"""Forward-synchronised version-3 data construction.

Version 3 keeps the version-2 FBIL state series and point-in-time rates,
but prices options against the same-date, same-expiry NSE USD/INR futures
contract. Futures are used as valuation inputs; they are not treated as
observed spot.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

OPTION_TICK_INR = 0.0025
LIQUIDITY_MINIMUM = 100.0
OPTION_KEY = ["trade_date", "expiry_date", "option_type", "strike"]
FUTURES_KEY = ["trade_date", "expiry_date"]
PAIR_KEY = ["trade_date", "expiry_date", "strike"]

PRIMARY_FILTERS = (
    "filter_v3_exact_futures_match",
    "filter_v3_valid_option_type",
    "filter_v3_finite_positive_strike",
    "filter_v3_positive_maturity",
    "filter_v3_valid_india_rate",
    "filter_v3_finite_positive_close",
    "filter_v3_volume_at_least_100",
    "filter_v3_open_interest_at_least_100",
    "filter_v3_close_otm",
    "filter_v3_close_within_forward_bounds",
)

ROBUSTNESS_FILTERS = (
    "filter_v3_exact_futures_match",
    "filter_v3_valid_option_type",
    "filter_v3_finite_positive_strike",
    "filter_v3_positive_maturity",
    "filter_v3_valid_india_rate",
    "filter_v3_finite_positive_settlement",
    "filter_v3_volume_at_least_100",
    "filter_v3_open_interest_at_least_100",
    "filter_v3_settlement_otm",
    "filter_v3_settlement_within_forward_bounds",
)


class ValidatedV3Error(ValueError):
    """Raised when version-3 construction finds ambiguous or invalid data."""


def _normalise_dates(
    frame: pd.DataFrame,
    columns: Sequence[str],
) -> pd.DataFrame:
    """Return a copy with strict, normalized, timezone-naive dates."""

    result = frame.copy()
    for column in columns:
        if column not in result:
            raise ValidatedV3Error(f"missing required date column: {column}")
        parsed = pd.to_datetime(result[column], errors="coerce")
        if parsed.isna().any():
            raise ValidatedV3Error(f"{column} contains an invalid date")
        result[column] = parsed.dt.tz_localize(None).dt.normalize()
    return result


def _numeric(frame: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    """Coerce declared numeric columns without mutating the caller."""

    result = frame.copy()
    for column in columns:
        if column not in result:
            raise ValidatedV3Error(f"missing required numeric column: {column}")
        result[column] = pd.to_numeric(result[column], errors="coerce")
    return result


def _finite(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    return pd.Series(np.isfinite(values), index=series.index, dtype=bool)


def _finite_positive(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    return _finite(values) & values.gt(0.0).fillna(False)


def classify_otm(
    option_type: pd.Series,
    strike: pd.Series,
    forward: pd.Series,
) -> pd.Series:
    """Classify liquid OTM legs: puts for K < F and calls for K >= F."""

    valid_forward = _finite_positive(forward)
    valid_strike = _finite_positive(strike)
    is_otm = (
        (option_type.eq("PE") & strike.lt(forward))
        | (option_type.eq("CE") & strike.ge(forward))
    )
    return (valid_forward & valid_strike & is_otm.fillna(False)).astype(bool)


def forward_option_bounds(
    option_type: pd.Series,
    strike: pd.Series,
    forward: pd.Series,
    domestic_discount: pd.Series,
) -> tuple[pd.Series, pd.Series]:
    """Return European FX option bounds expressed with a traded forward.

    With ``D_d = exp(-r_d T)``, calls are bounded by
    ``max(D_d(F-K), 0) <= C <= D_d F`` and puts by
    ``max(D_d(K-F), 0) <= P <= D_d K``.
    """

    call_lower = (domestic_discount * (forward - strike)).clip(lower=0.0)
    put_lower = (domestic_discount * (strike - forward)).clip(lower=0.0)
    lower = pd.Series(
        np.select(
            [option_type.eq("CE"), option_type.eq("PE")],
            [call_lower, put_lower],
            default=np.nan,
        ),
        index=option_type.index,
        dtype=float,
    )
    upper = pd.Series(
        np.select(
            [option_type.eq("CE"), option_type.eq("PE")],
            [domestic_discount * forward, domestic_discount * strike],
            default=np.nan,
        ),
        index=option_type.index,
        dtype=float,
    )
    return lower, upper


def price_within_bounds(
    price: pd.Series,
    lower: pd.Series,
    upper: pd.Series,
    *,
    tolerance: float = OPTION_TICK_INR,
) -> pd.Series:
    """Apply explicit one-tick bound tolerance without clipping prices."""

    if not math.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("bound tolerance must be finite and non-negative")
    valid = _finite(price) & _finite(lower) & _finite(upper)
    result = pd.Series(False, index=price.index, dtype=bool)
    result.loc[valid] = (
        price.loc[valid].ge(lower.loc[valid] - tolerance)
        & price.loc[valid].le(upper.loc[valid] + tolerance)
    )
    return result


def _validate_option_input(options: pd.DataFrame) -> pd.DataFrame:
    required = {
        *OPTION_KEY,
        "years_to_expiry",
        "market_price",
        "close_price",
        "settlement_price",
        "volume",
        "open_interest",
        "spot_usdinr",
        "india_rate_continuous",
        "us_rate_continuous",
        "india_rate_availability_date",
        "us_rate_assumed_availability_date",
        "source_contract_id",
        "source_option_file",
    }
    missing = sorted(required - set(options.columns))
    if missing:
        raise ValidatedV3Error(f"validated-v2 panel lacks columns: {missing}")
    result = _normalise_dates(
        options,
        (
            "trade_date",
            "expiry_date",
            "india_rate_availability_date",
            "us_rate_assumed_availability_date",
        ),
    )
    result = _numeric(
        result,
        (
            "strike",
            "years_to_expiry",
            "market_price",
            "close_price",
            "settlement_price",
            "volume",
            "open_interest",
            "spot_usdinr",
            "india_rate_continuous",
            "us_rate_continuous",
        ),
    )
    result["option_type"] = (
        result["option_type"].astype("string").str.strip().str.upper()
    )
    if result[OPTION_KEY].duplicated().any():
        raise ValidatedV3Error("validated-v2 option economic keys are not unique")
    if not np.array_equal(
        result["market_price"].to_numpy(dtype=float),
        result["close_price"].to_numpy(dtype=float),
        equal_nan=True,
    ):
        raise ValidatedV3Error("validated-v2 market_price is not close_price")
    if (
        result["india_rate_availability_date"].gt(result["trade_date"]).any()
        or result["us_rate_assumed_availability_date"].gt(
            result["trade_date"]
        ).any()
    ):
        raise ValidatedV3Error("a point-in-time rate is future aligned")
    date_level_fields = (
        "spot_usdinr",
        "india_rate_continuous",
        "us_rate_continuous",
        "india_rate_availability_date",
        "us_rate_assumed_availability_date",
        "lag1_spot_log_return",
        "lag1_absolute_spot_return",
        "lag1_realised_volatility_5d",
        "lag1_realised_volatility_20d",
        "lag1_realised_volatility_60d",
        "lag1_log_total_option_volume",
        "lag1_log_total_open_interest",
        "lag1_daily_change_open_interest",
    )
    for column in date_level_fields:
        if (
            column in result
            and result.groupby("trade_date")[column]
            .nunique(dropna=False)
            .max()
            > 1
        ):
            raise ValidatedV3Error(
                f"validated-v2 date-level state is not constant: {column}"
            )
    return result.sort_values(OPTION_KEY, kind="stable").reset_index(drop=True)


def _validate_futures_input(futures: pd.DataFrame) -> pd.DataFrame:
    required = {
        *FUTURES_KEY,
        "futures_contract_id",
        "futures_close_price",
        "futures_settlement_price",
        "futures_volume",
        "futures_open_interest",
        "source_futures_file",
        "source_futures_archive_sha256",
    }
    missing = sorted(required - set(futures.columns))
    if missing:
        raise ValidatedV3Error(f"futures history lacks columns: {missing}")
    result = _normalise_dates(futures, FUTURES_KEY)
    result = _numeric(
        result,
        (
            "futures_close_price",
            "futures_settlement_price",
            "futures_volume",
            "futures_open_interest",
        ),
    )
    duplicates = result.duplicated(FUTURES_KEY, keep=False)
    if duplicates.any():
        raise ValidatedV3Error(
            "ambiguous futures rows share a trade-date/expiry key"
        )
    for column in ("futures_close_price", "futures_settlement_price"):
        if not _finite_positive(result[column]).all():
            raise ValidatedV3Error(
                f"matched futures history has invalid critical field: {column}"
            )
    if (
        (~_finite(result["futures_volume"]))
        | result["futures_volume"].lt(0)
        | (~_finite(result["futures_open_interest"]))
        | result["futures_open_interest"].lt(0)
    ).any():
        raise ValidatedV3Error("futures liquidity contains invalid values")
    return result.sort_values(FUTURES_KEY, kind="stable").reset_index(drop=True)


def build_forward_synchronised_panel(
    options: pd.DataFrame,
    futures: pd.DataFrame,
    *,
    bound_tolerance: float = OPTION_TICK_INR,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Attach matching futures and construct close/settlement version-3 eligibility.

    Rows without a futures match on date and expiry are kept in the rejection
    table and excluded from the returned panel. Ambiguous futures keys and
    invalid matched fields raise errors.
    """

    options = _validate_option_input(options)
    futures = _validate_futures_input(futures)
    merged = options.merge(
        futures,
        on=FUTURES_KEY,
        how="left",
        validate="many_to_one",
        indicator="_futures_merge",
    )
    merged["filter_v3_exact_futures_match"] = merged[
        "_futures_merge"
    ].eq("both")
    merged["state_spot_fbil"] = merged["spot_usdinr"]
    merged["pricing_forward_futures_close"] = merged[
        "futures_close_price"
    ]
    merged["pricing_forward_futures_settlement"] = merged[
        "futures_settlement_price"
    ]

    maturity = merged["years_to_expiry"]
    domestic = merged["india_rate_continuous"]
    foreign = merged["us_rate_continuous"]
    valid_rate_forward = (
        _finite_positive(merged["state_spot_fbil"])
        & _finite(domestic)
        & _finite(foreign)
        & _finite_positive(maturity)
    )
    merged["diagnostic_forward_rate_implied"] = (
        merged["state_spot_fbil"]
        * np.exp((domestic - foreign) * maturity)
    ).where(valid_rate_forward)
    merged["pricing_discount_factor_india"] = np.exp(
        -domestic * maturity
    ).where(_finite(domestic) & _finite_positive(maturity))

    merged["forward_moneyness_futures_close"] = (
        merged["strike"] / merged["pricing_forward_futures_close"]
    ).where(
        _finite_positive(merged["strike"])
        & _finite_positive(merged["pricing_forward_futures_close"])
    )
    merged["log_forward_moneyness_futures_close"] = np.log(
        merged["forward_moneyness_futures_close"]
    )
    merged["forward_moneyness_futures_settlement"] = (
        merged["strike"] / merged["pricing_forward_futures_settlement"]
    ).where(
        _finite_positive(merged["strike"])
        & _finite_positive(merged["pricing_forward_futures_settlement"])
    )
    merged["log_forward_moneyness_futures_settlement"] = np.log(
        merged["forward_moneyness_futures_settlement"]
    )

    close_lower, close_upper = forward_option_bounds(
        merged["option_type"],
        merged["strike"],
        merged["pricing_forward_futures_close"],
        merged["pricing_discount_factor_india"],
    )
    settlement_lower, settlement_upper = forward_option_bounds(
        merged["option_type"],
        merged["strike"],
        merged["pricing_forward_futures_settlement"],
        merged["pricing_discount_factor_india"],
    )
    merged["close_forward_bound_lower"] = close_lower
    merged["close_forward_bound_upper"] = close_upper
    merged["settlement_forward_bound_lower"] = settlement_lower
    merged["settlement_forward_bound_upper"] = settlement_upper
    merged["close_price_within_futures_forward_bounds"] = price_within_bounds(
        merged["close_price"],
        close_lower,
        close_upper,
        tolerance=bound_tolerance,
    )
    merged[
        "settlement_price_within_futures_forward_bounds"
    ] = price_within_bounds(
        merged["settlement_price"],
        settlement_lower,
        settlement_upper,
        tolerance=bound_tolerance,
    )

    merged["filter_v3_valid_option_type"] = merged["option_type"].isin(
        ("CE", "PE")
    )
    merged["filter_v3_finite_positive_strike"] = _finite_positive(
        merged["strike"]
    )
    merged["filter_v3_positive_maturity"] = _finite_positive(maturity)
    merged["filter_v3_valid_india_rate"] = (
        _finite(domestic)
        & merged["india_rate_availability_date"].le(merged["trade_date"])
    )
    merged["filter_v3_finite_positive_close"] = _finite_positive(
        merged["close_price"]
    )
    merged["filter_v3_finite_positive_settlement"] = _finite_positive(
        merged["settlement_price"]
    )
    merged["filter_v3_volume_at_least_100"] = (
        _finite(merged["volume"])
        & merged["volume"].ge(LIQUIDITY_MINIMUM)
    )
    merged["filter_v3_open_interest_at_least_100"] = (
        _finite(merged["open_interest"])
        & merged["open_interest"].ge(LIQUIDITY_MINIMUM)
    )
    merged["filter_v3_close_otm"] = classify_otm(
        merged["option_type"],
        merged["strike"],
        merged["pricing_forward_futures_close"],
    )
    merged["filter_v3_settlement_otm"] = classify_otm(
        merged["option_type"],
        merged["strike"],
        merged["pricing_forward_futures_settlement"],
    )
    merged["filter_v3_close_within_forward_bounds"] = merged[
        "close_price_within_futures_forward_bounds"
    ]
    merged["filter_v3_settlement_within_forward_bounds"] = merged[
        "settlement_price_within_futures_forward_bounds"
    ]
    merged["is_primary_eligible_v3"] = merged[
        list(PRIMARY_FILTERS)
    ].all(axis=1)
    merged["is_settlement_robustness_eligible_v3"] = merged[
        list(ROBUSTNESS_FILTERS)
    ].all(axis=1)

    rejection_columns = [
        *OPTION_KEY,
        "source_contract_id",
        "source_option_file",
        *dict.fromkeys((*PRIMARY_FILTERS, *ROBUSTNESS_FILTERS)),
        "is_primary_eligible_v3",
        "is_settlement_robustness_eligible_v3",
    ]
    rejections = merged[rejection_columns].copy()
    rejections["primary_rejection_reasons"] = rejections.apply(
        lambda row: ";".join(
            column for column in PRIMARY_FILTERS if not bool(row[column])
        ),
        axis=1,
    )
    rejections["settlement_rejection_reasons"] = rejections.apply(
        lambda row: ";".join(
            column for column in ROBUSTNESS_FILTERS if not bool(row[column])
        ),
        axis=1,
    )

    synchronized = merged.loc[
        merged["filter_v3_exact_futures_match"]
    ].drop(columns="_futures_merge")
    critical = (
        "pricing_forward_futures_close",
        "pricing_forward_futures_settlement",
        "pricing_discount_factor_india",
    )
    if not np.isfinite(
        synchronized[list(critical)].to_numpy(dtype=float)
    ).all():
        raise ValidatedV3Error(
            "synchronized rows contain missing critical pricing inputs"
        )
    if not (
        synchronized[
            [
                "pricing_forward_futures_close",
                "pricing_forward_futures_settlement",
                "pricing_discount_factor_india",
            ]
        ]
        > 0.0
    ).all(axis=None):
        raise ValidatedV3Error(
            "synchronized rows contain non-positive critical pricing inputs"
        )
    synchronized = synchronized.sort_values(
        OPTION_KEY, kind="stable"
    ).reset_index(drop=True)
    rejections = rejections.sort_values(
        OPTION_KEY, kind="stable"
    ).reset_index(drop=True)
    return synchronized, rejections


def add_universe_weights(frame: pd.DataFrame) -> pd.DataFrame:
    """Add positive pooled and date-balanced liquidity weights.

    Raw liquidity is ``log1p(volume) + log1p(open_interest)``. Pooled weights
    normalise it over all rows. Within-date weights normalise it within each
    date, and date-balanced weights divide those by the number of dates, so
    every date has the same total weight and the column sums to one.
    """

    if frame.empty:
        raise ValidatedV3Error("cannot weight an empty universe")
    result = frame.copy()
    raw = np.log1p(result["volume"]) + np.log1p(result["open_interest"])
    if not np.isfinite(raw.to_numpy(dtype=float)).all() or raw.le(0).any():
        raise ValidatedV3Error("liquidity weights are not finite and positive")
    result["raw_liquidity_weight_v3"] = raw
    result["pooled_liquidity_weight_v3"] = raw / raw.sum()
    date_totals = raw.groupby(result["trade_date"], sort=False).transform("sum")
    result["within_date_liquidity_weight_v3"] = raw / date_totals
    date_count = result["trade_date"].nunique()
    result["date_balanced_liquidity_weight_v3"] = (
        result["within_date_liquidity_weight_v3"] / date_count
    )
    if not np.isclose(
        result["pooled_liquidity_weight_v3"].sum(),
        1.0,
        rtol=0.0,
        atol=1.0e-12,
    ):
        raise ValidatedV3Error("pooled liquidity weights do not sum to one")
    if not np.isclose(
        result["date_balanced_liquidity_weight_v3"].sum(),
        1.0,
        rtol=0.0,
        atol=1.0e-12,
    ):
        raise ValidatedV3Error("date-balanced weights do not sum to one")
    within = result.groupby("trade_date")[
        "within_date_liquidity_weight_v3"
    ].sum()
    if not np.allclose(within, 1.0, rtol=0.0, atol=1.0e-12):
        raise ValidatedV3Error("within-date weights do not sum to one")
    return result


def build_filter_counts(rejections: pd.DataFrame) -> pd.DataFrame:
    """Build filter counts, alone and in sequence."""

    records: list[dict[str, Any]] = []
    for universe, filters in (
        ("primary_close", PRIMARY_FILTERS),
        ("settlement_robustness", ROBUSTNESS_FILTERS),
    ):
        running = pd.Series(True, index=rejections.index, dtype=bool)
        previous = int(running.sum())
        for order, column in enumerate(filters, start=1):
            flag = rejections[column].astype(bool)
            running &= flag
            remaining = int(running.sum())
            records.append(
                {
                    "universe": universe,
                    "filter_order": order,
                    "filter_column": column,
                    "input_rows": len(rejections),
                    "failed_individually": int((~flag).sum()),
                    "rows_after_sequential_filter": remaining,
                    "rows_removed_at_stage": previous - remaining,
                }
            )
            previous = remaining
    return pd.DataFrame.from_records(records)


def build_date_coverage(
    all_rows: pd.DataFrame,
    synchronized: pd.DataFrame,
    primary: pd.DataFrame,
    robustness: pd.DataFrame,
    daily_state: pd.DataFrame,
) -> pd.DataFrame:
    """Summarise date coverage and check which dates have a full 60-date window."""

    base = (
        all_rows.groupby("trade_date", as_index=False)
        .size()
        .rename(columns={"size": "validated_v2_rows"})
    )

    def counts(frame: pd.DataFrame, name: str) -> pd.DataFrame:
        return (
            frame.groupby("trade_date", as_index=False)
            .size()
            .rename(columns={"size": name})
        )

    coverage = base
    for frame, name in (
        (synchronized, "exact_futures_matched_rows"),
        (primary, "primary_rows"),
        (robustness, "settlement_robustness_rows"),
    ):
        coverage = coverage.merge(
            counts(frame, name),
            on="trade_date",
            how="left",
            validate="one_to_one",
        )
    for column in (
        "exact_futures_matched_rows",
        "primary_rows",
        "settlement_robustness_rows",
    ):
        coverage[column] = coverage[column].fillna(0).astype(int)

    composition = primary.pivot_table(
        index="trade_date",
        columns="option_type",
        values="strike",
        aggfunc="size",
        fill_value=0,
    ).rename(columns={"CE": "primary_ce_rows", "PE": "primary_pe_rows"})
    coverage = coverage.merge(
        composition.reset_index(),
        on="trade_date",
        how="left",
        validate="one_to_one",
    )
    for column in ("primary_ce_rows", "primary_pe_rows"):
        if column not in coverage:
            coverage[column] = 0
        coverage[column] = coverage[column].fillna(0).astype(int)

    state = _normalise_dates(daily_state, ("trade_date",))
    if state["trade_date"].duplicated().any():
        raise ValidatedV3Error("daily state is not unique by trade date")
    rv20 = pd.to_numeric(
        state["lag1_realised_volatility_20d"],
        errors="coerce",
    )
    state_flags = pd.DataFrame(
        {
            "trade_date": state["trade_date"],
            "valid_lag1_rv20": np.isfinite(rv20.to_numpy(dtype=float))
            & rv20.gt(0).fillna(False).to_numpy(),
        }
    )
    coverage = coverage.merge(
        state_flags,
        on="trade_date",
        how="left",
        validate="one_to_one",
    )
    coverage["valid_lag1_rv20"] = coverage["valid_lag1_rv20"].fillna(
        False
    )
    coverage["primary_at_least_10"] = coverage["primary_rows"].ge(10)
    coverage["comparison_date_eligible"] = (
        coverage["primary_at_least_10"] & coverage["valid_lag1_rv20"]
    )
    coverage = coverage.sort_values("trade_date", kind="stable").reset_index(
        drop=True
    )
    eligible_dates = coverage.loc[
        coverage["comparison_date_eligible"], "trade_date"
    ].tolist()
    prior_counts = {
        trade_date: index for index, trade_date in enumerate(eligible_dates)
    }
    coverage["preceding_eligible_date_count"] = coverage["trade_date"].map(
        prior_counts
    ).fillna(0).astype(int)
    coverage["supports_preceding_60_eligible_dates"] = (
        coverage["comparison_date_eligible"]
        & coverage["preceding_eligible_date_count"].ge(60)
    )
    return coverage


def build_matched_pair_diagnostics(
    synchronized: pd.DataFrame,
    *,
    tick_size: float = OPTION_TICK_INR,
) -> pd.DataFrame:
    """Construct call-put forward-parity diagnostics for the full history."""

    if not math.isfinite(tick_size) or tick_size <= 0.0:
        raise ValueError("tick size must be finite and positive")
    calls = synchronized.loc[synchronized["option_type"].eq("CE")].copy()
    puts = synchronized.loc[synchronized["option_type"].eq("PE")].copy()
    pairs = calls.merge(
        puts,
        on=PAIR_KEY,
        how="inner",
        suffixes=("_call", "_put"),
        validate="one_to_one",
    )
    if pairs.empty:
        raise ValidatedV3Error("no exact call-put pairs are available")
    aligned_fields = (
        "years_to_expiry",
        "state_spot_fbil",
        "india_rate_continuous",
        "us_rate_continuous",
        "pricing_forward_futures_close",
        "pricing_forward_futures_settlement",
        "pricing_discount_factor_india",
    )
    for field in aligned_fields:
        left = pairs[f"{field}_call"].to_numpy(dtype=float)
        right = pairs[f"{field}_put"].to_numpy(dtype=float)
        if not np.allclose(left, right, rtol=0.0, atol=1.0e-12):
            raise ValidatedV3Error(
                f"matched option legs disagree on date-expiry field: {field}"
            )

    strike = pairs["strike"].to_numpy(dtype=float)
    maturity = pairs["years_to_expiry_call"].to_numpy(dtype=float)
    domestic = pairs["india_rate_continuous_call"].to_numpy(dtype=float)
    foreign = pairs["us_rate_continuous_call"].to_numpy(dtype=float)
    spot = pairs["state_spot_fbil_call"].to_numpy(dtype=float)
    discount = pairs["pricing_discount_factor_india_call"].to_numpy(
        dtype=float
    )
    forward_close = pairs[
        "pricing_forward_futures_close_call"
    ].to_numpy(dtype=float)
    forward_settlement = pairs[
        "pricing_forward_futures_settlement_call"
    ].to_numpy(dtype=float)
    call_close = pairs["close_price_call"].to_numpy(dtype=float)
    put_close = pairs["close_price_put"].to_numpy(dtype=float)
    call_settlement = pairs["settlement_price_call"].to_numpy(dtype=float)
    put_settlement = pairs["settlement_price_put"].to_numpy(dtype=float)
    settlement_valid = (
        np.isfinite(call_settlement)
        & np.isfinite(put_settlement)
        & (call_settlement > 0.0)
        & (put_settlement > 0.0)
    )
    rate_forward = spot * np.exp((domestic - foreign) * maturity)
    option_forward_close = strike + (call_close - put_close) / discount
    option_forward_settlement = np.where(
        settlement_valid,
        strike + (call_settlement - put_settlement) / discount,
        np.nan,
    )
    close_residual_future = (
        call_close - put_close - discount * (forward_close - strike)
    )
    close_residual_rate = (
        call_close - put_close - discount * (rate_forward - strike)
    )
    settlement_residual_future = np.where(
        settlement_valid,
        call_settlement
        - put_settlement
        - discount * (forward_settlement - strike),
        np.nan,
    )
    minimum_volume = np.minimum(
        pairs["volume_call"].to_numpy(dtype=float),
        pairs["volume_put"].to_numpy(dtype=float),
    )
    minimum_open_interest = np.minimum(
        pairs["open_interest_call"].to_numpy(dtype=float),
        pairs["open_interest_put"].to_numpy(dtype=float),
    )
    output = pd.DataFrame(
        {
            "trade_date": pairs["trade_date"],
            "expiry_date": pairs["expiry_date"],
            "strike": strike,
            "years_to_expiry": maturity,
            "state_spot_fbil": spot,
            "india_rate_continuous": domestic,
            "us_rate_continuous": foreign,
            "pricing_discount_factor_india": discount,
            "diagnostic_forward_rate_implied": rate_forward,
            "pricing_forward_futures_close": forward_close,
            "pricing_forward_futures_settlement": forward_settlement,
            "option_parity_implied_forward_close": option_forward_close,
            "option_parity_implied_forward_settlement": (
                option_forward_settlement
            ),
            "forward_residual_close_vs_rate": (
                option_forward_close - rate_forward
            ),
            "forward_residual_close_vs_futures_close": (
                option_forward_close - forward_close
            ),
            "forward_residual_settlement_vs_futures_settlement": (
                option_forward_settlement - forward_settlement
            ),
            "parity_residual_close_vs_rate_inr": close_residual_rate,
            "parity_residual_close_vs_futures_inr": close_residual_future,
            "parity_residual_close_vs_futures_ticks": (
                close_residual_future / tick_size
            ),
            "parity_residual_close_vs_futures_spot_fraction": (
                close_residual_future / spot
            ),
            "parity_residual_settlement_vs_futures_inr": (
                settlement_residual_future
            ),
            "parity_residual_settlement_vs_futures_ticks": (
                settlement_residual_future / tick_size
            ),
            "call_volume": pairs["volume_call"].to_numpy(dtype=float),
            "put_volume": pairs["volume_put"].to_numpy(dtype=float),
            "call_open_interest": pairs[
                "open_interest_call"
            ].to_numpy(dtype=float),
            "put_open_interest": pairs[
                "open_interest_put"
            ].to_numpy(dtype=float),
            "pair_minimum_volume": minimum_volume,
            "pair_minimum_open_interest": minimum_open_interest,
            "liquid_pair_both_legs_100": (
                (minimum_volume >= LIQUIDITY_MINIMUM)
                & (minimum_open_interest >= LIQUIDITY_MINIMUM)
            ),
            "log_forward_moneyness_futures_close": np.log(
                strike / forward_close
            ),
        }
    )
    identity_error = (
        output["parity_residual_close_vs_futures_inr"]
        - output["pricing_discount_factor_india"]
        * output["forward_residual_close_vs_futures_close"]
    )
    if identity_error.abs().max() > 1.0e-11:
        raise ValidatedV3Error("forward and discounted parity identities differ")
    if output[PAIR_KEY].duplicated().any():
        raise ValidatedV3Error("matched-pair economic keys are not unique")
    return output.sort_values(PAIR_KEY, kind="stable").reset_index(drop=True)


def _finite_array(series: pd.Series) -> np.ndarray:
    values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    return values[np.isfinite(values)]


def _summary_statistics(values: np.ndarray, prefix: str) -> dict[str, float]:
    if not values.size:
        return {
            f"{prefix}_mean": math.nan,
            f"{prefix}_median": math.nan,
            f"{prefix}_mae": math.nan,
            f"{prefix}_rmse": math.nan,
            f"{prefix}_iqr": math.nan,
            f"{prefix}_mad": math.nan,
        }
    median = float(np.median(values))
    return {
        f"{prefix}_mean": float(np.mean(values)),
        f"{prefix}_median": median,
        f"{prefix}_mae": float(np.mean(np.abs(values))),
        f"{prefix}_rmse": float(np.sqrt(np.mean(values**2))),
        f"{prefix}_iqr": float(
            np.quantile(values, 0.75) - np.quantile(values, 0.25)
        ),
        f"{prefix}_mad": float(np.median(np.abs(values - median))),
    }


def summarise_pairs(pairs: pd.DataFrame) -> dict[str, int | float]:
    """Summarize full-history or grouped futures-parity diagnostics."""

    if pairs.empty:
        raise ValidatedV3Error("cannot summarize an empty pair frame")
    record: dict[str, int | float] = {
        "pair_count": int(len(pairs)),
        "liquid_pair_count_both_legs_100": int(
            pairs["liquid_pair_both_legs_100"].sum()
        ),
        "valid_settlement_pair_count": int(
            _finite(
                pairs["option_parity_implied_forward_settlement"]
            ).sum()
        ),
    }
    for prefix, column in (
        (
            "option_forward_close",
            "option_parity_implied_forward_close",
        ),
        (
            "option_forward_settlement",
            "option_parity_implied_forward_settlement",
        ),
        (
            "close_forward_vs_rate",
            "forward_residual_close_vs_rate",
        ),
        (
            "close_forward_vs_futures_close",
            "forward_residual_close_vs_futures_close",
        ),
        (
            "settlement_forward_vs_futures_settlement",
            "forward_residual_settlement_vs_futures_settlement",
        ),
        (
            "close_parity_vs_futures_inr",
            "parity_residual_close_vs_futures_inr",
        ),
        (
            "settlement_parity_vs_futures_inr",
            "parity_residual_settlement_vs_futures_inr",
        ),
    ):
        record.update(
            _summary_statistics(_finite_array(pairs[column]), prefix)
        )
    return record


def build_date_expiry_coherence(pairs: pd.DataFrame) -> pd.DataFrame:
    """Return one forward-coherence summary per exact date and expiry."""

    records: list[dict[str, Any]] = []
    for (trade_date, expiry_date), group in pairs.groupby(
        ["trade_date", "expiry_date"],
        sort=True,
        observed=True,
    ):
        records.append(
            {
                "trade_date": trade_date,
                "expiry_date": expiry_date,
                **summarise_pairs(group),
            }
        )
    return pd.DataFrame.from_records(records).sort_values(
        ["trade_date", "expiry_date"], kind="stable"
    ).reset_index(drop=True)


def validate_daily_state_clone(
    v2_daily_state: pd.DataFrame,
    v3_daily_state: pd.DataFrame,
) -> None:
    """Check that all version-2 state fields were copied without recalculation."""

    missing = sorted(set(v2_daily_state.columns) - set(v3_daily_state.columns))
    if missing:
        raise ValidatedV3Error(f"v3 daily state dropped v2 fields: {missing}")
    left = v2_daily_state.copy()
    right = v3_daily_state[list(v2_daily_state.columns)].copy()
    if not left.equals(right):
        raise ValidatedV3Error(
            "v3 daily state differs from frozen v2 state fields"
        )
    if "state_spot_fbil" not in v3_daily_state:
        raise ValidatedV3Error("v3 daily state lacks explicit FBIL spot alias")
    spot = pd.to_numeric(v3_daily_state["spot_usdinr"], errors="coerce")
    alias = pd.to_numeric(v3_daily_state["state_spot_fbil"], errors="coerce")
    if not np.array_equal(
        spot.to_numpy(dtype=float),
        alias.to_numpy(dtype=float),
        equal_nan=True,
    ):
        raise ValidatedV3Error("state_spot_fbil differs from frozen FBIL spot")


def build_data_dictionary() -> pd.DataFrame:
    """Return definitions for v3-added concepts and research-universe fields."""

    rows = [
        (
            "state_spot_fbil",
            "Frozen FBIL USD/INR reference rate used only for state construction and diagnostics.",
            "INR per USD",
            "validated-v2 FBIL series",
            "Observed FBIL publication; not an NSE close and not derived from futures.",
        ),
        (
            "pricing_forward_futures_close",
            "Exact same-trade-date, same-expiry NSE USD/INR futures close used as the primary pricing forward.",
            "INR per USD",
            "historical NSE currency bhavcopy",
            "Contemporaneous valuation input; never used as a lagged state.",
        ),
        (
            "pricing_forward_futures_settlement",
            "Exact same-date, same-expiry NSE futures settlement used only for robustness.",
            "INR per USD",
            "historical NSE currency bhavcopy",
            "Contemporaneous robustness valuation input.",
        ),
        (
            "diagnostic_forward_rate_implied",
            "S_fbil * exp((r_india-r_us)*T); diagnostic, not the primary pricing forward.",
            "INR per USD",
            "validated-v2 point-in-time inputs",
            "Reflects non-synchronous spot measurement and market basis.",
        ),
        (
            "pricing_discount_factor_india",
            "exp(-r_india*T), using the point-in-time continuously compounded India rate.",
            "unitless",
            "validated-v2 point-in-time India rate",
            "Rate availability date is no later than trade date.",
        ),
        (
            "forward_moneyness_futures_close",
            "K / pricing_forward_futures_close.",
            "unitless",
            "derived",
            "Primary forward moneyness.",
        ),
        (
            "log_forward_moneyness_futures_close",
            "log(K / pricing_forward_futures_close).",
            "log ratio",
            "derived",
            "Primary forward moneyness.",
        ),
        (
            "close_forward_bound_lower",
            "Call: max(D_d(F-K),0); put: max(D_d(K-F),0), using futures close.",
            "INR",
            "derived",
            "One INR 0.0025 tick is the explicit validation tolerance.",
        ),
        (
            "close_forward_bound_upper",
            "Call: D_d*F; put: D_d*K, using futures close.",
            "INR",
            "derived",
            "Prices are never clipped.",
        ),
        (
            "is_primary_eligible_v3",
            "Close-price, exact-futures, liquid OTM, forward-bound eligible research row.",
            "boolean",
            "derived",
            "OTM is PE for K<F and CE for K>=F; volume and OI are each at least 100.",
        ),
        (
            "is_settlement_robustness_eligible_v3",
            "Settlement-price robustness row under settlement-forward OTM and bound rules.",
            "boolean",
            "derived",
            "Never the primary target.",
        ),
        (
            "raw_liquidity_weight_v3",
            "log1p(option volume) + log1p(option open interest).",
            "unitless",
            "derived",
            "Computed only within an eligible universe.",
        ),
        (
            "pooled_liquidity_weight_v3",
            "Raw liquidity weight normalized to sum to one over the universe.",
            "unitless",
            "derived",
            "No calibration sample is created.",
        ),
        (
            "date_balanced_liquidity_weight_v3",
            "Within-date normalized liquidity weight divided by number of dates.",
            "unitless",
            "derived",
            "Each date has equal total weight; the full universe sums to one.",
        ),
    ]
    return pd.DataFrame(
        rows,
        columns=(
            "column",
            "definition",
            "units",
            "source",
            "timing_or_policy",
        ),
    )
