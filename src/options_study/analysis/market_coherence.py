"""Market-coherence diagnostics for validated USD/INR options.

Call and put closing prices are matched on trade date, expiry and strike.
Each pair's put-call-parity forward is compared with the rate-implied
forward and with the same-day NSE USD/INR futures price for the same expiry.
The module checks market prices only; model prices are validated elsewhere.
"""

from __future__ import annotations

import io
import math
import re
import zipfile
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

MARKET_TICK_INR = 0.0025
LIQUID_LEG_MINIMUM = 100.0
HIGH_LIQUIDITY_LEG_MINIMUM = 1_000.0
PAIR_KEY = ["trade_date", "expiry_date", "strike"]
OPTION_KEY = [*PAIR_KEY, "option_type"]

FUTURES_CONTRACT_PATTERN = re.compile(
    r"^FUTCURUSDINR(?P<expiry>\d{2}-[A-Z]{3}-\d{4})$",
    re.IGNORECASE,
)

OPTION_AUDIT_COLUMNS = (
    "test_date",
    "trade_date",
    "expiry_date",
    "days_to_expiry",
    "years_to_expiry",
    "option_type",
    "strike",
    "market_price",
    "close_price",
    "settlement_price",
    "volume",
    "open_interest",
    "spot_usdinr",
    "india_rate_continuous",
    "us_rate_continuous",
    "source_contract_id",
    "source_option_file",
    "is_primary_eligible",
    "lag1_realised_volatility_20d",
)

FUTURES_NUMERIC_COLUMNS = {
    "CLOSE_PRIC": "futures_close_price",
    "SETTLEMENT": "futures_settlement_price",
    "TRD_NO_CON": "futures_volume",
    "OI_NO_CON": "futures_open_interest",
}


class MarketCoherenceError(ValueError):
    """Raised when an audit input or financial identity is inconsistent."""


def _normalise_dates(frame: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    """Return a copy with normalized, timezone-naive date columns."""

    result = frame.copy()
    for column in columns:
        parsed = pd.to_datetime(result[column], errors="coerce")
        if parsed.isna().any():
            raise MarketCoherenceError(f"{column} contains an invalid date")
        result[column] = parsed.dt.tz_localize(None).dt.normalize()
    return result


def _nested_csv_members(content: bytes) -> Iterable[tuple[str, bytes]]:
    """Yield CSV members from either level of an NSE nested archive."""

    with zipfile.ZipFile(io.BytesIO(content)) as outer:
        for outer_name in sorted(outer.namelist()):
            outer_bytes = outer.read(outer_name)
            if outer_name.upper().endswith(".CSV"):
                yield outer_name, outer_bytes
                continue
            if not outer_name.upper().endswith(".ZIP"):
                continue
            with zipfile.ZipFile(io.BytesIO(outer_bytes)) as inner:
                for inner_name in sorted(inner.namelist()):
                    if inner_name.upper().endswith(".CSV"):
                        yield f"{outer_name}::{inner_name}", inner.read(inner_name)


def parse_usdinr_futures_archive(
    archive_path: Path,
    trade_date: pd.Timestamp | str,
) -> pd.DataFrame:
    """Parse all exact USD/INR futures contracts from one legacy bhavcopy."""

    if not archive_path.is_file():
        raise FileNotFoundError(archive_path)
    normalized_trade_date = pd.Timestamp(trade_date).normalize()
    records: list[dict[str, Any]] = []
    try:
        members = list(_nested_csv_members(archive_path.read_bytes()))
    except (OSError, zipfile.BadZipFile) as exc:
        raise MarketCoherenceError(
            f"invalid NSE bhavcopy archive {archive_path}: {exc}"
        ) from exc

    for member_name, member_bytes in members:
        raw = pd.read_csv(
            io.BytesIO(member_bytes),
            dtype=str,
            keep_default_na=False,
        )
        raw.columns = [str(column).strip() for column in raw.columns]
        required = {"CONTRACT_D", *FUTURES_NUMERIC_COLUMNS}
        if not required.issubset(raw.columns):
            continue
        contracts = raw["CONTRACT_D"].astype(str).str.strip().str.upper()
        parsed = contracts.str.extract(FUTURES_CONTRACT_PATTERN)
        selected = raw.loc[parsed["expiry"].notna()].copy()
        if selected.empty:
            continue
        parsed = parsed.loc[selected.index]
        for index, row in selected.iterrows():
            expiry = pd.to_datetime(
                parsed.loc[index, "expiry"],
                format="%d-%b-%Y",
                errors="coerce",
            )
            if pd.isna(expiry):
                raise MarketCoherenceError(
                    f"invalid futures expiry in {archive_path}: "
                    f"{contracts.loc[index]}"
                )
            record: dict[str, Any] = {
                "trade_date": normalized_trade_date,
                "expiry_date": pd.Timestamp(expiry).normalize(),
                "futures_contract_id": contracts.loc[index],
                "source_futures_file": (
                    f"{archive_path.as_posix()}::{member_name}"
                ),
            }
            for source, target in FUTURES_NUMERIC_COLUMNS.items():
                record[target] = pd.to_numeric(
                    pd.Series([row[source]]).replace(
                        {"": np.nan, "-": np.nan, "--": np.nan}
                    ),
                    errors="coerce",
                ).iloc[0]
            records.append(record)

    if not records:
        raise MarketCoherenceError(
            f"archive has no USD/INR futures records: {archive_path}"
        )
    futures = pd.DataFrame.from_records(records)
    value_columns = list(FUTURES_NUMERIC_COLUMNS.values())
    duplicate_rows = futures.duplicated(
        ["trade_date", "expiry_date"],
        keep=False,
    )
    for _, group in futures.loc[duplicate_rows].groupby(
        ["trade_date", "expiry_date"],
        sort=False,
    ):
        if any(group[column].nunique(dropna=False) > 1 for column in value_columns):
            raise MarketCoherenceError(
                "conflicting futures rows share a trade-date/expiry key"
            )
    futures = (
        futures.sort_values(
            ["trade_date", "expiry_date", "source_futures_file"],
            kind="stable",
        )
        .drop_duplicates(["trade_date", "expiry_date"], keep="first")
        .reset_index(drop=True)
    )
    if futures[["trade_date", "expiry_date"]].duplicated().any():
        raise MarketCoherenceError("futures economic keys are not unique")
    return futures


def load_usdinr_futures_history(
    archive_directory: Path,
    trade_dates: Iterable[pd.Timestamp | str],
) -> tuple[pd.DataFrame, tuple[Path, ...]]:
    """Load dated futures archives from disk without downloading or forward-filling."""

    dates = sorted({pd.Timestamp(value).normalize() for value in trade_dates})
    frames: list[pd.DataFrame] = []
    paths: list[Path] = []
    missing: list[str] = []
    for trade_date in dates:
        path = archive_directory / f"cd_bhavcopy_{trade_date:%Y%m%d}.zip"
        if not path.is_file():
            missing.append(trade_date.date().isoformat())
            continue
        frames.append(parse_usdinr_futures_archive(path, trade_date))
        paths.append(path)
    if missing:
        raise MarketCoherenceError(
            "missing local NSE futures archives for test dates: "
            + ", ".join(missing)
        )
    if not frames:
        raise MarketCoherenceError("no local futures history was loaded")
    futures = pd.concat(frames, ignore_index=True)
    if futures[["trade_date", "expiry_date"]].duplicated().any():
        raise MarketCoherenceError(
            "combined futures history has duplicate date/expiry keys"
        )
    return futures.sort_values(
        ["trade_date", "expiry_date"],
        kind="stable",
    ).reset_index(drop=True), tuple(paths)


def validate_test_option_rows(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate the market fields of the Standard VG v2 test contracts."""

    missing = sorted(set(OPTION_AUDIT_COLUMNS) - set(frame.columns))
    if missing:
        raise MarketCoherenceError(f"option input lacks columns: {missing}")
    options = _normalise_dates(frame, ("test_date", "trade_date", "expiry_date"))
    if not options["test_date"].equals(options["trade_date"]):
        raise MarketCoherenceError("test_date and trade_date are inconsistent")
    if options[OPTION_KEY].duplicated().any():
        raise MarketCoherenceError("option test rows have duplicate economic keys")
    if not options["option_type"].isin(["CE", "PE"]).all():
        raise MarketCoherenceError("option rows contain an invalid call/put code")
    for column in (
        "years_to_expiry",
        "strike",
        "market_price",
        "close_price",
        "settlement_price",
        "volume",
        "open_interest",
        "spot_usdinr",
        "india_rate_continuous",
        "us_rate_continuous",
        "lag1_realised_volatility_20d",
    ):
        options[column] = pd.to_numeric(options[column], errors="coerce")
    required_finite = (
        "years_to_expiry",
        "strike",
        "market_price",
        "close_price",
        "volume",
        "open_interest",
        "spot_usdinr",
        "india_rate_continuous",
        "us_rate_continuous",
        "lag1_realised_volatility_20d",
    )
    if not np.isfinite(options[list(required_finite)].to_numpy(dtype=float)).all():
        raise MarketCoherenceError("option input has non-finite required values")
    if (
        options["years_to_expiry"].le(0).any()
        or options["strike"].le(0).any()
        or options["market_price"].le(0).any()
        or options["spot_usdinr"].le(0).any()
        or options["lag1_realised_volatility_20d"].le(0).any()
    ):
        raise MarketCoherenceError("option input violates positive-value rules")
    if not np.array_equal(
        options["market_price"].to_numpy(dtype=float),
        options["close_price"].to_numpy(dtype=float),
    ):
        raise MarketCoherenceError("market_price is not exactly close_price")
    eligible = options["is_primary_eligible"]
    if not eligible.astype(bool).all():
        raise MarketCoherenceError("test input contains an ineligible option row")
    return options.sort_values(OPTION_KEY, kind="stable").reset_index(drop=True)


def _assert_pair_field_alignment(pairs: pd.DataFrame, field: str) -> None:
    """Require call and put market inputs to agree at the matched key."""

    call_values = pairs[f"{field}_call"].to_numpy(dtype=float)
    put_values = pairs[f"{field}_put"].to_numpy(dtype=float)
    if not np.allclose(call_values, put_values, rtol=0.0, atol=1.0e-12):
        raise MarketCoherenceError(
            f"matched calls and puts disagree on {field}"
        )


def _liquidity_groups(
    minimum_volume: np.ndarray,
    minimum_open_interest: np.ndarray,
) -> np.ndarray:
    """Classify pair liquidity using the weaker call/put leg."""

    return np.select(
        [
            (minimum_volume <= 0.0) | (minimum_open_interest <= 0.0),
            (minimum_volume < LIQUID_LEG_MINIMUM)
            | (minimum_open_interest < LIQUID_LEG_MINIMUM),
            (minimum_volume < HIGH_LIQUIDITY_LEG_MINIMUM)
            | (minimum_open_interest < HIGH_LIQUIDITY_LEG_MINIMUM),
        ],
        [
            "inactive_one_leg",
            "thin_below_100",
            "active_100_to_999",
        ],
        default="high_1000_plus",
    )


def _moneyness_groups(log_moneyness: np.ndarray) -> np.ndarray:
    """Classify strike relative to the rate-implied forward."""

    return np.select(
        [
            log_moneyness < -0.01,
            log_moneyness < -0.0025,
            log_moneyness <= 0.0025,
            log_moneyness <= 0.01,
        ],
        [
            "deep_below_rate_forward",
            "below_rate_forward",
            "near_rate_forward",
            "above_rate_forward",
        ],
        default="deep_above_rate_forward",
    )


def build_matched_option_pairs(
    option_rows: pd.DataFrame,
    futures: pd.DataFrame,
    *,
    tick_size: float = MARKET_TICK_INR,
) -> pd.DataFrame:
    """Build exact CE/PE pairs and all requested forward diagnostics."""

    if not math.isfinite(tick_size) or tick_size <= 0.0:
        raise ValueError("tick_size must be finite and positive")
    options = validate_test_option_rows(option_rows)
    futures = _normalise_dates(futures, ("trade_date", "expiry_date"))
    if futures[["trade_date", "expiry_date"]].duplicated().any():
        raise MarketCoherenceError("futures keys are not unique")

    calls = options.loc[options["option_type"].eq("CE")].copy()
    puts = options.loc[options["option_type"].eq("PE")].copy()
    pairs = calls.merge(
        puts,
        on=PAIR_KEY,
        how="inner",
        suffixes=("_call", "_put"),
        validate="one_to_one",
    )
    if pairs.empty:
        raise MarketCoherenceError("no matched call-put pairs were available")
    for field in (
        "days_to_expiry",
        "years_to_expiry",
        "spot_usdinr",
        "india_rate_continuous",
        "us_rate_continuous",
        "lag1_realised_volatility_20d",
    ):
        _assert_pair_field_alignment(pairs, field)

    pairs = pairs.merge(
        futures,
        on=["trade_date", "expiry_date"],
        how="left",
        validate="many_to_one",
    )
    maturity = pairs["years_to_expiry_call"].to_numpy(dtype=float)
    strike = pairs["strike"].to_numpy(dtype=float)
    spot = pairs["spot_usdinr_call"].to_numpy(dtype=float)
    domestic = pairs["india_rate_continuous_call"].to_numpy(dtype=float)
    foreign = pairs["us_rate_continuous_call"].to_numpy(dtype=float)
    call_close = pairs["close_price_call"].to_numpy(dtype=float)
    put_close = pairs["close_price_put"].to_numpy(dtype=float)
    call_settlement = pairs["settlement_price_call"].to_numpy(dtype=float)
    put_settlement = pairs["settlement_price_put"].to_numpy(dtype=float)
    call_volume = pairs["volume_call"].to_numpy(dtype=float)
    put_volume = pairs["volume_put"].to_numpy(dtype=float)
    call_open_interest = pairs["open_interest_call"].to_numpy(dtype=float)
    put_open_interest = pairs["open_interest_put"].to_numpy(dtype=float)

    domestic_growth = np.exp(domestic * maturity)
    domestic_discount = np.exp(-domestic * maturity)
    foreign_discount = np.exp(-foreign * maturity)
    rate_forward = spot * np.exp((domestic - foreign) * maturity)
    discounted_parity_value = (
        spot * foreign_discount - strike * domestic_discount
    )
    option_forward_close = (
        strike + domestic_growth * (call_close - put_close)
    )
    close_parity_residual = (
        call_close - put_close - discounted_parity_value
    )
    settlement_valid = np.isfinite(call_settlement) & np.isfinite(put_settlement)
    option_forward_settlement = np.where(
        settlement_valid,
        strike + domestic_growth * (call_settlement - put_settlement),
        np.nan,
    )
    settlement_parity_residual = np.where(
        settlement_valid,
        call_settlement - put_settlement - discounted_parity_value,
        np.nan,
    )
    implied_spot_close = option_forward_close * np.exp(
        -(domestic - foreign) * maturity
    )
    implied_spot_settlement = option_forward_settlement * np.exp(
        -(domestic - foreign) * maturity
    )

    parity_identity_error = close_parity_residual - domestic_discount * (
        option_forward_close - rate_forward
    )
    if np.nanmax(np.abs(parity_identity_error)) > 1.0e-11:
        raise MarketCoherenceError(
            "forward and discounted parity identities disagree"
        )

    minimum_volume = np.minimum(call_volume, put_volume)
    minimum_open_interest = np.minimum(
        call_open_interest,
        put_open_interest,
    )
    pair_liquidity_score = np.log1p(minimum_volume) + np.log1p(
        minimum_open_interest
    )
    log_rate_forward_moneyness = np.log(strike / rate_forward)
    futures_close = pairs["futures_close_price"].to_numpy(dtype=float)
    futures_settlement = pairs["futures_settlement_price"].to_numpy(dtype=float)
    futures_available = np.isfinite(futures_close) & (futures_close > 0.0)
    futures_settlement_available = (
        np.isfinite(futures_settlement) & (futures_settlement > 0.0)
    )
    use_call_as_otm = futures_available & (strike >= futures_close)
    otm_close = np.where(use_call_as_otm, call_close, put_close)
    otm_settlement = np.where(
        use_call_as_otm,
        call_settlement,
        put_settlement,
    )
    otm_volume = np.where(use_call_as_otm, call_volume, put_volume)
    otm_open_interest = np.where(
        use_call_as_otm,
        call_open_interest,
        put_open_interest,
    )

    output = pd.DataFrame(
        {
            "trade_date": pairs["trade_date"],
            "expiry_date": pairs["expiry_date"],
            "strike": strike,
            "days_to_expiry": pairs["days_to_expiry_call"].astype(int),
            "years_to_expiry": maturity,
            "spot_usdinr": spot,
            "india_rate_continuous": domestic,
            "us_rate_continuous": foreign,
            "rate_implied_forward": rate_forward,
            "call_close_price": call_close,
            "put_close_price": put_close,
            "call_settlement_price": call_settlement,
            "put_settlement_price": put_settlement,
            "call_volume": call_volume,
            "put_volume": put_volume,
            "call_open_interest": call_open_interest,
            "put_open_interest": put_open_interest,
            "pair_minimum_volume": minimum_volume,
            "pair_total_volume": call_volume + put_volume,
            "pair_minimum_open_interest": minimum_open_interest,
            "pair_total_open_interest": (
                call_open_interest + put_open_interest
            ),
            "pair_liquidity_score": pair_liquidity_score,
            "liquidity_group": _liquidity_groups(
                minimum_volume,
                minimum_open_interest,
            ),
            "liquid_pair_both_legs_100": (
                (minimum_volume >= LIQUID_LEG_MINIMUM)
                & (minimum_open_interest >= LIQUID_LEG_MINIMUM)
            ),
            "log_rate_forward_moneyness": log_rate_forward_moneyness,
            "moneyness_group": _moneyness_groups(
                log_rate_forward_moneyness
            ),
            "option_implied_forward_close": option_forward_close,
            "option_implied_forward_settlement": option_forward_settlement,
            "parity_implied_spot_close": implied_spot_close,
            "parity_implied_spot_settlement": implied_spot_settlement,
            "close_forward_residual_vs_rate": (
                option_forward_close - rate_forward
            ),
            "settlement_forward_residual_vs_rate": (
                option_forward_settlement - rate_forward
            ),
            "close_parity_residual_inr": close_parity_residual,
            "close_parity_residual_ticks": close_parity_residual / tick_size,
            "close_parity_residual_spot_fraction": (
                close_parity_residual / spot
            ),
            "settlement_parity_residual_inr": settlement_parity_residual,
            "settlement_parity_residual_ticks": (
                settlement_parity_residual / tick_size
            ),
            "settlement_parity_residual_spot_fraction": (
                settlement_parity_residual / spot
            ),
            "futures_contract_id": pairs["futures_contract_id"],
            "futures_close_price": futures_close,
            "futures_settlement_price": futures_settlement,
            "futures_volume": pairs["futures_volume"],
            "futures_open_interest": pairs["futures_open_interest"],
            "source_futures_file": pairs["source_futures_file"],
            "futures_close_available": futures_available,
            "futures_settlement_available": futures_settlement_available,
            "futures_close_residual_vs_rate": futures_close - rate_forward,
            "futures_settlement_residual_vs_rate": (
                futures_settlement - rate_forward
            ),
            "close_forward_residual_vs_futures_close": (
                option_forward_close - futures_close
            ),
            "close_forward_residual_vs_futures_settlement": (
                option_forward_close - futures_settlement
            ),
            "settlement_forward_residual_vs_futures_close": (
                option_forward_settlement - futures_close
            ),
            "settlement_forward_residual_vs_futures_settlement": (
                option_forward_settlement - futures_settlement
            ),
            "otm_option_type_by_futures_close": np.where(
                use_call_as_otm,
                "CE",
                "PE",
            ),
            "otm_close_price": otm_close,
            "otm_settlement_price": otm_settlement,
            "otm_volume": otm_volume,
            "otm_open_interest": otm_open_interest,
            "liquid_otm_option_100": (
                futures_available
                & (otm_volume >= LIQUID_LEG_MINIMUM)
                & (otm_open_interest >= LIQUID_LEG_MINIMUM)
            ),
            "call_source_contract_id": pairs["source_contract_id_call"],
            "put_source_contract_id": pairs["source_contract_id_put"],
            "call_source_option_file": pairs["source_option_file_call"],
            "put_source_option_file": pairs["source_option_file_put"],
        }
    )
    output = output.sort_values(PAIR_KEY, kind="stable").reset_index(drop=True)
    if output[PAIR_KEY].duplicated().any():
        raise MarketCoherenceError("pair output keys are not unique")
    return output


def _finite_values(series: pd.Series) -> np.ndarray:
    """Return only finite numeric values from a series."""

    values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    return values[np.isfinite(values)]


def _mean(values: np.ndarray) -> float:
    return float(np.mean(values)) if values.size else math.nan


def _median(values: np.ndarray) -> float:
    return float(np.median(values)) if values.size else math.nan


def _mae(values: np.ndarray) -> float:
    return float(np.mean(np.abs(values))) if values.size else math.nan


def _rmse(values: np.ndarray) -> float:
    return float(np.sqrt(np.mean(values**2))) if values.size else math.nan


def _iqr(values: np.ndarray) -> float:
    if not values.size:
        return math.nan
    return float(np.quantile(values, 0.75) - np.quantile(values, 0.25))


def _mad(values: np.ndarray) -> float:
    if not values.size:
        return math.nan
    median = np.median(values)
    return float(np.median(np.abs(values - median)))


def summarise_pair_frame(frame: pd.DataFrame) -> dict[str, float | int]:
    """Summarise forward alignment, parity, dispersion, and liquidity."""

    if frame.empty:
        raise MarketCoherenceError("cannot summarise an empty pair frame")
    close_forward = _finite_values(frame["option_implied_forward_close"])
    settlement_forward = _finite_values(
        frame["option_implied_forward_settlement"]
    )
    metrics: dict[str, float | int] = {
        "pair_count": int(len(frame)),
        "unique_dates": int(frame["trade_date"].nunique()),
        "unique_expiries": int(frame["expiry_date"].nunique()),
        "liquid_pair_count_both_legs_100": int(
            frame["liquid_pair_both_legs_100"].sum()
        ),
        "liquid_otm_option_count_100": int(
            frame["liquid_otm_option_100"].sum()
        ),
        "futures_close_matched_pair_count": int(
            frame["futures_close_available"].sum()
        ),
        "futures_close_match_fraction": float(
            frame["futures_close_available"].mean()
        ),
        "option_forward_close_median": _median(close_forward),
        "option_forward_close_iqr": _iqr(close_forward),
        "option_forward_close_mad": _mad(close_forward),
        "option_forward_settlement_median": _median(settlement_forward),
        "option_forward_settlement_iqr": _iqr(settlement_forward),
        "option_forward_settlement_mad": _mad(settlement_forward),
        "pair_liquidity_score_median": _median(
            _finite_values(frame["pair_liquidity_score"])
        ),
    }
    for prefix, column in (
        ("close_forward_vs_rate", "close_forward_residual_vs_rate"),
        (
            "settlement_forward_vs_rate",
            "settlement_forward_residual_vs_rate",
        ),
        (
            "futures_close_vs_rate",
            "futures_close_residual_vs_rate",
        ),
        (
            "futures_settlement_vs_rate",
            "futures_settlement_residual_vs_rate",
        ),
        (
            "close_forward_vs_futures_close",
            "close_forward_residual_vs_futures_close",
        ),
        (
            "close_forward_vs_futures_settlement",
            "close_forward_residual_vs_futures_settlement",
        ),
        (
            "settlement_forward_vs_futures_close",
            "settlement_forward_residual_vs_futures_close",
        ),
        (
            "settlement_forward_vs_futures_settlement",
            "settlement_forward_residual_vs_futures_settlement",
        ),
        ("close_parity_inr", "close_parity_residual_inr"),
        ("close_parity_ticks", "close_parity_residual_ticks"),
        (
            "close_parity_spot_fraction",
            "close_parity_residual_spot_fraction",
        ),
        ("settlement_parity_inr", "settlement_parity_residual_inr"),
        ("settlement_parity_ticks", "settlement_parity_residual_ticks"),
        (
            "settlement_parity_spot_fraction",
            "settlement_parity_residual_spot_fraction",
        ),
    ):
        values = _finite_values(frame[column])
        metrics[f"{prefix}_mean"] = _mean(values)
        metrics[f"{prefix}_median"] = _median(values)
        metrics[f"{prefix}_mae"] = _mae(values)
        metrics[f"{prefix}_rmse"] = _rmse(values)
    return metrics


def _group_summary(
    pairs: pd.DataFrame,
    group_columns: Sequence[str],
) -> pd.DataFrame:
    """Apply the standard summary to deterministic groups."""

    records: list[dict[str, Any]] = []
    grouper: str | list[str] = (
        group_columns[0] if len(group_columns) == 1 else list(group_columns)
    )
    for key, group in pairs.groupby(
        grouper,
        sort=True,
        observed=True,
        dropna=False,
    ):
        key_values = key if isinstance(key, tuple) else (key,)
        record = dict(zip(group_columns, key_values, strict=True))
        record.update(summarise_pair_frame(group))
        records.append(record)
    return pd.DataFrame.from_records(records)


def build_date_expiry_summary(pairs: pd.DataFrame) -> pd.DataFrame:
    """Return one summary row per exact option/futures maturity."""

    summary = _group_summary(pairs, ("trade_date", "expiry_date"))
    return summary.sort_values(
        ["trade_date", "expiry_date"],
        kind="stable",
    ).reset_index(drop=True)


def build_date_summary(pairs: pd.DataFrame) -> pd.DataFrame:
    """Return one market-coherence summary row per test date."""

    summary = _group_summary(pairs, ("trade_date",))
    return summary.sort_values("trade_date", kind="stable").reset_index(
        drop=True
    )


def build_segment_summary(pairs: pd.DataFrame) -> pd.DataFrame:
    """Summarise overall, liquidity, moneyness, and liquid-threshold samples."""

    records: list[dict[str, Any]] = [
        {
            "segment_dimension": "overall",
            "segment_value": "all_pairs",
            **summarise_pair_frame(pairs),
        }
    ]
    for dimension in ("liquidity_group", "moneyness_group"):
        for value, group in pairs.groupby(
            dimension,
            sort=True,
            observed=True,
            dropna=False,
        ):
            records.append(
                {
                    "segment_dimension": dimension,
                    "segment_value": str(value),
                    **summarise_pair_frame(group),
                }
            )
    for liquid_value, group in pairs.groupby(
        "liquid_pair_both_legs_100",
        sort=True,
    ):
        records.append(
            {
                "segment_dimension": "liquid_pair_both_legs_100",
                "segment_value": str(bool(liquid_value)),
                **summarise_pair_frame(group),
            }
        )
    return pd.DataFrame.from_records(records)


def evaluate_candidate_specifications(
    pairs: pd.DataFrame,
) -> dict[str, Any]:
    """Calculate retention and forward-alignment diagnostics for each candidate filter."""

    overall = summarise_pair_frame(pairs)
    liquid_pairs = pairs.loc[pairs["liquid_pair_both_legs_100"]]
    liquid = summarise_pair_frame(liquid_pairs)
    date_summary = build_date_summary(pairs)
    parity_filter_counts = {
        str(ticks): {
            "pairs": int(
                pairs["close_parity_residual_ticks"].abs().le(ticks).sum()
            ),
            "fraction": float(
                pairs["close_parity_residual_ticks"].abs().le(ticks).mean()
            ),
        }
        for ticks in (1, 2, 4, 10, 20, 40)
    }
    return {
        "futures_implied_forward_liquid_otm": {
            "matched_pair_count": int(len(pairs)),
            "exact_futures_coverage_fraction": overall[
                "futures_close_match_fraction"
            ],
            "liquid_otm_option_count_100": int(
                pairs["liquid_otm_option_100"].sum()
            ),
            "liquid_otm_option_fraction_100": float(
                pairs["liquid_otm_option_100"].mean()
            ),
            "liquid_pair_close_forward_vs_futures_close_mae": liquid[
                "close_forward_vs_futures_close_mae"
            ],
        },
        "fbil_rate_forward_market_parity_filter": {
            "parity_filter_retention_by_absolute_ticks": parity_filter_counts,
            "all_pair_close_parity_mae_inr": overall[
                "close_parity_inr_mae"
            ],
            "liquid_pair_close_parity_mae_inr": liquid[
                "close_parity_inr_mae"
            ],
        },
        "settlement_price_robustness": {
            "valid_settlement_pair_count": int(
                np.isfinite(
                    pairs["option_implied_forward_settlement"].to_numpy(
                        dtype=float
                    )
                ).sum()
            ),
            "settlement_forward_vs_futures_settlement_mae": overall[
                "settlement_forward_vs_futures_settlement_mae"
            ],
            "close_forward_vs_futures_close_mae": overall[
                "close_forward_vs_futures_close_mae"
            ],
            "dates_settlement_alignment_better_than_close": int(
                (
                    date_summary[
                        "settlement_forward_vs_futures_settlement_mae"
                    ]
                    < date_summary["close_forward_vs_futures_close_mae"]
                ).sum()
            ),
            "date_count": int(len(date_summary)),
        },
        "explanatory_diagnostics": {
            "dates_option_close_closer_to_futures_than_rate_forward": int(
                (
                    date_summary["close_forward_vs_futures_close_mae"]
                    < date_summary["close_forward_vs_rate_mae"]
                ).sum()
            ),
            "date_count": int(len(date_summary)),
            "overall_close_forward_vs_rate_mae": overall[
                "close_forward_vs_rate_mae"
            ],
            "overall_close_forward_vs_futures_close_mae": overall[
                "close_forward_vs_futures_close_mae"
            ],
            "liquid_close_forward_vs_futures_close_mae": liquid[
                "close_forward_vs_futures_close_mae"
            ],
            "all_pair_date_expiry_median_iqr": float(
                build_date_expiry_summary(pairs)[
                    "option_forward_close_iqr"
                ].median()
            ),
            "liquid_pair_date_expiry_median_iqr": float(
                build_date_expiry_summary(liquid_pairs)[
                    "option_forward_close_iqr"
                ].median()
            ),
        },
    }
