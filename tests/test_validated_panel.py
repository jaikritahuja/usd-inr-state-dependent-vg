"""Tests for the point-in-time version-2 data construction."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd
import pytest
import requests
from pandas.testing import assert_frame_equal

import options_study.data.validated_panel as validated_panel
from options_study.data.validated_panel import (
    ECONOMIC_OPTION_KEY,
    FbilCapError,
    OPTION_TICK_INR,
    RBI_TENOR_DAYS,
    US_TENOR_YEAR_FRACTION,
    ValidatedDataError,
    aggregate_daily_option_state,
    align_india_rates_point_in_time,
    align_us_rates_point_in_time,
    annual_percent_yield_to_continuous,
    assert_hash_snapshot_unchanged,
    assert_output_paths_are_versioned,
    atomic_write_csv,
    attach_pricing_inputs_and_filters,
    build_daily_market_state,
    construct_spot_state,
    deduplicate_option_contracts,
    download_fbil_history,
    filter_diagnostics,
    inclusive_date_chunks,
    load_us_rate_events,
    prepare_rbi_rate_events,
    resolve_fbil_duplicates,
    snapshot_hashes,
    spot_gap_diagnostics,
    validate_canonical_outputs,
    validate_fbil_chunk,
)


def _fbil_payload(
    requested_start: date,
    requested_end: date,
    observations: list[tuple[date, str, float]],
) -> bytes:
    return json.dumps(
        {
            "data": [
                {
                    "TRADE_DATE": observation_date.strftime("%d-%b-%Y"),
                    "CDR_TIMESTAMP": timestamp,
                    "USDINR": spot,
                }
                for observation_date, timestamp, spot in observations
            ],
            "meta": {
                "fromDate": requested_start.strftime("%d-%m-%Y"),
                "toDate": requested_end.strftime("%d-%m-%Y"),
            },
        },
        separators=(",", ":"),
    ).encode("utf-8")


@dataclass
class _FakeResponse:
    status_code: int
    content: bytes
    url: str


class _CompleteFakeFbilSession:
    """Return one deterministic observation for every requested calendar date."""

    def __init__(self) -> None:
        self.intervals: list[tuple[date, date]] = []

    def get(
        self,
        url: str,
        *,
        params: Mapping[str, str] | None = None,
        headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> _FakeResponse:
        del headers, timeout
        assert params is not None
        requested_start = datetime.strptime(params["from"], "%d-%m-%Y").date()
        requested_end = datetime.strptime(params["to"], "%d-%m-%Y").date()
        self.intervals.append((requested_start, requested_end))
        observations = []
        current = requested_start
        while current <= requested_end:
            observations.append(
                (
                    current,
                    f"{current.isoformat()}T08:00:00Z",
                    80.0 + (current - date(2024, 1, 1)).days / 100.0,
                )
            )
            current += timedelta(days=1)
        content = _fbil_payload(
            requested_start, requested_end, observations
        )
        return _FakeResponse(
            status_code=200,
            content=content,
            url=f"{url}?from={params['from']}&to={params['to']}",
        )


class _NoCallSession:
    """Raise if a cache-only test makes a network request."""

    def get(
        self,
        url: str,
        *,
        params: Mapping[str, str] | None = None,
        headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> _FakeResponse:
        del url, params, headers, timeout
        raise AssertionError("network must not be called")


class _NetworkFailureSession:
    def __init__(self) -> None:
        self.calls = 0

    def get(
        self,
        url: str,
        *,
        params: Mapping[str, str] | None = None,
        headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> _FakeResponse:
        del url, params, headers, timeout
        self.calls += 1
        raise requests.ConnectionError("synthetic endpoint outage")


def _resolved_spot(
    dates: pd.DatetimeIndex,
    spots: np.ndarray | list[float] | None = None,
) -> pd.DataFrame:
    if spots is None:
        returns = np.array(
            [0.0002 + 0.00003 * ((index % 9) - 4) for index in range(1, len(dates))]
        )
        spots_array = np.r_[82.0, 82.0 * np.exp(np.cumsum(returns))]
    else:
        spots_array = np.asarray(spots, dtype=float)
    assert len(spots_array) == len(dates)
    timestamps = pd.DatetimeIndex(dates).tz_localize("UTC") + pd.Timedelta(
        hours=8
    )
    return pd.DataFrame(
        {
            "trade_date": dates,
            "source_timestamp_utc": timestamps,
            "spot_usdinr": spots_array,
            "source_spot_file": [
                f"data/raw/validated_v2/chunk_{index // 20}.json"
                for index in range(len(dates))
            ],
            "source_response_sha256": [f"{index:064x}" for index in range(len(dates))],
            "source_request_id": [
                f"request_{index // 20}" for index in range(len(dates))
            ],
        }
    )


def _raw_fbil_rows(rows: list[tuple[str, str, float, str]]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "trade_date": trade_date,
                "source_timestamp_utc": timestamp,
                "spot_usdinr": spot,
                "source_spot_file": source_file,
                "source_response_sha256": f"{index + 1:064x}",
                "source_request_id": f"request_{index + 1}",
            }
            for index, (trade_date, timestamp, spot, source_file) in enumerate(rows)
        ]
    )


def _rbi_vintages() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "india_rate_observation_date": pd.to_datetime(
                ["2024-05-31", "2024-06-07"]
            ),
            "india_rate_release_date": pd.to_datetime(
                ["2024-06-05", "2024-06-12"]
            ),
            "india_rate_raw_percent": [6.50, 6.60],
            "india_rate_source_report_id": ["RBI_WSS_1", "RBI_WSS_2"],
            "source_india_rate_file": ["rbi_1.html", "rbi_2.html"],
        }
    )


def _option_rows() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "trade_date": pd.to_datetime(
                ["2024-01-10", "2024-01-10", "2024-01-11"]
            ),
            "expiry_date": pd.to_datetime(
                ["2024-02-09", "2024-02-09", "2024-02-10"]
            ),
            "option_type": ["CE", "PE", "CE"],
            "strike": [100.0, 100.0, 100.0],
            "open_price": [1.0, 1.1, 1.2],
            "high_price": [1.2, 1.3, 1.4],
            "low_price": [0.8, 0.9, 1.0],
            "close_price": [1.1, 1.2, 1.3],
            "settlement_price": [1.15, 1.25, 1.35],
            "volume": [10.0, 20.0, 30.0],
            "open_interest": [100.0, 200.0, 300.0],
            "change_in_open_interest": [1.0, 2.0, 3.0],
            "source_contract_id": ["a", "b", "c"],
            "source_option_file": ["one.csv", "one.csv", "two.csv"],
            "source_option_format": ["NSE", "NSE", "NSE"],
            "days_to_expiry": pd.array([30, 30, 30], dtype="Int64"),
            "years_to_expiry": [30 / 365, 30 / 365, 30 / 365],
        }
    )


def _daily_pricing_state(
    trade_dates: list[str],
    *,
    spot: float = 100.0,
    india_rate: float = 0.0,
    us_rate: float = 0.0,
) -> pd.DataFrame:
    dates = pd.to_datetime(trade_dates)
    return pd.DataFrame(
        {
            "trade_date": dates,
            "spot_usdinr": spot,
            "india_rate_continuous": india_rate,
            "us_rate_continuous": us_rate,
            "india_rate_is_point_in_time": True,
            "india_rate_is_fresh": True,
            "us_rate_is_point_in_time": True,
            "us_rate_is_fresh": True,
            "india_rate_availability_date": dates - pd.Timedelta(days=1),
            "us_rate_assumed_availability_date": dates - pd.Timedelta(days=1),
            "spot_return_is_continuous": True,
            "spot_log_return": 0.001,
            "state_marker": np.arange(len(dates), dtype=float) + 10.0,
        }
    )


def test_fbil_response_at_apparent_cap_is_rejected() -> None:
    start = date(2024, 1, 1)
    end = date(2024, 3, 31)
    observations = [
        (
            observation_date := start + timedelta(days=index),
            f"{observation_date.isoformat()}T08:00:00Z",
            82.0 + index / 100.0,
        )
        for index in range(70)
    ]

    with pytest.raises(FbilCapError, match="suspicious cap of 70"):
        validate_fbil_chunk(_fbil_payload(start, end, observations), start, end)


def test_safe_chunks_cover_interval_once_and_downloader_records_completeness(
    tmp_path: Path,
) -> None:
    start = date(2024, 1, 1)
    end = date(2024, 2, 29)
    chunks = list(inclusive_date_chunks(start, end, chunk_days=28))
    flattened = [
        chunk_start + timedelta(days=offset)
        for chunk_start, chunk_end in chunks
        for offset in range((chunk_end - chunk_start).days + 1)
    ]
    assert flattened == [
        start + timedelta(days=offset)
        for offset in range((end - start).days + 1)
    ]
    assert max((chunk_end - chunk_start).days + 1 for chunk_start, chunk_end in chunks) == 28

    session = _CompleteFakeFbilSession()
    raw, manifest = download_fbil_history(
        session,
        start,
        end,
        raw_directory=tmp_path / "raw",
        request_manifest_path=tmp_path / "request_manifest.csv",
        project_root=tmp_path,
        chunk_days=28,
        minimum_request_interval_seconds=0.0,
    )

    assert session.intervals == chunks
    assert len(raw) == len(flattened)
    assert raw["trade_date"].is_unique
    assert manifest["record_count"].sum() == len(flattened)
    assert manifest["cap_encountered"].eq(False).all()
    assert manifest["response_sha256"].str.fullmatch(r"[0-9a-f]{64}").all()
    assert manifest["retrieval_timestamp_utc"].str.len().gt(0).all()
    assert manifest["http_status"].eq(200).all()
    assert (tmp_path / "request_manifest.csv").is_file()


def test_fbil_timestamp_rule_and_csv_round_trip(tmp_path: Path) -> None:
    start = end = date(2024, 1, 5)
    accepted, _ = validate_fbil_chunk(
        _fbil_payload(
            start,
            end,
            [(start, "2024-01-05T11:30:00Z", 83.10)],
        ),
        start,
        end,
    )
    assert str(accepted["source_timestamp_utc"].dtype) == "datetime64[us, UTC]"

    output = tmp_path / "timestamp.csv"
    atomic_write_csv(accepted, output)
    reloaded = pd.read_csv(output, dtype=str)
    assert reloaded.loc[0, "trade_date"] == "2024-01-05"
    assert pd.to_datetime(
        reloaded.loc[0, "source_timestamp_utc"], utc=True
    ) == pd.Timestamp("2024-01-05T11:30:00Z")

    with pytest.raises(ValidatedDataError, match="after the documented"):
        validate_fbil_chunk(
            _fbil_payload(
                start,
                end,
                [(start, "2024-01-05T11:30:01Z", 83.10)],
            ),
            start,
            end,
        )
    with pytest.raises(ValidatedDataError, match="does not map"):
        validate_fbil_chunk(
            _fbil_payload(
                start,
                end,
                [(start, "2024-01-05T18:30:00Z", 83.10)],
            ),
            start,
            end,
        )


def test_fbil_network_failure_records_exact_unretrieved_ranges(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(validated_panel.time, "sleep", lambda _: None)
    session = _NetworkFailureSession()
    request_manifest = tmp_path / "request_manifest.csv"

    with pytest.raises(
        ValidatedDataError,
        match=r"2024-01-01\.\.2024-01-28.*2024-01-29\.\.2024-02-01",
    ):
        download_fbil_history(
            session,
            date(2024, 1, 1),
            date(2024, 2, 1),
            raw_directory=tmp_path / "raw",
            request_manifest_path=request_manifest,
            project_root=tmp_path,
            chunk_days=28,
            minimum_request_interval_seconds=0.0,
        )

    assert session.calls == 4
    manifest = pd.read_csv(request_manifest, keep_default_na=False)
    assert len(manifest) == 1
    assert manifest.loc[0, "status"] == "network_failed"
    assert manifest.loc[0, "record_count"] == 0
    assert "ConnectionError" in manifest.loc[0, "error_message"]
    assert not list((tmp_path / "raw").glob("fbil_usdinr_*.json"))


def test_fbil_success_cache_is_write_once_and_hash_verified(
    tmp_path: Path,
) -> None:
    start = date(2024, 1, 1)
    end = date(2024, 1, 3)
    raw_directory = tmp_path / "raw"
    request_manifest = tmp_path / "request_manifest.csv"
    _, downloaded = download_fbil_history(
        _CompleteFakeFbilSession(),
        start,
        end,
        raw_directory=raw_directory,
        request_manifest_path=request_manifest,
        project_root=tmp_path,
        minimum_request_interval_seconds=0.0,
    )
    raw_path = next(raw_directory.glob("fbil_usdinr_*.json"))
    original_bytes = raw_path.read_bytes()
    original_mtime = raw_path.stat().st_mtime_ns
    original_retrieval = downloaded.loc[0, "retrieval_timestamp_utc"]

    _, cached = download_fbil_history(
        _NoCallSession(),
        start,
        end,
        raw_directory=raw_directory,
        request_manifest_path=request_manifest,
        project_root=tmp_path,
        minimum_request_interval_seconds=0.0,
    )
    assert cached.loc[0, "status"] == "cached"
    assert cached.loc[0, "retrieval_timestamp_utc"] == original_retrieval
    assert cached.loc[0, "cache_used_timestamp_utc"]
    assert raw_path.read_bytes() == original_bytes
    assert raw_path.stat().st_mtime_ns == original_mtime

    raw_path.write_bytes(original_bytes + b" ")
    with pytest.raises(ValidatedDataError, match="hash changed"):
        download_fbil_history(
            _NoCallSession(),
            start,
            end,
            raw_directory=raw_directory,
            request_manifest_path=request_manifest,
            project_root=tmp_path,
            minimum_request_interval_seconds=0.0,
        )


def test_fbil_duplicate_resolution_is_timestamp_based_and_order_independent() -> None:
    raw = _raw_fbil_rows(
        [
            ("2022-01-05", "2022-01-04T18:30:00Z", 82.825, "old.json"),
            ("2022-01-05", "2022-01-05T08:00:00Z", 74.484, "final.json"),
            ("2022-01-06", "2022-01-06T08:00:00Z", 74.500, "next.json"),
        ]
    )

    forward, diagnostics = resolve_fbil_duplicates(raw)
    reversed_result, _ = resolve_fbil_duplicates(
        raw.iloc[::-1].reset_index(drop=True)
    )

    assert_frame_equal(
        forward[["trade_date", "source_timestamp_utc", "spot_usdinr"]],
        reversed_result[["trade_date", "source_timestamp_utc", "spot_usdinr"]],
    )
    selected = forward.loc[
        forward["trade_date"].eq(pd.Timestamp("2022-01-05"))
    ].iloc[0]
    assert selected["spot_usdinr"] == pytest.approx(74.484)
    assert selected["source_timestamp_utc"] == pd.Timestamp(
        "2022-01-05T08:00:00Z"
    )
    duplicate_diagnostics = diagnostics.loc[
        diagnostics["trade_date"].eq(pd.Timestamp("2022-01-05"))
    ]
    assert len(duplicate_diagnostics) == 2
    assert duplicate_diagnostics["selected"].sum() == 1
    assert duplicate_diagnostics["material_conflict"].all()


def test_tied_latest_conflict_is_diagnosed_then_rejected(tmp_path: Path) -> None:
    raw = _raw_fbil_rows(
        [
            ("2024-01-05", "2024-01-05T08:00:00Z", 82.10, "one.json"),
            ("2024-01-05", "2024-01-05T08:00:00Z", 82.20, "two.json"),
        ]
    )
    diagnostic_path = tmp_path / "fbil_conflicts.csv"

    with pytest.raises(
        ValidatedDataError, match="tied latest timestamps"
    ):
        resolve_fbil_duplicates(raw, diagnostic_path=diagnostic_path)

    diagnostics = pd.read_csv(diagnostic_path)
    assert len(diagnostics) == 2
    assert diagnostics["selected"].eq(False).all()
    assert diagnostics["material_conflict"].eq(True).all()
    assert diagnostics["resolution"].eq(
        "unresolved_tied_latest_timestamp"
    ).all()


def test_gap_is_diagnosed_and_no_return_crosses_it() -> None:
    sessions = pd.bdate_range("2024-01-02", periods=14, name="trade_date")
    missing_date = sessions[5]
    observed_dates = sessions.delete(5)
    resolved = _resolved_spot(observed_dates)

    diagnostics = spot_gap_diagnostics(resolved, sessions)
    state = construct_spot_state(resolved, sessions).set_index("trade_date")

    assert diagnostics["missing_expected_date"].tolist() == [missing_date]
    assert pd.isna(state.loc[missing_date, "spot_log_return"])
    assert not bool(state.loc[missing_date, "spot_return_is_continuous"])
    first_after_gap = sessions[6]
    assert pd.isna(state.loc[first_after_gap, "spot_log_return"])
    assert not bool(state.loc[first_after_gap, "spot_return_is_continuous"])
    assert state.loc[sessions[7], "spot_return_is_continuous"]
    assert pd.isna(state.loc[sessions[10], "realised_volatility_5d"])
    assert np.isfinite(state.loc[sessions[11], "realised_volatility_5d"])


def test_rv_first_valid_boundaries_require_exact_contiguous_returns() -> None:
    sessions = pd.bdate_range("2024-01-02", periods=63, name="trade_date")
    state = construct_spot_state(_resolved_spot(sessions), sessions).set_index(
        "trade_date"
    )

    for window in (5, 20, 60):
        column = f"realised_volatility_{window}d"
        lag_column = f"lag1_{column}"
        assert state[column].first_valid_index() == sessions[window]
        assert state[lag_column].first_valid_index() == sessions[window + 1]
        returns = state["spot_log_return"].iloc[1 : window + 1].to_numpy()
        expected = math.sqrt(252.0) * np.std(returns, ddof=1)
        assert state.iloc[window][column] == pytest.approx(
            expected, rel=1e-13, abs=1e-15
        )


def test_lagged_rv20_excludes_current_spot_observation() -> None:
    sessions = pd.bdate_range("2024-01-02", periods=45, name="trade_date")
    base = _resolved_spot(sessions)
    changed = base.copy()
    target_position = 30
    changed.loc[target_position, "spot_usdinr"] *= 1.10

    base_state = construct_spot_state(base, sessions).set_index("trade_date")
    changed_state = construct_spot_state(changed, sessions).set_index(
        "trade_date"
    )
    target_date = sessions[target_position]

    assert changed_state.loc[
        target_date, "lag1_realised_volatility_20d"
    ] == pytest.approx(
        base_state.loc[target_date, "lag1_realised_volatility_20d"],
        rel=0,
        abs=0,
    )
    assert changed_state.loc[
        target_date, "realised_volatility_20d"
    ] != pytest.approx(
        base_state.loc[target_date, "realised_volatility_20d"]
    )


def test_future_spot_changes_cannot_change_earlier_states() -> None:
    sessions = pd.bdate_range("2024-01-02", periods=70, name="trade_date")
    base = _resolved_spot(sessions)
    changed = base.copy()
    cutoff_position = 49
    changed.loc[cutoff_position + 1 :, "spot_usdinr"] *= np.linspace(
        1.01, 1.20, len(changed) - cutoff_position - 1
    )

    base_state = construct_spot_state(base, sessions)
    changed_state = construct_spot_state(changed, sessions)
    columns = [
        "trade_date",
        "spot_log_return",
        "realised_volatility_5d",
        "realised_volatility_20d",
        "realised_volatility_60d",
        "lag1_spot_log_return",
        "lag1_realised_volatility_20d",
    ]
    assert_frame_equal(
        base_state.loc[:cutoff_position, columns],
        changed_state.loc[:cutoff_position, columns],
    )


def test_rbi_alignment_never_uses_an_unreleased_report() -> None:
    events = prepare_rbi_rate_events(_rbi_vintages())
    trade_dates = pd.to_datetime(
        ["2024-06-04", "2024-06-05", "2024-06-11", "2024-06-12"]
    )
    aligned = align_india_rates_point_in_time(
        trade_dates, events, max_staleness_days=30
    ).set_index("trade_date")

    assert pd.isna(
        aligned.loc[
            pd.Timestamp("2024-06-04"), "india_rate_availability_date"
        ]
    )
    assert aligned.loc[
        pd.Timestamp("2024-06-05"), "india_rate_source_report_id"
    ] == "RBI_WSS_1"
    assert aligned.loc[
        pd.Timestamp("2024-06-11"), "india_rate_source_report_id"
    ] == "RBI_WSS_1"
    assert aligned.loc[
        pd.Timestamp("2024-06-12"), "india_rate_source_report_id"
    ] == "RBI_WSS_2"
    selected = aligned.dropna(subset=["india_rate_availability_date"])
    assert (
        selected["india_rate_availability_date"] <= selected.index
    ).all()


def test_adding_a_future_rbi_report_does_not_change_earlier_rows() -> None:
    original_events = prepare_rbi_rate_events(_rbi_vintages().iloc[[0]])
    future_vintage = pd.DataFrame(
        {
            "india_rate_observation_date": pd.to_datetime(["2024-06-14"]),
            "india_rate_release_date": pd.to_datetime(["2024-06-20"]),
            "india_rate_raw_percent": [9.99],
            "india_rate_source_report_id": ["RBI_WSS_FUTURE"],
            "source_india_rate_file": ["rbi_future.html"],
        }
    )
    extended_events = prepare_rbi_rate_events(
        pd.concat([_rbi_vintages().iloc[[0]], future_vintage], ignore_index=True)
    )
    dates = pd.date_range("2024-06-05", "2024-06-19", freq="D")

    original = align_india_rates_point_in_time(
        dates, original_events, max_staleness_days=60
    )
    extended = align_india_rates_point_in_time(
        dates, extended_events, max_staleness_days=60
    )

    assert_frame_equal(original, extended)


def test_us_rate_uses_previous_observation_under_conservative_availability(
    tmp_path: Path,
) -> None:
    source = tmp_path / "DGS3MO.csv"
    source.write_text(
        "observation_date,DGS3MO\n"
        "2024-01-02,5.00\n"
        "2024-01-03,5.10\n",
        encoding="utf-8",
    )
    events = load_us_rate_events(source, project_root=tmp_path)
    aligned = align_us_rates_point_in_time(
        pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"]),
        events,
    ).set_index("trade_date")

    assert pd.isna(
        aligned.loc[
            pd.Timestamp("2024-01-02"), "us_rate_observation_date"
        ]
    )
    assert aligned.loc[
        pd.Timestamp("2024-01-03"), "us_rate_observation_date"
    ] == pd.Timestamp("2024-01-02")
    assert aligned.loc[
        pd.Timestamp("2024-01-04"), "us_rate_observation_date"
    ] == pd.Timestamp("2024-01-03")
    selected = aligned.dropna(
        subset=["us_rate_assumed_availability_date"]
    )
    assert (
        selected["us_rate_assumed_availability_date"] <= selected.index
    ).all()


@pytest.mark.parametrize(
    ("raw_percent", "tenor"),
    [
        (6.50, RBI_TENOR_DAYS / 365.0),
        (5.25, US_TENOR_YEAR_FRACTION),
        (0.00, 0.25),
    ],
)
def test_rate_conversion_matches_documented_short_tenor_formula(
    raw_percent: float, tenor: float
) -> None:
    expected = math.log(1.0 + (raw_percent / 100.0) * tenor) / tenor
    converted = annual_percent_yield_to_continuous(raw_percent, tenor)

    assert converted == pytest.approx(expected, rel=1e-15, abs=1e-15)
    if raw_percent > 0:
        assert 0 < converted < raw_percent / 100.0


def test_rate_conversion_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="finite and positive"):
        annual_percent_yield_to_continuous(6.5, 0.0)
    with pytest.raises(ValueError, match="nonpositive tenor gross"):
        annual_percent_yield_to_continuous(-500.0, 0.25)


def test_option_deduplication_enforces_unique_economic_keys() -> None:
    base = _option_rows().iloc[[0]].copy()
    duplicate = base.copy()
    duplicate["source_contract_id"] = "duplicate"
    duplicate["source_option_file"] = "later.csv"
    deduplicated = deduplicate_option_contracts(
        pd.concat([duplicate, base], ignore_index=True)
    )

    assert len(deduplicated) == 1
    assert not deduplicated.duplicated(ECONOMIC_OPTION_KEY).any()

    conflict = duplicate.copy()
    conflict["close_price"] = 9.9
    with pytest.raises(
        ValidatedDataError, match="materially conflicting option duplicates"
    ):
        deduplicate_option_contracts(
            pd.concat([base, conflict], ignore_index=True)
        )

    less_complete_conflict = conflict.copy()
    less_complete_conflict["settlement_price"] = np.nan
    with pytest.raises(
        ValidatedDataError, match="materially conflicting option duplicates"
    ):
        deduplicate_option_contracts(
            pd.concat([base, less_complete_conflict], ignore_index=True)
        )


def test_daily_state_is_unique_and_constant_across_same_date_option_rows() -> None:
    dates = ["2024-01-10", "2024-01-11"]
    pricing_state = _daily_pricing_state(dates)
    spot_state = pricing_state[
        ["trade_date", "spot_usdinr", "state_marker"]
    ].copy()
    india = pricing_state[
        [
            "trade_date",
            "india_rate_continuous",
            "india_rate_is_point_in_time",
            "india_rate_is_fresh",
            "india_rate_availability_date",
        ]
    ].copy()
    us = pricing_state[
        [
            "trade_date",
            "us_rate_continuous",
            "us_rate_is_point_in_time",
            "us_rate_is_fresh",
            "us_rate_assumed_availability_date",
        ]
    ].copy()
    activity = aggregate_daily_option_state(_option_rows())
    daily = build_daily_market_state(
        pd.to_datetime(["2024-01-10", "2024-01-10", "2024-01-11"]),
        spot_state,
        india,
        us,
        activity,
    )

    assert len(daily) == 2
    assert daily["trade_date"].is_unique
    attached = attach_pricing_inputs_and_filters(
        _option_rows(),
        daily,
        start=date(2024, 1, 10),
        end=date(2024, 1, 11),
    )
    for column in daily.columns:
        if column != "trade_date":
            assert (
                attached.groupby("trade_date")[column]
                .nunique(dropna=False)
                .le(1)
                .all()
            )

    duplicated_spot = pd.concat(
        [spot_state, spot_state.iloc[[0]]], ignore_index=True
    )
    with pytest.raises(ValidatedDataError, match="not unique by date"):
        build_daily_market_state(
            pd.to_datetime(dates),
            duplicated_spot,
            india,
            us,
            activity,
        )


def test_close_is_primary_target_and_tick_tolerance_controls_bounds() -> None:
    trade_date = pd.Timestamp("2024-01-10")
    options = pd.DataFrame(
        {
            "trade_date": [trade_date] * 3,
            "expiry_date": pd.to_datetime(
                ["2024-02-09", "2024-02-10", "2024-02-11"]
            ),
            "option_type": ["CE", "CE", "CE"],
            "strike": [100.0, 80.0, 80.0],
            "close_price": [0.0, 20.0 - 0.8 * OPTION_TICK_INR, 19.99],
            "settlement_price": [1.0, 0.0, 25.0],
            "volume": [10.0, 10.0, 10.0],
            "open_interest": [100.0, 100.0, 100.0],
            "days_to_expiry": pd.array([30, 31, 32], dtype="Int64"),
            "years_to_expiry": [30 / 365, 31 / 365, 32 / 365],
        }
    )
    state = _daily_pricing_state(["2024-01-10"])
    attached = attach_pricing_inputs_and_filters(
        options,
        state,
        start=date(2024, 1, 10),
        end=date(2024, 1, 10),
    )

    assert attached["market_price"].equals(attached["close_price"])
    invalid_close = attached.loc[attached["strike"].eq(100.0)].iloc[0]
    assert invalid_close["settlement_price"] > 0
    assert not bool(invalid_close["filter_finite_positive_close"])
    assert not bool(invalid_close["is_primary_eligible"])

    near_bound = attached.loc[
        attached["expiry_date"].eq(pd.Timestamp("2024-02-10"))
    ].iloc[0]
    assert bool(near_bound["close_price_within_bounds"])
    assert not bool(near_bound["settlement_price_within_bounds"])
    assert bool(near_bound["is_primary_eligible"])

    below_tolerance = attached.loc[
        attached["expiry_date"].eq(pd.Timestamp("2024-02-11"))
    ].iloc[0]
    assert not bool(below_tolerance["close_price_within_bounds"])
    assert not bool(below_tolerance["is_primary_eligible"])

    counts, intersections, pairs = filter_diagnostics(attached)
    close_filter = counts.set_index("filter").loc[
        "filter_finite_positive_close"
    ]
    assert close_filter["independent_failure_rows"] == 1
    assert counts["sequential_removed_rows"].sum() + counts.iloc[-1][
        "remaining_rows"
    ] == len(attached)
    assert intersections["rows"].sum() == len(attached)
    assert not pairs.empty


def test_option_activity_is_aggregated_before_primary_price_filter() -> None:
    options = pd.DataFrame(
        {
            "trade_date": pd.to_datetime(
                ["2024-01-10", "2024-01-10", "2024-01-11"]
            ),
            "expiry_date": pd.to_datetime(
                ["2024-02-09", "2024-02-09", "2024-02-10"]
            ),
            "option_type": ["CE", "PE", "CE"],
            "strike": [100.0, 100.0, 100.0],
            "close_price": [1.0, 0.0, 1.0],
            "settlement_price": [1.0, 1.0, 1.0],
            "volume": [10.0, 90.0, 20.0],
            "open_interest": [100.0, 900.0, 200.0],
            "days_to_expiry": pd.array([30, 30, 30], dtype="Int64"),
            "years_to_expiry": [30 / 365] * 3,
        }
    )
    activity = aggregate_daily_option_state(options)
    attached = attach_pricing_inputs_and_filters(
        options,
        _daily_pricing_state(["2024-01-10", "2024-01-11"]),
        start=date(2024, 1, 10),
        end=date(2024, 1, 11),
    )

    first_day = activity.set_index("trade_date").loc[
        pd.Timestamp("2024-01-10")
    ]
    assert first_day["daily_total_option_volume"] == 100.0
    assert first_day["daily_total_open_interest"] == 1000.0
    eligible_first_day_volume = attached.loc[
        attached["trade_date"].eq(pd.Timestamp("2024-01-10"))
        & attached["is_primary_eligible"],
        "volume",
    ].sum()
    assert eligible_first_day_volume == 10.0
    second_day = activity.set_index("trade_date").loc[
        pd.Timestamp("2024-01-11")
    ]
    assert second_day["lag1_log_total_option_volume"] == pytest.approx(
        np.log1p(100.0)
    )
    assert second_day["lag1_log_total_open_interest"] == pytest.approx(
        np.log1p(1000.0)
    )


def test_canonical_validation_rejects_duplicate_keys_and_non_close_target() -> None:
    state = _daily_pricing_state(["2024-01-10"])
    options = pd.DataFrame(
        {
            "trade_date": pd.to_datetime(["2024-01-10"]),
            "expiry_date": pd.to_datetime(["2024-02-09"]),
            "option_type": ["CE"],
            "strike": [100.0],
            "close_price": [1.0],
            "settlement_price": [1.1],
            "volume": [10.0],
            "open_interest": [100.0],
            "days_to_expiry": pd.array([30], dtype="Int64"),
            "years_to_expiry": [30 / 365],
        }
    )
    eligible = attach_pricing_inputs_and_filters(
        options,
        state,
        start=date(2024, 1, 10),
        end=date(2024, 1, 10),
    )
    validate_canonical_outputs(eligible, state)

    duplicate = pd.concat([eligible, eligible], ignore_index=True)
    with pytest.raises(ValidatedDataError, match="duplicate economic keys"):
        validate_canonical_outputs(duplicate, state)

    wrong_target = eligible.copy()
    wrong_target["market_price"] = wrong_target["settlement_price"]
    with pytest.raises(ValidatedDataError, match="not exactly close_price"):
        validate_canonical_outputs(wrong_target, state)


def test_legacy_hash_guards_and_versioned_output_paths(tmp_path: Path) -> None:
    project_root = tmp_path / "project"
    legacy_panel = project_root / "data/processed/main data final.csv"
    legacy_results = project_root / "results/standard_vg_final"
    legacy_panel.parent.mkdir(parents=True)
    legacy_results.mkdir(parents=True)
    legacy_panel.write_bytes(b"legacy-panel\n")
    legacy_result = legacy_results / "pricing.csv"
    legacy_result.write_bytes(b"legacy-result\n")
    protected = [legacy_panel, legacy_results]
    before = snapshot_hashes(protected, project_root)

    v2_output = (
        project_root
        / "data/processed/validated_v2/usdinr_option_panel_v2.csv"
    )
    assert_output_paths_are_versioned([v2_output], protected)
    v2_output.parent.mkdir(parents=True)
    v2_output.write_bytes(b"v2-only\n")
    after = assert_hash_snapshot_unchanged(
        before, protected, project_root
    )
    assert after == before

    with pytest.raises(ValidatedDataError, match="overlaps protected"):
        assert_output_paths_are_versioned([legacy_panel], protected)
    with pytest.raises(ValidatedDataError, match="inside protected legacy tree"):
        assert_output_paths_are_versioned(
            [legacy_results / "new.csv"], protected
        )

    legacy_result.write_bytes(b"changed\n")
    with pytest.raises(ValidatedDataError, match="protected legacy artifacts changed"):
        assert_hash_snapshot_unchanged(before, protected, project_root)
