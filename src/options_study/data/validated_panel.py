"""Point-in-time construction of the version-2 USD/INR panel.

Downloading, parsing, point-in-time alignment, state construction and
option filtering are separate steps. Version-1 files are read only; all
outputs go to version-2 paths. No option-pricing model is implemented here.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import time
from collections.abc import Iterable, Iterator, Mapping, Sequence
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup


FBIL_URL = "https://www.nseindia.com/api/historicalOR/rbi-reference-rate-stats"
FBIL_REFERER = "https://www.nseindia.com/report-detail/rbi-reference-rate-statistics"
FRED_DGS3MO_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"
RBI_RATE_SERIES = "91-Day Treasury Bill (Primary) Yield"

FBIL_APPARENT_CAP = 70
FBIL_SAFE_CHUNK_DAYS = 28
FBIL_REQUEST_TIMEOUT_SECONDS = 45.0
FBIL_REQUEST_ATTEMPTS = 4
FBIL_MIN_REQUEST_INTERVAL_SECONDS = 0.65
FBIL_TIMESTAMP_CUTOFF_IST = "17:00"
OPTION_TICK_INR = 0.0025
INDIA_RATE_MAX_STALENESS_DAYS = 14
US_RATE_MAX_STALENESS_DAYS = 7
RBI_TENOR_DAYS = 91
US_TENOR_YEAR_FRACTION = 0.25
ANNUALISATION_FACTOR = 252.0
MATURITY_MIN_DAYS = 7
MATURITY_MAX_DAYS = 90

ECONOMIC_OPTION_KEY = ["trade_date", "expiry_date", "option_type", "strike"]
FILTER_ORDER = [
    "filter_valid_option_type",
    "filter_finite_positive_close",
    "filter_finite_positive_spot",
    "filter_finite_positive_strike",
    "filter_positive_ttm",
    "filter_maturity_7_90d",
    "filter_valid_india_rate",
    "filter_valid_us_rate",
    "filter_valid_volume",
    "filter_valid_open_interest",
    "filter_close_within_bounds",
]

FBIL_REQUEST_MANIFEST_COLUMNS = [
    "request_id",
    "requested_start",
    "requested_end",
    "returned_min_date",
    "returned_max_date",
    "record_count",
    "unique_date_count",
    "duplicate_count",
    "byte_count",
    "response_sha256",
    "cap_encountered",
    "http_status",
    "retrieval_timestamp_utc",
    "cache_used_timestamp_utc",
    "status",
    "request_url",
    "local_path",
    "error_message",
]


class ValidatedDataError(RuntimeError):
    """Raised when a source or invariant is unsuitable for a validated build."""


class FbilCapError(ValidatedDataError):
    """Raised when an FBIL response reaches the row limit of the endpoint."""


class HttpResponse(Protocol):
    """HTTP response interface used by the downloader."""

    status_code: int
    content: bytes
    url: str


class HttpSession(Protocol):
    """HTTP session interface used by the downloader."""

    def get(
        self,
        url: str,
        *,
        params: Mapping[str, str] | None = None,
        headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> HttpResponse: ...


def _normalise_date_series(values: Any) -> pd.Series:
    """Parse date-like values to midnight with a stable nanosecond dtype."""

    parsed = pd.to_datetime(pd.Series(values), errors="coerce")
    return parsed.astype("datetime64[ns]").dt.normalize()


def utc_timestamp() -> str:
    """Return a seconds-resolution UTC timestamp."""

    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_bytes(content: bytes) -> str:
    """Return the SHA-256 digest of bytes."""

    return hashlib.sha256(content).hexdigest()


def sha256_file(path: Path) -> str:
    """Stream a file and return its SHA-256 digest."""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_write_bytes(path: Path, content: bytes) -> None:
    """Write bytes atomically to a versioned output path."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(content)
    temporary.replace(path)


def atomic_write_csv(frame: pd.DataFrame, path: Path) -> None:
    """Write a stable UTF-8 CSV atomically."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    output = frame.copy()
    date_only_names = {
        "trade_date",
        "expiry_date",
        "missing_expected_date",
        "previous_observed_date",
        "next_observed_date",
    }
    for column in output.columns:
        dtype = output[column].dtype
        if isinstance(dtype, pd.DatetimeTZDtype):
            output[column] = output[column].map(
                lambda value: (
                    pd.Timestamp(value).isoformat()
                    if not pd.isna(value)
                    else ""
                )
            )
        elif pd.api.types.is_datetime64_any_dtype(dtype) and (
            column in date_only_names
            or column.endswith("_date")
        ):
            output[column] = output[column].dt.strftime("%Y-%m-%d")
    output.to_csv(
        temporary,
        index=False,
        float_format="%.12g",
        lineterminator="\n",
    )
    temporary.replace(path)


def atomic_write_json(payload: Mapping[str, Any], path: Path) -> None:
    """Write strict, sorted JSON atomically."""

    content = (
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode("utf-8")
    atomic_write_bytes(path, content)


def project_relative(path: Path, project_root: Path) -> str:
    """Return a portable project-relative path where possible."""

    try:
        return path.resolve().relative_to(project_root.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def inclusive_date_chunks(
    start: date,
    end: date,
    *,
    chunk_days: int = FBIL_SAFE_CHUNK_DAYS,
) -> Iterator[tuple[date, date]]:
    """Yield adjacent, inclusive calendar chunks with no overlap or omission."""

    if chunk_days <= 0:
        raise ValueError("chunk_days must be positive")
    if start > end:
        raise ValueError("start must not be after end")
    chunk_start = start
    while chunk_start <= end:
        chunk_end = min(chunk_start + timedelta(days=chunk_days - 1), end)
        yield chunk_start, chunk_end
        chunk_start = chunk_end + timedelta(days=1)


def _parse_fbil_trade_date(value: Any) -> pd.Timestamp:
    parsed = pd.to_datetime(value, format="%d-%b-%Y", errors="coerce")
    if pd.isna(parsed):
        raise ValidatedDataError(f"invalid FBIL TRADE_DATE: {value!r}")
    return pd.Timestamp(parsed).normalize()


def parse_fbil_payload(
    content: bytes,
    requested_start: date,
    requested_end: date,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Parse and validate one FBIL JSON response without resolving dates."""

    try:
        payload = json.loads(content)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValidatedDataError(f"FBIL response is not valid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValidatedDataError("FBIL response is not a JSON object")
    if set(payload) != {"data", "meta"}:
        raise ValidatedDataError(
            f"FBIL response has unexpected top-level keys: {sorted(payload)}"
        )
    records = payload["data"]
    meta = payload["meta"]
    if not isinstance(records, list) or not records:
        raise ValidatedDataError("FBIL response has no data records")
    if not isinstance(meta, dict):
        raise ValidatedDataError("FBIL response meta is not an object")
    expected_from = requested_start.strftime("%d-%m-%Y")
    expected_to = requested_end.strftime("%d-%m-%Y")
    if meta.get("fromDate") != expected_from or meta.get("toDate") != expected_to:
        raise ValidatedDataError(
            "FBIL response metadata does not match the requested interval"
        )

    rows: list[dict[str, Any]] = []
    required = {"TRADE_DATE", "CDR_TIMESTAMP", "USDINR"}
    for sequence, record in enumerate(records):
        if not isinstance(record, dict) or not required.issubset(record):
            raise ValidatedDataError(
                f"FBIL record {sequence} lacks required fields {sorted(required)}"
            )
        trade_date = _parse_fbil_trade_date(record["TRADE_DATE"])
        source_timestamp = pd.to_datetime(
            record["CDR_TIMESTAMP"], utc=True, errors="coerce"
        )
        spot = pd.to_numeric(record["USDINR"], errors="coerce")
        if pd.isna(source_timestamp):
            raise ValidatedDataError(
                f"FBIL record {sequence} has an invalid CDR_TIMESTAMP"
            )
        source_timestamp_ist = pd.Timestamp(source_timestamp).tz_convert(
            "Asia/Kolkata"
        )
        source_local_date = source_timestamp_ist.tz_localize(None).normalize()
        source_local_time = source_timestamp_ist.timetz().replace(tzinfo=None)
        if source_local_date != trade_date:
            raise ValidatedDataError(
                f"FBIL record {sequence} timestamp does not map to its "
                "Indian trade date"
            )
        if source_local_time > datetime.strptime(
            FBIL_TIMESTAMP_CUTOFF_IST, "%H:%M"
        ).time():
            raise ValidatedDataError(
                f"FBIL record {sequence} timestamp is after the documented "
                "17:00 IST valuation cutoff"
            )
        if not np.isfinite(spot) or float(spot) <= 0:
            raise ValidatedDataError(
                f"FBIL record {sequence} has an invalid USDINR value"
            )
        if not (
            pd.Timestamp(requested_start)
            <= trade_date
            <= pd.Timestamp(requested_end)
        ):
            raise ValidatedDataError(
                f"FBIL record {sequence} lies outside the requested interval"
            )
        rows.append(
            {
                "trade_date": trade_date,
                "source_timestamp_utc": source_timestamp,
                "spot_usdinr": float(spot),
                "gbpinr": pd.to_numeric(record.get("GBPINR"), errors="coerce"),
                "eurinr": pd.to_numeric(record.get("EURINR"), errors="coerce"),
                "jpyinr": pd.to_numeric(record.get("JPYINR"), errors="coerce"),
                "raw_sequence": sequence,
            }
        )
    frame = pd.DataFrame(rows)
    stats = {
        "returned_min_date": frame["trade_date"].min().date().isoformat(),
        "returned_max_date": frame["trade_date"].max().date().isoformat(),
        "record_count": int(len(frame)),
        "unique_date_count": int(frame["trade_date"].nunique()),
        "duplicate_count": int(frame.duplicated("trade_date").sum()),
        "byte_count": int(len(content)),
        "response_sha256": sha256_bytes(content),
        "cap_encountered": bool(len(frame) >= FBIL_APPARENT_CAP),
    }
    return frame, stats


def validate_fbil_chunk(
    content: bytes,
    requested_start: date,
    requested_end: date,
    *,
    apparent_cap: int = FBIL_APPARENT_CAP,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate one FBIL response and reject responses truncated at the row limit."""

    frame, stats = parse_fbil_payload(content, requested_start, requested_end)
    if stats["record_count"] >= apparent_cap:
        raise FbilCapError(
            f"FBIL response returned {stats['record_count']} records, "
            f"reaching the suspicious cap of {apparent_cap}"
        )
    return frame, stats


def _load_request_manifest(path: Path) -> dict[str, dict[str, str]]:
    if not path.exists():
        return {}
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return {row["request_id"]: row for row in rows}


def _write_request_manifest(
    records: Sequence[Mapping[str, Any]],
    path: Path,
) -> None:
    frame = pd.DataFrame(records, columns=FBIL_REQUEST_MANIFEST_COLUMNS)
    if not frame.empty:
        frame = frame.sort_values(
            ["requested_start", "requested_end"], kind="stable"
        ).reset_index(drop=True)
    atomic_write_csv(frame, path)


def _request_with_retries(
    session: HttpSession,
    params: Mapping[str, str],
    *,
    timeout: float = FBIL_REQUEST_TIMEOUT_SECONDS,
    attempts: int = FBIL_REQUEST_ATTEMPTS,
) -> tuple[HttpResponse | None, str]:
    last_error = "request did not run"
    last_response: HttpResponse | None = None
    for attempt in range(attempts):
        try:
            response = session.get(
                FBIL_URL,
                params=params,
                headers={"Referer": FBIL_REFERER, "Accept": "application/json"},
                timeout=timeout,
            )
            last_response = response
            if response.status_code not in {
                408,
                425,
                429,
                500,
                502,
                503,
                504,
            }:
                return response, ""
            last_error = f"temporary HTTP {response.status_code}"
        except requests.RequestException as exc:
            last_error = f"{type(exc).__name__}: {exc}"
        if attempt + 1 < attempts:
            time.sleep(min(1.5 * (2**attempt), 8.0))
    return last_response, (
        f"FBIL request failed after {attempts} attempts: {last_error}"
    )


def download_fbil_history(
    session: HttpSession,
    start: date,
    end: date,
    *,
    raw_directory: Path,
    request_manifest_path: Path,
    project_root: Path,
    chunk_days: int = FBIL_SAFE_CHUNK_DAYS,
    minimum_request_interval_seconds: float = FBIL_MIN_REQUEST_INTERVAL_SECONDS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Download the full FBIL history in chunks below the row limit, recording each request."""

    raw_directory.mkdir(parents=True, exist_ok=True)
    prior_records = _load_request_manifest(request_manifest_path)
    records_by_id: dict[str, dict[str, Any]] = {
        key: dict(value) for key, value in prior_records.items()
    }
    frames: list[pd.DataFrame] = []
    last_request_time = 0.0
    planned_chunks = list(
        inclusive_date_chunks(start, end, chunk_days=chunk_days)
    )

    for chunk_index, (requested_start, requested_end) in enumerate(
        planned_chunks
    ):
        request_id = f"{requested_start.isoformat()}_{requested_end.isoformat()}"
        path = raw_directory / f"fbil_usdinr_{request_id}.json"
        params = {
            "from": requested_start.strftime("%d-%m-%Y"),
            "to": requested_end.strftime("%d-%m-%Y"),
        }
        prepared = requests.Request("GET", FBIL_URL, params=params).prepare()
        request_url = prepared.url or FBIL_URL
        status = "cached"
        http_status = 200
        retrieval_timestamp = ""
        cache_used_timestamp = utc_timestamp()
        error_message = ""

        if path.exists():
            content = path.read_bytes()
            previous = prior_records.get(request_id, {})
            if not previous:
                raise ValidatedDataError(
                    f"cached FBIL chunk lacks a request-manifest row: {path}"
                )
            retrieval_timestamp = previous.get("retrieval_timestamp_utc", "")
            if not retrieval_timestamp:
                raise ValidatedDataError(
                    f"cached FBIL chunk lacks immutable retrieval metadata: {path}"
                )
            if previous.get("http_status") != "200":
                raise ValidatedDataError(
                    f"cached FBIL chunk was not recorded as HTTP 200: {path}"
                )
            expected_hash = previous.get("response_sha256", "")
            expected_bytes = previous.get("byte_count", "")
            if not re.fullmatch(r"[0-9a-f]{64}", expected_hash):
                raise ValidatedDataError(
                    f"cached FBIL chunk lacks a valid recorded hash: {path}"
                )
            try:
                recorded_byte_count = int(expected_bytes)
            except (TypeError, ValueError) as exc:
                raise ValidatedDataError(
                    f"cached FBIL chunk lacks a valid recorded size: {path}"
                ) from exc
            expected_path = project_relative(path, project_root)
            if previous.get("local_path") != expected_path:
                raise ValidatedDataError(
                    f"cached FBIL chunk path differs from its manifest: {path}"
                )
            if sha256_bytes(content) != expected_hash:
                raise ValidatedDataError(
                    f"cached FBIL chunk hash changed: {path}"
                )
            if len(content) != recorded_byte_count:
                raise ValidatedDataError(
                    f"cached FBIL chunk size changed: {path}"
                )
        else:
            elapsed = time.monotonic() - last_request_time
            if elapsed < minimum_request_interval_seconds:
                time.sleep(minimum_request_interval_seconds - elapsed)
            response, request_error = _request_with_retries(session, params)
            last_request_time = time.monotonic()
            retrieval_timestamp = utc_timestamp()
            cache_used_timestamp = ""
            status = "downloaded"
            if response is None:
                record = {
                    "request_id": request_id,
                    "requested_start": requested_start.isoformat(),
                    "requested_end": requested_end.isoformat(),
                    "returned_min_date": "",
                    "returned_max_date": "",
                    "record_count": 0,
                    "unique_date_count": 0,
                    "duplicate_count": 0,
                    "byte_count": 0,
                    "response_sha256": "",
                    "cap_encountered": False,
                    "http_status": "",
                    "retrieval_timestamp_utc": retrieval_timestamp,
                    "cache_used_timestamp_utc": "",
                    "status": "network_failed",
                    "request_url": request_url,
                    "local_path": "",
                    "error_message": request_error,
                }
                records_by_id[request_id] = record
                _write_request_manifest(
                    list(records_by_id.values()), request_manifest_path
                )
                remaining = ", ".join(
                    f"{item_start.isoformat()}..{item_end.isoformat()}"
                    for item_start, item_end in planned_chunks[chunk_index:]
                )
                raise ValidatedDataError(
                    f"{request_error}; unretrieved FBIL intervals: {remaining}. "
                    "Manual action: restore access to the official NSE/FBIL "
                    "endpoint and rerun the builder; do not substitute data."
                )
            http_status = int(response.status_code)
            content = response.content
            request_url = response.url or request_url
            error_message = request_error

        basic_stats: dict[str, Any] = {
            "returned_min_date": "",
            "returned_max_date": "",
            "record_count": 0,
            "unique_date_count": 0,
            "duplicate_count": 0,
            "byte_count": int(len(content)),
            "response_sha256": sha256_bytes(content),
            "cap_encountered": False,
        }
        if http_status != 200:
            record = {
                "request_id": request_id,
                "requested_start": requested_start.isoformat(),
                "requested_end": requested_end.isoformat(),
                **basic_stats,
                "http_status": http_status,
                "retrieval_timestamp_utc": retrieval_timestamp,
                "cache_used_timestamp_utc": cache_used_timestamp,
                "status": "http_failed",
                "request_url": request_url,
                "local_path": "",
                "error_message": error_message
                or f"official endpoint returned HTTP {http_status}",
            }
            records_by_id[request_id] = record
            _write_request_manifest(
                list(records_by_id.values()), request_manifest_path
            )
            raise ValidatedDataError(
                f"FBIL returned HTTP {http_status} for {request_id}; "
                f"unretrieved interval {requested_start}..{end}. Manual "
                "action: restore official endpoint access and rerun."
            )
        try:
            parsed, stats = parse_fbil_payload(
                content, requested_start, requested_end
            )
        except ValidatedDataError as exc:
            failed_path = raw_directory / (
                f"failed_{request_id}_{basic_stats['response_sha256'][:12]}.bin"
            )
            if not failed_path.exists():
                atomic_write_bytes(failed_path, content)
            record = {
                "request_id": request_id,
                "requested_start": requested_start.isoformat(),
                "requested_end": requested_end.isoformat(),
                **basic_stats,
                "http_status": http_status,
                "retrieval_timestamp_utc": retrieval_timestamp,
                "cache_used_timestamp_utc": cache_used_timestamp,
                "status": "validation_failed",
                "request_url": request_url,
                "local_path": project_relative(failed_path, project_root),
                "error_message": str(exc),
            }
            records_by_id[request_id] = record
            _write_request_manifest(
                list(records_by_id.values()), request_manifest_path
            )
            raise ValidatedDataError(
                f"FBIL validation failed for {request_id}: {exc}; "
                f"unretrieved interval {requested_start}..{end}. Manual "
                "action: inspect the preserved failed payload and restore an "
                "official valid response; do not substitute data."
            ) from exc
        record: dict[str, Any] = {
            "request_id": request_id,
            "requested_start": requested_start.isoformat(),
            "requested_end": requested_end.isoformat(),
            **stats,
            "http_status": http_status,
            "retrieval_timestamp_utc": retrieval_timestamp,
            "cache_used_timestamp_utc": cache_used_timestamp,
            "status": status,
            "request_url": request_url,
            "local_path": project_relative(path, project_root),
            "error_message": error_message,
        }
        records_by_id[request_id] = record
        if bool(stats["cap_encountered"]):
            failed_path = raw_directory / (
                f"failed_cap_{request_id}_{stats['response_sha256'][:12]}.bin"
            )
            if not failed_path.exists():
                atomic_write_bytes(failed_path, content)
            records_by_id[request_id]["status"] = "cap_rejected"
            records_by_id[request_id]["local_path"] = project_relative(
                failed_path, project_root
            )
            records_by_id[request_id]["error_message"] = (
                f"response reached apparent cap {FBIL_APPARENT_CAP}"
            )
            _write_request_manifest(
                list(records_by_id.values()), request_manifest_path
            )
            raise FbilCapError(
                f"FBIL chunk {request_id} reached the apparent "
                f"{FBIL_APPARENT_CAP}-record cap"
            )
        if status == "downloaded":
            atomic_write_bytes(path, content)

        parsed["source_spot_file"] = project_relative(path, project_root)
        parsed["source_response_sha256"] = stats["response_sha256"]
        parsed["source_request_id"] = request_id
        frames.append(parsed)
        _write_request_manifest(
            list(records_by_id.values()), request_manifest_path
        )

    if not frames:
        raise ValidatedDataError("no FBIL chunks were acquired")
    raw = pd.concat(frames, ignore_index=True)
    requested_ids = {
        f"{chunk_start.isoformat()}_{chunk_end.isoformat()}"
        for chunk_start, chunk_end in planned_chunks
    }
    manifest = pd.DataFrame(
        [
            record
            for request_id, record in records_by_id.items()
            if request_id in requested_ids
        ],
        columns=FBIL_REQUEST_MANIFEST_COLUMNS,
    ).sort_values(["requested_start", "requested_end"], kind="stable")
    return raw, manifest


def resolve_fbil_duplicates(
    raw: pd.DataFrame,
    *,
    diagnostic_path: Path | None = None,
    material_tolerance: float = 1e-12,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Resolve same-date FBIL rows using the latest source timestamp.

    The result does not depend on response or file order. If the latest
    timestamp is tied and the USD/INR values differ materially, the date is
    unresolved and an error is raised after the diagnostics are written.
    """

    required = {
        "trade_date",
        "source_timestamp_utc",
        "spot_usdinr",
        "source_spot_file",
        "source_response_sha256",
        "source_request_id",
    }
    missing = required - set(raw.columns)
    if missing:
        raise ValidatedDataError(
            f"FBIL duplicate resolver is missing columns: {sorted(missing)}"
        )
    working = raw.copy()
    working["trade_date"] = _normalise_date_series(working["trade_date"])
    working["source_timestamp_utc"] = pd.to_datetime(
        working["source_timestamp_utc"], utc=True, errors="coerce"
    )
    if working[list(required)].isna().any().any():
        raise ValidatedDataError(
            "FBIL duplicate resolver received missing required values"
        )
    working = working.sort_values(
        [
            "trade_date",
            "source_timestamp_utc",
            "source_spot_file",
            "source_request_id",
            "spot_usdinr",
        ],
        kind="stable",
    )

    selected_rows: list[pd.Series] = []
    diagnostic_rows: list[dict[str, Any]] = []
    unresolved_dates: list[str] = []
    for trade_date, group in working.groupby("trade_date", sort=True):
        latest_timestamp = group["source_timestamp_utc"].max()
        latest = group.loc[group["source_timestamp_utc"] == latest_timestamp]
        latest_values = np.sort(latest["spot_usdinr"].astype(float).unique())
        unresolved = (
            len(latest_values) > 1
            and float(latest_values[-1] - latest_values[0])
            > material_tolerance
        )
        if unresolved:
            unresolved_dates.append(pd.Timestamp(trade_date).date().isoformat())
            chosen_index: Any | None = None
        else:
            chosen_index = latest.sort_values(
                [
                    "source_spot_file",
                    "source_request_id",
                    "source_response_sha256",
                ],
                kind="stable",
            ).index[-1]
            selected_rows.append(working.loc[chosen_index])

        if len(group) > 1:
            group_values = group["spot_usdinr"].astype(float)
            material_conflict = bool(
                group_values.max() - group_values.min() > material_tolerance
            )
            selected_value = (
                float(working.loc[chosen_index, "spot_usdinr"])
                if chosen_index is not None
                else np.nan
            )
            for index, row in group.iterrows():
                diagnostic_rows.append(
                    {
                        "trade_date": pd.Timestamp(trade_date),
                        "source_timestamp_utc": row["source_timestamp_utc"],
                        "spot_usdinr": float(row["spot_usdinr"]),
                        "source_spot_file": row["source_spot_file"],
                        "source_request_id": row["source_request_id"],
                        "source_response_sha256": row[
                            "source_response_sha256"
                        ],
                        "selected": bool(
                            chosen_index is not None and index == chosen_index
                        ),
                        "material_conflict": material_conflict,
                        "spot_delta_from_selected": (
                            float(row["spot_usdinr"]) - selected_value
                            if chosen_index is not None
                            else np.nan
                        ),
                        "resolution": (
                            "unresolved_tied_latest_timestamp"
                            if unresolved
                            else "latest_source_timestamp"
                        ),
                    }
                )

    diagnostics = pd.DataFrame(
        diagnostic_rows,
        columns=[
            "trade_date",
            "source_timestamp_utc",
            "spot_usdinr",
            "source_spot_file",
            "source_request_id",
            "source_response_sha256",
            "selected",
            "material_conflict",
            "spot_delta_from_selected",
            "resolution",
        ],
    )
    if diagnostic_path is not None:
        atomic_write_csv(diagnostics, diagnostic_path)
    if unresolved_dates:
        raise ValidatedDataError(
            "FBIL conflicts have tied latest timestamps with different values: "
            + ", ".join(unresolved_dates)
        )

    resolved = pd.DataFrame(selected_rows).reset_index(drop=True)
    resolved = resolved.sort_values("trade_date", kind="stable").reset_index(
        drop=True
    )
    if resolved.duplicated("trade_date").any():
        raise ValidatedDataError("FBIL duplicate resolution did not yield unique dates")
    return resolved, diagnostics


def parse_currency_holidays(paths: Iterable[Path]) -> set[pd.Timestamp]:
    """Parse NSE Currency Derivatives holiday JSON files."""

    holidays: set[pd.Timestamp] = set()
    for path in paths:
        try:
            payload = json.loads(path.read_bytes())
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValidatedDataError(
                f"invalid NSE currency holiday file {path}: {exc}"
            ) from exc
        records = payload.get("CD") if isinstance(payload, dict) else None
        if not isinstance(records, list):
            raise ValidatedDataError(f"NSE holiday file lacks CD records: {path}")
        for record in records:
            if not isinstance(record, dict):
                continue
            parsed = pd.to_datetime(
                record.get("tradingDate"),
                format="%d-%b-%Y",
                errors="coerce",
            )
            if not pd.isna(parsed):
                holidays.add(pd.Timestamp(parsed).normalize())
    return holidays


def expected_currency_sessions(
    start: date | pd.Timestamp,
    end: date | pd.Timestamp,
    holidays: set[pd.Timestamp],
) -> pd.DatetimeIndex:
    """Return weekdays excluding NSE Currency Derivatives holidays."""

    start_ts = pd.Timestamp(start).normalize()
    end_ts = pd.Timestamp(end).normalize()
    if start_ts > end_ts:
        raise ValueError("start must not be after end")
    dates = pd.date_range(start_ts, end_ts, freq="D")
    result = pd.DatetimeIndex(
        [
            item
            for item in dates
            if item.weekday() < 5 and item.normalize() not in holidays
        ],
        name="trade_date",
    )
    return result.astype("datetime64[ns]")


def spot_gap_diagnostics(
    resolved_spot: pd.DataFrame,
    expected_sessions: pd.DatetimeIndex,
) -> pd.DataFrame:
    """Return every expected session with no resolved FBIL observation."""

    observed = set(
        _normalise_date_series(resolved_spot["trade_date"]).dropna()
    )
    missing = [item for item in expected_sessions if item not in observed]
    expected_list = list(expected_sessions)
    position = {item: index for index, item in enumerate(expected_list)}
    rows: list[dict[str, Any]] = []
    for item in missing:
        index = position[item]
        previous_observed = next(
            (
                expected_list[candidate]
                for candidate in range(index - 1, -1, -1)
                if expected_list[candidate] in observed
            ),
            pd.NaT,
        )
        next_observed = next(
            (
                expected_list[candidate]
                for candidate in range(index + 1, len(expected_list))
                if expected_list[candidate] in observed
            ),
            pd.NaT,
        )
        rows.append(
            {
                "missing_expected_date": item,
                "previous_observed_date": previous_observed,
                "next_observed_date": next_observed,
                "calendar_gap_days": (
                    int((next_observed - previous_observed).days)
                    if not pd.isna(previous_observed)
                    and not pd.isna(next_observed)
                    else pd.NA
                ),
                "explanation": "missing from resolved FBIL response sequence",
            }
        )
    return pd.DataFrame(
        rows,
        columns=[
            "missing_expected_date",
            "previous_observed_date",
            "next_observed_date",
            "calendar_gap_days",
            "explanation",
        ],
    )


def construct_spot_state(
    resolved_spot: pd.DataFrame,
    expected_sessions: pd.DatetimeIndex,
) -> pd.DataFrame:
    """Construct returns, RV5/RV20/RV60 and lag-one spot states without crossing session gaps."""

    required = {
        "trade_date",
        "spot_usdinr",
        "source_timestamp_utc",
        "source_spot_file",
        "source_response_sha256",
        "source_request_id",
    }
    missing = required - set(resolved_spot.columns)
    if missing:
        raise ValidatedDataError(
            f"resolved spot data is missing columns: {sorted(missing)}"
        )
    if resolved_spot.duplicated("trade_date").any():
        raise ValidatedDataError("resolved spot dates must be unique")
    indexed = resolved_spot[
        [
            "trade_date",
            "spot_usdinr",
            "source_timestamp_utc",
            "source_spot_file",
            "source_response_sha256",
            "source_request_id",
        ]
    ].copy()
    indexed["trade_date"] = _normalise_date_series(indexed["trade_date"])
    indexed = indexed.set_index("trade_date").sort_index()
    omitted_dates = indexed.index.difference(expected_sessions)
    if len(omitted_dates):
        raise ValidatedDataError(
            "expected session index omits resolved FBIL dates: "
            + ", ".join(item.date().isoformat() for item in omitted_dates)
        )
    state = indexed.reindex(expected_sessions).rename_axis("trade_date")
    state["spot_observed"] = state["spot_usdinr"].notna()
    state["spot_return_is_continuous"] = (
        state["spot_observed"] & state["spot_observed"].shift(1).fillna(False)
    ).astype(bool)
    raw_return = np.log(state["spot_usdinr"] / state["spot_usdinr"].shift(1))
    state["spot_log_return"] = raw_return.where(
        state["spot_return_is_continuous"]
    )
    state["absolute_spot_return"] = state["spot_log_return"].abs()
    state["spot_continuity_segment"] = (
        ~state["spot_return_is_continuous"]
    ).cumsum()

    for window in (5, 20, 60):
        column = f"realised_volatility_{window}d"
        state[column] = state.groupby(
            "spot_continuity_segment", sort=False
        )["spot_log_return"].transform(
            lambda values, size=window: values.rolling(
                window=size, min_periods=size
            ).std(ddof=1)
            * math.sqrt(ANNUALISATION_FACTOR)
        )

    lag_sources = [
        "spot_log_return",
        "absolute_spot_return",
        "realised_volatility_5d",
        "realised_volatility_20d",
        "realised_volatility_60d",
    ]
    for column in lag_sources:
        state[f"lag1_{column}"] = state[column].shift(1)
    return state.reset_index()


def annual_percent_yield_to_continuous(
    raw_percent_yield: float,
    tenor_year_fraction: float,
) -> float:
    """Convert an annual simple short-tenor yield to a continuously compounded rate.

    If ``Y`` is the quoted annual percentage yield and ``tau`` is the tenor
    year fraction, the conversion is
    ``log(1 + (Y/100) * tau) / tau``.
    """

    raw = float(raw_percent_yield)
    tenor = float(tenor_year_fraction)
    if not math.isfinite(raw):
        raise ValueError("raw_percent_yield must be finite")
    if not math.isfinite(tenor) or tenor <= 0:
        raise ValueError("tenor_year_fraction must be finite and positive")
    gross = 1.0 + (raw / 100.0) * tenor
    if gross <= 0:
        raise ValueError("quoted yield implies a nonpositive tenor gross return")
    return math.log(gross) / tenor


def _parse_month_day(value: str, release_date: date) -> date:
    normalised = re.sub(r"\s+", " ", value.strip())
    parsed: datetime | None = None
    for fmt in ("%b. %d %Y", "%b %d %Y"):
        try:
            parsed = datetime.strptime(
                f"{normalised} {release_date.year}", fmt
            )
            break
        except ValueError:
            continue
    if parsed is None:
        raise ValidatedDataError(f"unparseable RBI week-ended date {value!r}")
    candidate = parsed.date()
    if candidate > release_date:
        candidate = candidate.replace(year=candidate.year - 1)
    return candidate


def parse_rbi_wss_report(
    content: bytes,
    *,
    source_path: str,
    source_report_id: str,
) -> pd.DataFrame:
    """Parse the five most recent 91-day yields from one RBI WSS report."""

    soup = BeautifulSoup(content, "html.parser")
    text = soup.get_text(" ", strip=True)
    release_match = re.search(
        r"Date\s*:\s*([A-Z][a-z]{2}\s+\d{1,2},\s+\d{4})", text
    )
    if release_match is None:
        raise ValidatedDataError(
            f"RBI report {source_report_id} lacks a release date"
        )
    release_date = datetime.strptime(
        release_match.group(1), "%b %d, %Y"
    ).date()
    rows = [
        [
            cell.get_text(" ", strip=True)
            for cell in row.find_all(["th", "td"], recursive=False)
        ]
        for row in soup.find_all("tr")
    ]
    date_pattern = re.compile(r"^[A-Z][a-z]{2}\.?\s+\d{1,2}$")
    date_cells: list[str] | None = None
    value_cells: list[str] | None = None
    for row in rows:
        if len(row) >= 5 and sum(bool(date_pattern.match(item)) for item in row) >= 5:
            matched = [item for item in row if date_pattern.match(item)]
            date_cells = matched[-5:]
        if row and row[0].strip() == RBI_RATE_SERIES and len(row) >= 6:
            value_cells = row[-5:]
    if date_cells is None or value_cells is None:
        raise ValidatedDataError(
            f"RBI report {source_report_id} lacks dates or the target series"
        )

    observations: list[dict[str, Any]] = []
    for month_day, raw_value in zip(date_cells, value_cells, strict=True):
        observation_date = _parse_month_day(month_day, release_date)
        if observation_date > release_date:
            raise ValidatedDataError(
                f"RBI observation follows release in {source_report_id}"
            )
        normalised_value = raw_value.replace(",", "").strip()
        if normalised_value in {"", "..", "-", "--"}:
            continue
        try:
            raw_percent = float(normalised_value)
        except ValueError as exc:
            raise ValidatedDataError(
                f"invalid RBI yield {raw_value!r} in {source_report_id}"
            ) from exc
        observations.append(
            {
                "india_rate_observation_date": pd.Timestamp(observation_date),
                "india_rate_release_date": pd.Timestamp(release_date),
                "india_rate_raw_percent": raw_percent,
                "india_rate_source_report_id": source_report_id,
                "source_india_rate_file": source_path,
            }
        )
    if not observations:
        raise ValidatedDataError(
            f"RBI report {source_report_id} has no numeric target observations"
        )
    return pd.DataFrame(observations)


def load_rbi_vintages(
    report_paths: Sequence[Path],
    *,
    project_root: Path,
    source_url_by_path: Mapping[str, str] | None = None,
) -> pd.DataFrame:
    """Load all RBI report vintages, keeping their release dates."""

    frames: list[pd.DataFrame] = []
    source_url_by_path = source_url_by_path or {}
    for path in sorted(report_paths):
        relative = project_relative(path, project_root)
        source_url = source_url_by_path.get(relative, "")
        identifier_match = re.search(r"[?&]Id=(\d+)", source_url)
        source_report_id = (
            f"RBI_WSS_ID_{identifier_match.group(1)}"
            if identifier_match
            else f"RBI_WSS_{path.stem.removeprefix('ratios_rates_')}"
        )
        frames.append(
            parse_rbi_wss_report(
                path.read_bytes(),
                source_path=relative,
                source_report_id=source_report_id,
            )
        )
    if not frames:
        raise ValidatedDataError("no RBI WSS reports were supplied")
    vintages = pd.concat(frames, ignore_index=True)
    conflict_counts = (
        vintages.groupby(
            [
                "india_rate_release_date",
                "india_rate_observation_date",
                "india_rate_source_report_id",
            ]
        )["india_rate_raw_percent"]
        .nunique()
        .gt(1)
    )
    if conflict_counts.any():
        raise ValidatedDataError(
            "an RBI report contains conflicting values for one observation"
        )
    return vintages.sort_values(
        [
            "india_rate_release_date",
            "india_rate_observation_date",
            "india_rate_source_report_id",
        ],
        kind="stable",
    ).reset_index(drop=True)


def prepare_rbi_rate_events(vintages: pd.DataFrame) -> pd.DataFrame:
    """Reduce each report to its latest observation known at release."""

    required = {
        "india_rate_observation_date",
        "india_rate_release_date",
        "india_rate_raw_percent",
        "india_rate_source_report_id",
        "source_india_rate_file",
    }
    missing = required - set(vintages.columns)
    if missing:
        raise ValidatedDataError(
            f"RBI vintages are missing columns: {sorted(missing)}"
        )
    working = vintages.copy()
    for column in (
        "india_rate_observation_date",
        "india_rate_release_date",
    ):
        working[column] = _normalise_date_series(working[column])
    working["india_rate_raw_percent"] = pd.to_numeric(
        working["india_rate_raw_percent"], errors="coerce"
    )
    invalid = (
        working[list(required)].isna().any(axis=1)
        | (
            working["india_rate_observation_date"]
            > working["india_rate_release_date"]
        )
        | ~np.isfinite(working["india_rate_raw_percent"])
    )
    if invalid.any():
        raise ValidatedDataError("RBI vintages contain invalid timing or yields")

    per_report = (
        working.sort_values(
            [
                "india_rate_release_date",
                "india_rate_source_report_id",
                "india_rate_observation_date",
            ],
            kind="stable",
        )
        .groupby(
            ["india_rate_release_date", "india_rate_source_report_id"],
            as_index=False,
            sort=True,
        )
        .tail(1)
    )
    release_conflicts = (
        per_report.groupby("india_rate_release_date")[
            "india_rate_raw_percent"
        ]
        .nunique()
        .gt(1)
    )
    if release_conflicts.any():
        dates = [
            pd.Timestamp(item).date().isoformat()
            for item in release_conflicts[release_conflicts].index
        ]
        raise ValidatedDataError(
            "multiple RBI reports conflict on one release date: "
            + ", ".join(dates)
        )
    events = (
        per_report.sort_values(
            [
                "india_rate_release_date",
                "india_rate_observation_date",
                "india_rate_source_report_id",
            ],
            kind="stable",
        )
        .drop_duplicates("india_rate_release_date", keep="last")
        .reset_index(drop=True)
    )
    events["india_rate_availability_date"] = events[
        "india_rate_release_date"
    ]
    events["india_rate_continuous"] = events[
        "india_rate_raw_percent"
    ].map(
        lambda value: annual_percent_yield_to_continuous(
            float(value), RBI_TENOR_DAYS / 365.0
        )
    )
    events["india_rate"] = events["india_rate_continuous"]
    events["india_rate_source"] = f"RBI WSS: {RBI_RATE_SERIES}"
    return events.sort_values(
        "india_rate_availability_date", kind="stable"
    ).reset_index(drop=True)


def align_india_rates_point_in_time(
    trade_dates: Sequence[Any] | pd.Series | pd.DatetimeIndex,
    events: pd.DataFrame,
    *,
    max_staleness_days: int = INDIA_RATE_MAX_STALENESS_DAYS,
) -> pd.DataFrame:
    """Align RBI rates using only reports released on or before each trade date."""

    if max_staleness_days < 0:
        raise ValueError("max_staleness_days must be nonnegative")
    dates = pd.DataFrame(
        {
            "trade_date": _normalise_date_series(trade_dates)
        }
    ).drop_duplicates()
    dates = dates.dropna().sort_values("trade_date").reset_index(drop=True)
    prepared = events.copy()
    for column in (
        "india_rate_observation_date",
        "india_rate_release_date",
        "india_rate_availability_date",
    ):
        prepared[column] = _normalise_date_series(prepared[column])
    aligned = pd.merge_asof(
        dates,
        prepared.sort_values("india_rate_availability_date"),
        left_on="trade_date",
        right_on="india_rate_availability_date",
        direction="backward",
        allow_exact_matches=True,
    )
    aligned["india_rate_observation_staleness_days"] = (
        aligned["trade_date"] - aligned["india_rate_observation_date"]
    ).dt.days.astype("Int64")
    aligned["india_rate_release_staleness_days"] = (
        aligned["trade_date"] - aligned["india_rate_release_date"]
    ).dt.days.astype("Int64")
    aligned["india_rate_is_point_in_time"] = (
        aligned["india_rate_availability_date"].notna()
        & (
            aligned["india_rate_availability_date"]
            <= aligned["trade_date"]
        )
    )
    aligned["india_rate_is_fresh"] = (
        aligned["india_rate_observation_staleness_days"]
        .le(max_staleness_days)
        .fillna(False)
    )
    if (
        aligned.loc[
            aligned["india_rate_availability_date"].notna(),
            "india_rate_availability_date",
        ]
        > aligned.loc[
            aligned["india_rate_availability_date"].notna(), "trade_date"
        ]
    ).any():
        raise ValidatedDataError("future RBI availability entered an alignment")
    return aligned


def load_us_rate_events(
    path: Path,
    *,
    project_root: Path,
) -> pd.DataFrame:
    """Load DGS3MO, treating each observation as available on the next calendar day."""

    frame = pd.read_csv(path, na_values=["."])
    if not {"observation_date", "DGS3MO"}.issubset(frame.columns):
        raise ValidatedDataError("FRED input lacks observation_date and DGS3MO")
    events = pd.DataFrame(
        {
            "us_rate_observation_date": _normalise_date_series(
                frame["observation_date"]
            ),
            "us_rate_raw_percent": pd.to_numeric(
                frame["DGS3MO"], errors="coerce"
            ),
        }
    ).dropna()
    if events.duplicated("us_rate_observation_date").any():
        raise ValidatedDataError("FRED DGS3MO contains duplicate observation dates")
    events["us_rate_assumed_availability_date"] = (
        events["us_rate_observation_date"] + pd.Timedelta(days=1)
    )
    events["us_rate_continuous"] = events["us_rate_raw_percent"].map(
        lambda value: annual_percent_yield_to_continuous(
            float(value), US_TENOR_YEAR_FRACTION
        )
    )
    events["us_rate"] = events["us_rate_continuous"]
    events["us_rate_source"] = (
        "FRED DGS3MO: 3-Month Treasury Constant Maturity Rate"
    )
    events["source_us_rate_file"] = project_relative(path, project_root)
    return events.sort_values(
        "us_rate_assumed_availability_date", kind="stable"
    ).reset_index(drop=True)


def align_us_rates_point_in_time(
    trade_dates: Sequence[Any] | pd.Series | pd.DatetimeIndex,
    events: pd.DataFrame,
    *,
    max_staleness_days: int = US_RATE_MAX_STALENESS_DAYS,
) -> pd.DataFrame:
    """Align DGS3MO backward using next-calendar-day availability."""

    if max_staleness_days < 0:
        raise ValueError("max_staleness_days must be nonnegative")
    dates = pd.DataFrame(
        {
            "trade_date": _normalise_date_series(trade_dates)
        }
    ).drop_duplicates()
    dates = dates.dropna().sort_values("trade_date").reset_index(drop=True)
    prepared = events.copy()
    for column in (
        "us_rate_observation_date",
        "us_rate_assumed_availability_date",
    ):
        prepared[column] = _normalise_date_series(prepared[column])
    aligned = pd.merge_asof(
        dates,
        prepared.sort_values("us_rate_assumed_availability_date"),
        left_on="trade_date",
        right_on="us_rate_assumed_availability_date",
        direction="backward",
        allow_exact_matches=True,
    )
    aligned["us_rate_staleness_days"] = (
        aligned["trade_date"] - aligned["us_rate_observation_date"]
    ).dt.days.astype("Int64")
    aligned["us_rate_is_point_in_time"] = (
        aligned["us_rate_assumed_availability_date"].notna()
        & (
            aligned["us_rate_assumed_availability_date"]
            <= aligned["trade_date"]
        )
    )
    aligned["us_rate_is_fresh"] = (
        aligned["us_rate_staleness_days"]
        .le(max_staleness_days)
        .fillna(False)
    )
    if (
        aligned.loc[
            aligned["us_rate_assumed_availability_date"].notna(),
            "us_rate_assumed_availability_date",
        ]
        > aligned.loc[
            aligned["us_rate_assumed_availability_date"].notna(),
            "trade_date",
        ]
    ).any():
        raise ValidatedDataError("future US availability entered an alignment")
    return aligned


def load_option_base(
    path: Path,
    *,
    start: date,
    end: date,
    activity_lookback_days: int = 30,
    chunksize: int = 200_000,
) -> pd.DataFrame:
    """Load the option columns from the version-1 option panel."""

    use_columns = [
        "trade_date",
        "expiry_date",
        "option_type",
        "strike",
        "open_price",
        "high_price",
        "low_price",
        "close_price",
        "settlement_price",
        "volume",
        "open_interest",
        "change_in_open_interest",
        "source_contract_id",
        "source_option_file",
        "source_option_format",
    ]
    lower = pd.Timestamp(start - timedelta(days=activity_lookback_days))
    upper = pd.Timestamp(end)
    frames: list[pd.DataFrame] = []
    try:
        reader = pd.read_csv(
            path,
            usecols=use_columns,
            chunksize=chunksize,
            low_memory=False,
        )
        for chunk in reader:
            chunk["trade_date"] = _normalise_date_series(
                chunk["trade_date"]
            )
            selected = chunk.loc[
                chunk["trade_date"].between(lower, upper)
            ].copy()
            if not selected.empty:
                frames.append(selected)
    except (OSError, ValueError, pd.errors.ParserError) as exc:
        raise ValidatedDataError(f"cannot load option base {path}: {exc}") from exc
    if not frames:
        raise ValidatedDataError("option base has no rows in the requested range")
    options = pd.concat(frames, ignore_index=True)
    options["expiry_date"] = _normalise_date_series(options["expiry_date"])
    numeric_columns = [
        "strike",
        "open_price",
        "high_price",
        "low_price",
        "close_price",
        "settlement_price",
        "volume",
        "open_interest",
        "change_in_open_interest",
    ]
    for column in numeric_columns:
        options[column] = pd.to_numeric(options[column], errors="coerce")
    options["option_type"] = (
        options["option_type"].astype("string").str.strip().str.upper()
    )
    options["days_to_expiry"] = (
        options["expiry_date"] - options["trade_date"]
    ).dt.days.astype("Int64")
    options["years_to_expiry"] = (
        options["days_to_expiry"].astype(float) / 365.0
    )
    options = deduplicate_option_contracts(options)
    return options


def deduplicate_option_contracts(options: pd.DataFrame) -> pd.DataFrame:
    """Keep one row per option contract and date."""

    missing = set(ECONOMIC_OPTION_KEY) - set(options.columns)
    if missing:
        raise ValidatedDataError(
            f"option data lacks economic key columns: {sorted(missing)}"
        )
    if not options.duplicated(ECONOMIC_OPTION_KEY).any():
        return options.sort_values(
            ECONOMIC_OPTION_KEY, kind="stable"
        ).reset_index(drop=True)
    value_columns = [
        "open_price",
        "high_price",
        "low_price",
        "close_price",
        "settlement_price",
        "volume",
        "open_interest",
        "change_in_open_interest",
    ]
    ranked = options.copy()
    ranked["_completeness"] = ranked[value_columns].notna().sum(axis=1)
    ranked = ranked.sort_values(
        ECONOMIC_OPTION_KEY
        + ["_completeness", "source_option_file", "source_contract_id"],
        ascending=[True, True, True, True, False, True, True],
        kind="stable",
    )
    duplicate_groups = ranked.loc[
        ranked.duplicated(ECONOMIC_OPTION_KEY, keep=False)
    ].groupby(ECONOMIC_OPTION_KEY, dropna=False)
    for key, group in duplicate_groups:
        if any(
            group[column].dropna().nunique() > 1
            for column in value_columns
        ):
            raise ValidatedDataError(
                f"materially conflicting option duplicates cannot be resolved: {key}"
            )
    return (
        ranked.drop_duplicates(ECONOMIC_OPTION_KEY, keep="first")
        .drop(columns="_completeness")
        .reset_index(drop=True)
    )


def aggregate_daily_option_state(options: pd.DataFrame) -> pd.DataFrame:
    """Aggregate all deduplicated contracts before any pricing filter."""

    if options.duplicated(ECONOMIC_OPTION_KEY).any():
        raise ValidatedDataError(
            "option activity must be aggregated after contract deduplication"
        )
    working = options.copy()
    working["_call_volume"] = working["volume"].where(
        working["option_type"].eq("CE"), 0.0
    )
    working["_put_volume"] = working["volume"].where(
        working["option_type"].eq("PE"), 0.0
    )
    working["_call_oi"] = working["open_interest"].where(
        working["option_type"].eq("CE"), 0.0
    )
    working["_put_oi"] = working["open_interest"].where(
        working["option_type"].eq("PE"), 0.0
    )
    activity = working.groupby("trade_date", as_index=False).agg(
        daily_total_option_volume=(
            "volume",
            lambda values: values.sum(min_count=1),
        ),
        daily_total_open_interest=(
            "open_interest",
            lambda values: values.sum(min_count=1),
        ),
        daily_number_of_traded_contracts=(
            "volume",
            lambda values: int((values > 0).sum()),
        ),
        daily_call_volume=(
            "_call_volume",
            lambda values: values.sum(min_count=1),
        ),
        daily_put_volume=(
            "_put_volume",
            lambda values: values.sum(min_count=1),
        ),
        daily_call_open_interest=(
            "_call_oi",
            lambda values: values.sum(min_count=1),
        ),
        daily_put_open_interest=(
            "_put_oi",
            lambda values: values.sum(min_count=1),
        ),
    )
    activity = activity.sort_values("trade_date", kind="stable").reset_index(
        drop=True
    )
    activity["daily_change_open_interest"] = activity[
        "daily_total_open_interest"
    ].diff()
    activity["lag1_log_total_option_volume"] = np.log1p(
        activity["daily_total_option_volume"]
    ).shift(1)
    activity["lag1_log_total_open_interest"] = np.log1p(
        activity["daily_total_open_interest"]
    ).shift(1)
    activity["lag1_daily_change_open_interest"] = activity[
        "daily_change_open_interest"
    ].shift(1)
    if activity.duplicated("trade_date").any():
        raise ValidatedDataError("daily option state is not unique by date")
    return activity


def build_daily_market_state(
    option_trade_dates: Sequence[Any] | pd.Series | pd.DatetimeIndex,
    spot_state: pd.DataFrame,
    india_rates: pd.DataFrame,
    us_rates: pd.DataFrame,
    activity: pd.DataFrame,
) -> pd.DataFrame:
    """Build one state row for every deduplicated option trading date."""

    daily = pd.DataFrame(
        {
            "trade_date": _normalise_date_series(option_trade_dates)
        }
    ).drop_duplicates()
    daily = daily.dropna().sort_values("trade_date").reset_index(drop=True)
    for source in (spot_state, india_rates, us_rates, activity):
        source = source.copy()
        source["trade_date"] = _normalise_date_series(source["trade_date"])
        if source.duplicated("trade_date").any():
            raise ValidatedDataError("daily merge source is not unique by date")
        daily = daily.merge(
            source,
            on="trade_date",
            how="left",
            validate="one_to_one",
        )
    if daily.duplicated("trade_date").any():
        raise ValidatedDataError("daily market state is not unique by date")
    return daily.sort_values("trade_date", kind="stable").reset_index(drop=True)


def _finite_positive(series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    return pd.Series(
        np.isfinite(numeric.to_numpy(dtype=float, na_value=np.nan))
        & numeric.gt(0).fillna(False).to_numpy(),
        index=series.index,
    )


def _price_within_bounds(
    prices: pd.Series,
    lower: pd.Series,
    upper: pd.Series,
    *,
    tolerance: float,
) -> pd.Series:
    numeric = pd.to_numeric(prices, errors="coerce")
    finite = np.isfinite(numeric.to_numpy(dtype=float, na_value=np.nan))
    result = pd.Series(False, index=prices.index, dtype=bool)
    valid_bounds = lower.notna() & upper.notna()
    result.loc[finite & valid_bounds] = (
        (numeric.loc[finite & valid_bounds] >= lower.loc[finite & valid_bounds] - tolerance)
        & (numeric.loc[finite & valid_bounds] <= upper.loc[finite & valid_bounds] + tolerance)
    )
    return result


def attach_pricing_inputs_and_filters(
    options: pd.DataFrame,
    daily_state: pd.DataFrame,
    *,
    start: date,
    end: date,
    option_tick_tolerance: float = OPTION_TICK_INR,
) -> pd.DataFrame:
    """Merge date-level inputs and apply the close-price eligibility filters."""

    target = options.loc[
        options["trade_date"].between(pd.Timestamp(start), pd.Timestamp(end))
    ].copy()
    state_columns = list(daily_state.columns)
    merged = target.merge(
        daily_state,
        on="trade_date",
        how="left",
        validate="many_to_one",
    )
    merged["market_price"] = merged["close_price"]
    valid_carry = (
        _finite_positive(merged["spot_usdinr"])
        & pd.Series(
            np.isfinite(
                pd.to_numeric(
                    merged["india_rate_continuous"], errors="coerce"
                ).to_numpy(dtype=float, na_value=np.nan)
            ),
            index=merged.index,
        )
        & pd.Series(
            np.isfinite(
                pd.to_numeric(
                    merged["us_rate_continuous"], errors="coerce"
                ).to_numpy(dtype=float, na_value=np.nan)
            ),
            index=merged.index,
        )
        & merged["years_to_expiry"].gt(0).fillna(False)
    )
    carry = (
        merged["india_rate_continuous"] - merged["us_rate_continuous"]
    ) * merged["years_to_expiry"]
    merged["forward_usdinr"] = (
        merged["spot_usdinr"] * np.exp(carry)
    ).where(valid_carry)
    merged["discount_factor_india"] = np.exp(
        -merged["india_rate_continuous"] * merged["years_to_expiry"]
    ).where(valid_carry)
    merged["discount_factor_us"] = np.exp(
        -merged["us_rate_continuous"] * merged["years_to_expiry"]
    ).where(valid_carry)
    merged["spot_moneyness"] = (
        merged["strike"] / merged["spot_usdinr"]
    ).where(_finite_positive(merged["strike"]) & _finite_positive(merged["spot_usdinr"]))
    merged["log_spot_moneyness"] = np.log(merged["spot_moneyness"])
    merged["forward_moneyness"] = (
        merged["strike"] / merged["forward_usdinr"]
    ).where(_finite_positive(merged["strike"]) & _finite_positive(merged["forward_usdinr"]))
    merged["log_forward_moneyness"] = np.log(merged["forward_moneyness"])
    merged["market_price_scaled_by_spot"] = (
        merged["market_price"] / merged["spot_usdinr"]
    ).where(_finite_positive(merged["spot_usdinr"]))

    discounted_spot = merged["spot_usdinr"] * merged["discount_factor_us"]
    discounted_strike = merged["strike"] * merged["discount_factor_india"]
    call_lower = (discounted_spot - discounted_strike).clip(lower=0.0)
    put_lower = (discounted_strike - discounted_spot).clip(lower=0.0)
    merged["option_price_lower_bound"] = np.select(
        [merged["option_type"].eq("CE"), merged["option_type"].eq("PE")],
        [call_lower, put_lower],
        default=np.nan,
    )
    merged["option_price_upper_bound"] = np.select(
        [merged["option_type"].eq("CE"), merged["option_type"].eq("PE")],
        [discounted_spot, discounted_strike],
        default=np.nan,
    )
    merged["close_price_within_bounds"] = _price_within_bounds(
        merged["close_price"],
        merged["option_price_lower_bound"],
        merged["option_price_upper_bound"],
        tolerance=option_tick_tolerance,
    )
    merged["settlement_price_within_bounds"] = _price_within_bounds(
        merged["settlement_price"],
        merged["option_price_lower_bound"],
        merged["option_price_upper_bound"],
        tolerance=option_tick_tolerance,
    )

    merged["filter_valid_option_type"] = merged["option_type"].isin(
        ["CE", "PE"]
    )
    merged["filter_finite_positive_close"] = _finite_positive(
        merged["close_price"]
    )
    merged["filter_finite_positive_spot"] = _finite_positive(
        merged["spot_usdinr"]
    )
    merged["filter_finite_positive_strike"] = _finite_positive(
        merged["strike"]
    )
    merged["filter_positive_ttm"] = _finite_positive(
        merged["years_to_expiry"]
    )
    merged["filter_maturity_7_90d"] = merged[
        "days_to_expiry"
    ].between(
        MATURITY_MIN_DAYS, MATURITY_MAX_DAYS, inclusive="both"
    ).fillna(False)
    merged["filter_valid_india_rate"] = (
        pd.Series(
            np.isfinite(
                pd.to_numeric(
                    merged["india_rate_continuous"], errors="coerce"
                ).to_numpy(dtype=float, na_value=np.nan)
            ),
            index=merged.index,
        )
        & merged["india_rate_is_point_in_time"].fillna(False).astype(bool)
    )
    merged["filter_valid_us_rate"] = (
        pd.Series(
            np.isfinite(
                pd.to_numeric(
                    merged["us_rate_continuous"], errors="coerce"
                ).to_numpy(dtype=float, na_value=np.nan)
            ),
            index=merged.index,
        )
        & merged["us_rate_is_point_in_time"].fillna(False).astype(bool)
    )
    merged["filter_valid_volume"] = _finite_positive(merged["volume"])
    merged["filter_valid_open_interest"] = _finite_positive(
        merged["open_interest"]
    )
    merged["filter_close_within_bounds"] = merged[
        "close_price_within_bounds"
    ].fillna(False)
    merged["is_primary_eligible"] = merged[FILTER_ORDER].all(axis=1)

    for column in state_columns:
        if column == "trade_date":
            continue
        if merged.groupby("trade_date")[column].nunique(dropna=False).max() > 1:
            raise ValidatedDataError(
                f"date-level state is not constant after merge: {column}"
            )
    return merged.sort_values(ECONOMIC_OPTION_KEY, kind="stable").reset_index(
        drop=True
    )


def filter_diagnostics(
    frame: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return filter counts, alone and in sequence, and their intersections."""

    missing = set(FILTER_ORDER) - set(frame.columns)
    if missing:
        raise ValidatedDataError(
            f"filter diagnostics lack columns: {sorted(missing)}"
        )
    rows: list[dict[str, Any]] = []
    remaining = pd.Series(True, index=frame.index)
    for order, column in enumerate(FILTER_ORDER, start=1):
        passed = frame[column].fillna(False).astype(bool)
        next_remaining = remaining & passed
        rows.append(
            {
                "order": order,
                "filter": column,
                "independent_failure_rows": int((~passed).sum()),
                "sequential_removed_rows": int(
                    remaining.sum() - next_remaining.sum()
                ),
                "remaining_rows": int(next_remaining.sum()),
            }
        )
        remaining = next_remaining
    counts = pd.DataFrame(rows)
    if int(counts["sequential_removed_rows"].sum() + remaining.sum()) != len(
        frame
    ):
        raise ValidatedDataError("sequential filter counts do not reconcile")

    failure_signatures = frame[FILTER_ORDER].apply(
        lambda row: "|".join(
            column for column in FILTER_ORDER if not bool(row[column])
        )
        or "PASS_ALL",
        axis=1,
    )
    intersections = (
        failure_signatures.value_counts(dropna=False)
        .rename_axis("failed_filters")
        .reset_index(name="rows")
        .sort_values(["rows", "failed_filters"], ascending=[False, True])
        .reset_index(drop=True)
    )
    pair_rows: list[dict[str, Any]] = []
    for first_position, first in enumerate(FILTER_ORDER):
        first_failure = ~frame[first].fillna(False).astype(bool)
        for second in FILTER_ORDER[first_position + 1 :]:
            second_failure = ~frame[second].fillna(False).astype(bool)
            pair_rows.append(
                {
                    "first_failed_filter": first,
                    "second_failed_filter": second,
                    "intersection_rows": int(
                        (first_failure & second_failure).sum()
                    ),
                }
            )
    pairs = pd.DataFrame(pair_rows)
    return counts, intersections, pairs


def close_settlement_diagnostics(
    frame: pd.DataFrame,
    *,
    option_tick_tolerance: float = OPTION_TICK_INR,
) -> pd.DataFrame:
    """Summarise close-settlement differences and both bound checks."""

    close = pd.to_numeric(frame["close_price"], errors="coerce")
    settlement = pd.to_numeric(frame["settlement_price"], errors="coerce")
    comparable = np.isfinite(close) & np.isfinite(settlement)
    difference = (close - settlement).loc[comparable]
    absolute = difference.abs()
    lower = pd.to_numeric(frame["option_price_lower_bound"], errors="coerce")
    upper = pd.to_numeric(frame["option_price_upper_bound"], errors="coerce")
    finite_bounds = np.isfinite(lower) & np.isfinite(upper)
    close_evaluable = finite_bounds & np.isfinite(close)
    settlement_evaluable = finite_bounds & np.isfinite(settlement)
    close_violations = (
        close_evaluable
        & ~frame["close_price_within_bounds"].fillna(False).astype(bool)
    )
    settlement_violations = (
        settlement_evaluable
        & ~frame["settlement_price_within_bounds"].fillna(False).astype(bool)
    )
    summary = {
        "rows": int(len(frame)),
        "comparable_close_settlement_rows": int(comparable.sum()),
        "different_close_settlement_rows": int(
            (absolute > 1e-12).sum()
        ),
        "close_greater_than_settlement_rows": int((difference > 0).sum()),
        "settlement_greater_than_close_rows": int((difference < 0).sum()),
        "mean_absolute_difference": (
            float(absolute.mean()) if len(absolute) else np.nan
        ),
        "median_absolute_difference": (
            float(absolute.median()) if len(absolute) else np.nan
        ),
        "p95_absolute_difference": (
            float(absolute.quantile(0.95)) if len(absolute) else np.nan
        ),
        "p99_absolute_difference": (
            float(absolute.quantile(0.99)) if len(absolute) else np.nan
        ),
        "max_absolute_difference": (
            float(absolute.max()) if len(absolute) else np.nan
        ),
        "close_price_bound_evaluable_rows": int(close_evaluable.sum()),
        "close_price_bound_unevaluable_rows": int((~close_evaluable).sum()),
        "close_price_bound_violation_rows": int(close_violations.sum()),
        "settlement_price_bound_evaluable_rows": int(
            settlement_evaluable.sum()
        ),
        "settlement_price_bound_unevaluable_rows": int(
            (~settlement_evaluable).sum()
        ),
        "settlement_price_bound_violation_rows": int(
            settlement_violations.sum()
        ),
        "bound_tolerance_inr": float(option_tick_tolerance),
        "primary_market_price_field": "close_price",
        "settlement_is_diagnostic_only": True,
    }
    return pd.DataFrame([summary])


def validate_canonical_outputs(
    panel: pd.DataFrame,
    daily_state: pd.DataFrame,
) -> None:
    """Check keys, timing, finiteness and target columns."""

    if panel.empty:
        raise ValidatedDataError("canonical option panel is empty")
    if panel.duplicated(ECONOMIC_OPTION_KEY).any():
        raise ValidatedDataError("canonical panel has duplicate economic keys")
    if daily_state.empty or daily_state.duplicated("trade_date").any():
        raise ValidatedDataError("daily state must have one row per date")
    if not panel["market_price"].equals(panel["close_price"]):
        raise ValidatedDataError("market_price is not exactly close_price")
    if not panel["is_primary_eligible"].all():
        raise ValidatedDataError("canonical panel contains ineligible rows")
    missing_filters = set(FILTER_ORDER) - set(panel.columns)
    if missing_filters:
        raise ValidatedDataError(
            f"canonical panel lacks filters: {sorted(missing_filters)}"
        )
    filter_conjunction = panel[FILTER_ORDER].fillna(False).all(axis=1)
    if not filter_conjunction.all():
        raise ValidatedDataError(
            "canonical panel contains a failed eligibility condition"
        )
    if not panel["is_primary_eligible"].equals(filter_conjunction):
        raise ValidatedDataError(
            "primary eligibility flag differs from its filter conjunction"
        )

    required_finite = [
        "market_price",
        "spot_usdinr",
        "strike",
        "years_to_expiry",
        "india_rate_continuous",
        "us_rate_continuous",
        "volume",
        "open_interest",
    ]
    for column in required_finite:
        numeric = pd.to_numeric(panel[column], errors="coerce")
        if not np.isfinite(
            numeric.to_numpy(dtype=float, na_value=np.nan)
        ).all():
            raise ValidatedDataError(
                f"canonical panel has non-finite {column}"
            )
    for column in (
        "market_price",
        "spot_usdinr",
        "strike",
        "years_to_expiry",
        "volume",
        "open_interest",
    ):
        if not pd.to_numeric(panel[column], errors="coerce").gt(0).all():
            raise ValidatedDataError(
                f"canonical panel has nonpositive {column}"
            )
    if (
        panel["india_rate_availability_date"] > panel["trade_date"]
    ).any():
        raise ValidatedDataError("canonical panel has future India rates")
    if (
        panel["us_rate_assumed_availability_date"] > panel["trade_date"]
    ).any():
        raise ValidatedDataError("canonical panel has future US rates")
    invalid_cross_gap = (
        ~daily_state["spot_return_is_continuous"].fillna(False)
        & daily_state["spot_log_return"].notna()
    )
    if invalid_cross_gap.any():
        raise ValidatedDataError("a spot return crosses a continuity break")


def snapshot_hashes(paths: Iterable[Path], project_root: Path) -> dict[str, str]:
    """Return a stable per-file hash map for files and directory trees."""

    files: list[Path] = []
    for path in paths:
        if path.is_dir():
            files.extend(item for item in path.rglob("*") if item.is_file())
        elif path.is_file():
            files.append(path)
        else:
            raise ValidatedDataError(f"protected legacy path is missing: {path}")
    return {
        project_relative(path, project_root): sha256_file(path)
        for path in sorted(set(files))
    }


def assert_hash_snapshot_unchanged(
    before: Mapping[str, str],
    paths: Iterable[Path],
    project_root: Path,
) -> dict[str, str]:
    """Re-hash protected paths and raise if any version-1 file changed."""

    after = snapshot_hashes(paths, project_root)
    if dict(before) != after:
        changed = sorted(
            path
            for path in set(before) | set(after)
            if before.get(path) != after.get(path)
        )
        raise ValidatedDataError(
            "protected legacy artifacts changed: " + ", ".join(changed)
        )
    return after


def assert_output_paths_are_versioned(
    output_paths: Iterable[Path],
    protected_paths: Iterable[Path],
) -> None:
    """Raise if any output path equals or lies inside a protected version-1 path."""

    protected_resolved = [path.resolve() for path in protected_paths]
    for output in output_paths:
        resolved = output.resolve()
        for protected in protected_resolved:
            if resolved == protected:
                raise ValidatedDataError(
                    f"v2 output overlaps protected legacy path: {output}"
                )
            if protected.is_dir() and protected in resolved.parents:
                raise ValidatedDataError(
                    f"v2 output falls inside protected legacy tree: {output}"
                )


def load_source_url_map(manifest_path: Path) -> dict[str, str]:
    """Map cached source paths to their source URLs from the version-1 manifest."""

    if not manifest_path.exists():
        return {}
    with manifest_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return {
        row.get("local_path", ""): row.get("url", "")
        for row in rows
        if row.get("local_path")
    }


def data_dictionary_for_outputs(
    panel_columns: Sequence[str],
    daily_columns: Sequence[str],
) -> pd.DataFrame:
    """Create a data dictionary for both output CSVs."""

    descriptions: dict[str, tuple[str, str, str, str]] = {
        "trade_date": ("Option valuation/trading date.", "date", "NSE", "contemporaneous"),
        "expiry_date": ("Contract expiry date.", "date", "NSE", "contemporaneous"),
        "days_to_expiry": ("Calendar days from valuation to expiry.", "days", "Constructed", "contemporaneous"),
        "years_to_expiry": ("ACT/365 time to expiry.", "years", "Constructed", "contemporaneous"),
        "option_type": ("CE call or PE put.", "category", "NSE", "contemporaneous"),
        "strike": ("USD/INR strike.", "INR per USD", "NSE", "contemporaneous"),
        "open_price": ("Opening option premium.", "INR per USD", "NSE", "contemporaneous"),
        "high_price": ("High option premium.", "INR per USD", "NSE", "contemporaneous"),
        "low_price": ("Low option premium.", "INR per USD", "NSE", "contemporaneous"),
        "close_price": ("Observed closing option premium.", "INR per USD", "NSE", "contemporaneous"),
        "settlement_price": ("Exchange settlement premium; diagnostic only.", "INR per USD", "NSE", "contemporaneous"),
        "market_price": ("Primary v2 target; exactly close_price.", "INR per USD", "Constructed", "contemporaneous"),
        "volume": ("Traded contracts.", "contracts", "NSE", "contemporaneous"),
        "open_interest": ("Open contracts.", "contracts", "NSE", "contemporaneous"),
        "change_in_open_interest": ("Unavailable contract-level OI change.", "contracts", "NSE", "contemporaneous"),
        "source_contract_id": ("Original NSE contract identifier.", "text", "NSE", "provenance"),
        "source_option_file": ("Legacy raw option archive provenance.", "path", "NSE", "provenance"),
        "source_option_format": ("NSE source schema.", "text", "NSE", "provenance"),
        "spot_usdinr": ("Resolved FBIL reference rate.", "INR per USD", "FBIL via NSE", "contemporaneous"),
        "source_timestamp_utc": (
            "Preserved FBIL CDR_TIMESTAMP; accepted only when its IST date equals trade_date and its time is no later than 17:00 IST.",
            "UTC timestamp",
            "FBIL via NSE",
            "source metadata",
        ),
        "source_spot_file": ("Version-2 raw FBIL response path.", "path", "FBIL via NSE", "provenance"),
        "source_response_sha256": ("Raw FBIL response SHA-256.", "hex digest", "Constructed", "provenance"),
        "source_request_id": ("FBIL request interval identifier.", "text", "Constructed", "provenance"),
        "spot_observed": ("Whether a resolved FBIL value exists.", "boolean", "Constructed", "contemporaneous"),
        "spot_return_is_continuous": ("Current and prior expected sessions both have spot.", "boolean", "Constructed", "contemporaneous"),
        "spot_continuity_segment": ("Identifier reset at each continuity break.", "integer", "Constructed", "contemporaneous"),
        "spot_log_return": ("log(S_t/S_t-1), only across consecutive expected sessions.", "log return", "Constructed", "contemporaneous"),
        "absolute_spot_return": ("Absolute spot log return.", "absolute log return", "Constructed", "contemporaneous"),
        "india_rate_observation_date": ("RBI week-ended observation date.", "date", "RBI WSS", "point-in-time aligned"),
        "india_rate_release_date": ("RBI report release date.", "date", "RBI WSS", "point-in-time aligned"),
        "india_rate_availability_date": ("Assumed RBI availability date; equal to release date.", "date", "Constructed", "point-in-time aligned"),
        "india_rate_raw_percent": ("Original 91-day primary yield quote.", "annual percent", "RBI WSS", "point-in-time aligned"),
        "india_rate_continuous": ("Continuous annual modelling rate.", "decimal annual rate", "Constructed", "point-in-time aligned"),
        "india_rate": ("Alias of india_rate_continuous.", "decimal annual rate", "Constructed", "point-in-time aligned"),
        "india_rate_source_report_id": ("RBI report identifier.", "text", "RBI WSS", "provenance"),
        "source_india_rate_file": ("Cached RBI report path.", "path", "RBI WSS", "provenance"),
        "india_rate_source": ("Exact RBI series label.", "text", "RBI WSS", "provenance"),
        "india_rate_observation_staleness_days": ("trade_date minus observation date.", "calendar days", "Constructed", "point-in-time aligned"),
        "india_rate_release_staleness_days": ("trade_date minus release date.", "calendar days", "Constructed", "point-in-time aligned"),
        "india_rate_is_point_in_time": ("Availability date does not exceed trade date.", "boolean", "Constructed", "point-in-time check"),
        "india_rate_is_fresh": (f"Diagnostic only: observation staleness is at most {INDIA_RATE_MAX_STALENESS_DAYS} days; not an eligibility filter.", "boolean", "Constructed", "staleness diagnostic"),
        "us_rate_observation_date": ("DGS3MO observation date.", "date", "FRED", "point-in-time aligned"),
        "us_rate_assumed_availability_date": ("Observation date plus one calendar day.", "date", "Constructed", "point-in-time aligned"),
        "us_rate_raw_percent": ("Original DGS3MO quote.", "annual percent", "FRED", "point-in-time aligned"),
        "us_rate_continuous": ("Continuous annual modelling rate.", "decimal annual rate", "Constructed", "point-in-time aligned"),
        "us_rate": ("Alias of us_rate_continuous.", "decimal annual rate", "Constructed", "point-in-time aligned"),
        "us_rate_source": ("Exact FRED series label.", "text", "FRED", "provenance"),
        "source_us_rate_file": ("Cached FRED CSV path.", "path", "FRED", "provenance"),
        "us_rate_staleness_days": ("trade_date minus US observation date.", "calendar days", "Constructed", "point-in-time aligned"),
        "us_rate_is_point_in_time": ("Assumed availability does not exceed trade date.", "boolean", "Constructed", "point-in-time check"),
        "us_rate_is_fresh": (f"Diagnostic only: observation staleness is at most {US_RATE_MAX_STALENESS_DAYS} days; not an eligibility filter.", "boolean", "Constructed", "staleness diagnostic"),
        "forward_usdinr": ("CIP forward using continuous domestic/foreign rates.", "INR per USD", "Constructed", "contemporaneous"),
        "discount_factor_india": ("exp(-r_india*T).", "ratio", "Constructed", "contemporaneous"),
        "discount_factor_us": ("exp(-r_us*T).", "ratio", "Constructed", "contemporaneous"),
        "spot_moneyness": ("strike / spot.", "ratio", "Constructed", "contemporaneous"),
        "log_spot_moneyness": ("log(strike / spot).", "log ratio", "Constructed", "contemporaneous"),
        "forward_moneyness": ("strike / CIP forward.", "ratio", "Constructed", "contemporaneous"),
        "log_forward_moneyness": ("log(strike / CIP forward).", "log ratio", "Constructed", "contemporaneous"),
        "market_price_scaled_by_spot": ("close_price / spot.", "ratio", "Constructed", "contemporaneous"),
        "option_price_lower_bound": ("Garman-Kohlhagen European lower bound.", "INR per USD", "Constructed", "contemporaneous"),
        "option_price_upper_bound": ("Garman-Kohlhagen European upper bound.", "INR per USD", "Constructed", "contemporaneous"),
        "close_price_within_bounds": (f"Close within bounds using INR {OPTION_TICK_INR} tolerance.", "boolean", "Constructed", "contemporaneous"),
        "settlement_price_within_bounds": (f"Settlement diagnostic within bounds using INR {OPTION_TICK_INR} tolerance.", "boolean", "Constructed", "contemporaneous"),
        "is_primary_eligible": ("Conjunction of all documented v2 close-target filters.", "boolean", "Constructed", "contemporaneous"),
    }
    activity_descriptions = {
        "daily_total_option_volume": ("All-contract daily option volume.", "contracts"),
        "daily_total_open_interest": ("All-contract daily option OI.", "contracts"),
        "daily_number_of_traded_contracts": ("Rows with positive volume.", "count"),
        "daily_call_volume": ("All-contract CE volume.", "contracts"),
        "daily_put_volume": ("All-contract PE volume.", "contracts"),
        "daily_call_open_interest": ("All-contract CE OI.", "contracts"),
        "daily_put_open_interest": ("All-contract PE OI.", "contracts"),
        "daily_change_open_interest": ("First difference of aggregate daily OI.", "contracts"),
        "lag1_log_total_option_volume": ("Lag one of log1p(total daily volume).", "log contracts"),
        "lag1_log_total_open_interest": ("Lag one of log1p(total daily OI).", "log contracts"),
        "lag1_daily_change_open_interest": ("Lag one of aggregate OI change.", "contracts"),
    }
    for column, (description, units) in activity_descriptions.items():
        descriptions[column] = (description, units, "Constructed from NSE", "daily/lagged")
    for window in (5, 20, 60):
        descriptions[f"realised_volatility_{window}d"] = (
            f"sqrt(252) times sample std of exactly {window} contiguous returns.",
            "annualised decimal volatility",
            "Constructed",
            "contemporaneous",
        )
        descriptions[f"lag1_realised_volatility_{window}d"] = (
            f"One expected-session lag of realised_volatility_{window}d.",
            "annualised decimal volatility",
            "Constructed",
            "lagged",
        )
    descriptions["lag1_spot_log_return"] = (
        "One expected-session lag of spot_log_return.",
        "log return",
        "Constructed",
        "lagged",
    )
    descriptions["lag1_absolute_spot_return"] = (
        "One expected-session lag of absolute_spot_return.",
        "absolute log return",
        "Constructed",
        "lagged",
    )
    for filter_column in FILTER_ORDER:
        descriptions[filter_column] = (
            f"Named primary-eligibility condition: {filter_column.removeprefix('filter_').replace('_', ' ')}.",
            "boolean",
            "Constructed",
            "filter",
        )

    rows: list[dict[str, Any]] = []
    for dataset, columns in (
        ("usdinr_option_panel_v2", panel_columns),
        ("daily_market_state_v2", daily_columns),
    ):
        for column in columns:
            if column not in descriptions:
                raise ValidatedDataError(
                    f"data dictionary lacks a definition for {dataset}.{column}"
                )
            description, units, source, timing = descriptions[column]
            rows.append(
                {
                    "dataset": dataset,
                    "column": column,
                    "description": description,
                    "units": units,
                    "source": source,
                    "timing": timing,
                    "market_price_policy": (
                        "primary target is close_price; settlement is diagnostic"
                        if dataset == "usdinr_option_panel_v2"
                        else ""
                    ),
                    "quote_convention_assumption": (
                        "annualised simple/investment-basis short-tenor percent yield"
                        if column
                        in {
                            "india_rate_raw_percent",
                            "india_rate_continuous",
                            "india_rate",
                            "us_rate_raw_percent",
                            "us_rate_continuous",
                            "us_rate",
                        }
                        else ""
                    ),
                    "tenor_year_fraction": (
                        RBI_TENOR_DAYS / 365.0
                        if column
                        in {
                            "india_rate_raw_percent",
                            "india_rate_continuous",
                            "india_rate",
                        }
                        else (
                            US_TENOR_YEAR_FRACTION
                            if column
                            in {
                                "us_rate_raw_percent",
                                "us_rate_continuous",
                                "us_rate",
                            }
                            else ""
                        )
                    ),
                    "rate_conversion_formula": (
                        "log(1 + (raw_percent/100)*tenor_year_fraction) / tenor_year_fraction"
                        if column
                        in {
                            "india_rate_continuous",
                            "india_rate",
                            "us_rate_continuous",
                            "us_rate",
                        }
                        else ""
                    ),
                }
            )
    return pd.DataFrame(rows)
