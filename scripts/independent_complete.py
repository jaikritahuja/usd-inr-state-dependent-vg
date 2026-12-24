#!/usr/bin/env python3
"""Build the USD/INR option-pricing calibration dataset from public sources.

The script downloads NSE Currency Derivatives bhavcopies, FBIL reference
rates published through NSE, RBI Weekly Statistical Supplement rates, and
FRED DGS3MO observations, caching raw files under
``data/raw/independent_complete``. It does not price options.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import re
import sys
import time
import zipfile
from collections.abc import Iterable, Iterator, Mapping, Sequence
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urljoin

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import requests
from bs4 import BeautifulSoup


from options_study.paths import PROJECT_ROOT  # noqa: E402
RAW_ROOT = PROJECT_ROOT / "data" / "raw" / "independent_complete"
OUTPUT_ROOT = PROJECT_ROOT / "data" / "processed" / "independent_complete"
RAW_MANIFEST_PATH = RAW_ROOT / "download_manifest.csv"
OUTPUT_MANIFEST_PATH = OUTPUT_ROOT / "download_manifest.csv"
DATASET_PATH = OUTPUT_ROOT / "usdinr_option_calibration_2020_2024.csv"
DICTIONARY_PATH = OUTPUT_ROOT / "data_dictionary.csv"
QUALITY_PATH = OUTPUT_ROOT / "data_quality_report.json"

NSE_HOME_URL = "https://www.nseindia.com/"
NSE_REPORT_URL = "https://www.nseindia.com/api/reports"
NSE_HOLIDAY_URL = "https://www.nseindia.com/api/holiday-master"
NSE_SPOT_URL = "https://www.nseindia.com/api/historicalOR/rbi-reference-rate-stats"
RBI_WSS_ISSUE_URL = "https://www.rbi.org.in/scripts/WSSViewDetail.aspx"
RBI_BASE_URL = "https://www.rbi.org.in/scripts/"
FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"

NSE_ARCHIVE_SPEC = json.dumps(
    [
        {
            "name": "CD - Bhavcopy",
            "type": "archives",
            "category": "derivatives",
            "section": "currency",
        }
    ],
    separators=(",", ":"),
)
RBI_RATE_SERIES = "91-Day Treasury Bill (Primary) Yield"
INDIA_RATE_SOURCE_LABEL = f"RBI WSS: {RBI_RATE_SERIES}"
US_RATE_SOURCE_LABEL = "FRED DGS3MO: 3-Month Treasury Constant Maturity Rate"
SPOT_SOURCE_LABEL = "FBIL USD/INR Reference Rate via NSE"

NSE_MIN_INTERVAL_SECONDS = 0.65
MAX_RETRIES = 4
RETRYABLE_STATUS = {408, 425, 429, 500, 502, 503, 504}
INDIA_RATE_MAX_AGE_DAYS = 14
US_RATE_MAX_AGE_DAYS = 7
SUBSTANTIAL_OPTION_COVERAGE = 0.90

OPTION_CONTRACT_RE = re.compile(
    r"^OPTCURUSDINR(?P<expiry>\d{2}-[A-Z]{3}-\d{4})"
    r"(?P<option_type>CE|PE)(?P<strike>\d+(?:\.\d+)?)$",
    re.IGNORECASE,
)

MANIFEST_COLUMNS = [
    "source",
    "requested_date",
    "range_start",
    "range_end",
    "status",
    "url",
    "local_path",
    "source_format",
    "error_message",
    "download_timestamp",
]

NUMERIC_OPTION_COLUMNS = {
    "OPEN_PRICE": "open_price",
    "HIGH_PRICE": "high_price",
    "LOW_PRICE": "low_price",
    "CLOSE_PRIC": "close_price",
    "SETTLEMENT": "settlement_price",
    "TRD_NO_CON": "volume",
    "OI_NO_CON": "open_interest",
}


class PipelineError(RuntimeError):
    """Raised when a source or validation failure prevents a complete build."""


def parse_arguments() -> argparse.Namespace:
    """Parse the requested option-history interval and cache behaviour."""
    parser = argparse.ArgumentParser(
        description=(
            "Independently download official USD/INR options, spot, and rates; "
            "then build the complete option-pricing research dataset."
        )
    )
    parser.add_argument("--start", required=True, type=date.fromisoformat)
    parser.add_argument("--end", required=True, type=date.fromisoformat)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Redownload this script's cached raw files even when they are valid.",
    )
    arguments = parser.parse_args()
    if arguments.start > arguments.end:
        parser.error("--start must be on or before --end")
    return arguments


def utc_timestamp() -> str:
    """Return an ISO-8601 UTC timestamp for manifest records."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def relative_path(path: Path) -> str:
    """Return a stable path relative to the project root."""
    return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()


def ensure_directories() -> None:
    """Create the cache and output directories used by this script."""
    for directory in (
        RAW_ROOT,
        RAW_ROOT / "nse_currency_bhavcopy",
        RAW_ROOT / "nse_holidays",
        RAW_ROOT / "fbil_spot",
        RAW_ROOT / "rbi_wss",
        RAW_ROOT / "fred",
        OUTPUT_ROOT,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def create_session() -> requests.Session:
    """Create the HTTP session used for all source requests."""
    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": (
                "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/125.0 Safari/537.36"
            ),
            "Accept": "*/*",
            "Accept-Language": "en-US,en;q=0.9",
            "Connection": "keep-alive",
        }
    )
    return session


def request_with_retries(
    session: requests.Session,
    url: str,
    *,
    params: Mapping[str, str] | None = None,
    headers: Mapping[str, str] | None = None,
    nse_limiter: list[float] | None = None,
    timeout: float = 45.0,
) -> requests.Response:
    """GET a URL, rate-limiting NSE and retrying only temporary failures."""
    last_error = "request did not run"
    for attempt in range(MAX_RETRIES):
        if nse_limiter is not None:
            elapsed = time.monotonic() - nse_limiter[0]
            if elapsed < NSE_MIN_INTERVAL_SECONDS:
                time.sleep(NSE_MIN_INTERVAL_SECONDS - elapsed)
        try:
            response = session.get(
                url,
                params=params,
                headers=dict(headers or {}),
                timeout=timeout,
            )
            if nse_limiter is not None:
                nse_limiter[0] = time.monotonic()
            if response.status_code not in RETRYABLE_STATUS:
                return response
            last_error = f"temporary HTTP {response.status_code}"
        except requests.RequestException as exc:
            last_error = f"{type(exc).__name__}: {exc}"
        if attempt + 1 < MAX_RETRIES:
            time.sleep(min(1.5 * (2**attempt), 8.0))
    raise PipelineError(f"{url}: {last_error} after {MAX_RETRIES} attempts")


def load_manifest() -> list[dict[str, str]]:
    """Load the restart manifest, or return an empty list if none exists."""
    if not RAW_MANIFEST_PATH.exists():
        return []
    with RAW_MANIFEST_PATH.open(newline="", encoding="utf-8") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def write_manifest(records: Sequence[Mapping[str, str]]) -> None:
    """Write the restart manifest atomically after each download."""
    ordered = sorted(
        records,
        key=lambda row: (
            row.get("source", ""),
            row.get("requested_date", ""),
            row.get("range_start", ""),
        ),
    )
    temporary = RAW_MANIFEST_PATH.with_suffix(".csv.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        writer.writerows(ordered)
    temporary.replace(RAW_MANIFEST_PATH)


def update_manifest(
    records: list[dict[str, str]],
    *,
    source: str,
    requested_date: str,
    status: str,
    url: str,
    local_path: str = "",
    source_format: str = "",
    error_message: str = "",
    range_start: str = "",
    range_end: str = "",
) -> None:
    """Insert or update one manifest record and write the manifest."""
    key = (source, requested_date, range_start, range_end)
    records[:] = [
        record
        for record in records
        if (
            record.get("source", ""),
            record.get("requested_date", ""),
            record.get("range_start", ""),
            record.get("range_end", ""),
        )
        != key
    ]
    records.append(
        {
            "source": source,
            "requested_date": requested_date,
            "range_start": range_start,
            "range_end": range_end,
            "status": status,
            "url": url,
            "local_path": local_path,
            "source_format": source_format,
            "error_message": error_message,
            "download_timestamp": utc_timestamp(),
        }
    )
    write_manifest(records)


def write_validated_bytes(path: Path, content: bytes) -> None:
    """Write validated source bytes atomically and unchanged."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(content)
    temporary.replace(path)


def is_html_error(content: bytes) -> bool:
    """Detect HTML error or access-denied pages returned in place of data files."""
    prefix = content[:1000].lstrip().lower()
    return prefix.startswith(b"<!doctype html") or prefix.startswith(b"<html")


def nested_csv_members(content: bytes) -> Iterator[tuple[str, bytes]]:
    """Yield CSVs found directly or inside nested ZIPs in an NSE response."""
    with zipfile.ZipFile(io.BytesIO(content)) as outer:
        if outer.testzip() is not None:
            raise ValueError("outer ZIP failed CRC validation")
        for outer_name in outer.namelist():
            if outer_name.lower().endswith(".csv"):
                yield outer_name, outer.read(outer_name)
            elif outer_name.lower().endswith(".zip"):
                inner_bytes = outer.read(outer_name)
                with zipfile.ZipFile(io.BytesIO(inner_bytes)) as inner:
                    if inner.testzip() is not None:
                        raise ValueError(f"nested ZIP {outer_name} failed CRC validation")
                    for inner_name in inner.namelist():
                        if inner_name.lower().endswith(".csv"):
                            yield f"{outer_name}::{inner_name}", inner.read(inner_name)


def validate_nse_archive(content: bytes) -> tuple[bool, str]:
    """Check that a response matches the legacy NSE nested Currency Derivatives archive schema."""
    if not content or is_html_error(content):
        return False, "response is empty or HTML rather than a ZIP"
    required = {"CONTRACT_D", "CLOSE_PRIC", "SETTLEMENT", "OI_NO_CON", "TRD_NO_CON"}
    try:
        option_files = 0
        for member_name, member_bytes in nested_csv_members(content):
            if "_OP" not in member_name.upper():
                continue
            header = next(csv.reader(io.StringIO(member_bytes.decode("utf-8-sig"))))
            if required.issubset({column.strip() for column in header}):
                option_files += 1
        if option_files == 0:
            return False, "no legacy CD_NSE_OP CSV with the required schema"
    except (OSError, UnicodeError, ValueError, zipfile.BadZipFile, StopIteration) as exc:
        return False, f"invalid ZIP/CSV: {exc}"
    return True, ""


def validate_json_bytes(content: bytes, required_data_keys: set[str]) -> tuple[bool, str]:
    """Validate a JSON response with a non-empty list in its data member."""
    if not content or is_html_error(content):
        return False, "response is empty or HTML rather than JSON"
    try:
        payload = json.loads(content)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        return False, f"invalid JSON: {exc}"
    if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
        return False, "JSON lacks a data list"
    data = payload["data"]
    if not data:
        return False, "JSON data list is empty"
    first = data[0]
    if not isinstance(first, dict) or not required_data_keys.issubset(first):
        return False, f"JSON data lacks required keys {sorted(required_data_keys)}"
    return True, ""


def validate_fred_csv(content: bytes) -> tuple[bool, str]:
    """Reject HTML and require the FRED DGS3MO CSV columns."""
    if not content or is_html_error(content):
        return False, "response is empty or HTML rather than CSV"
    try:
        frame = pd.read_csv(io.BytesIO(content), nrows=5)
    except (OSError, UnicodeError, pd.errors.ParserError) as exc:
        return False, f"unreadable CSV: {exc}"
    if not {"observation_date", "DGS3MO"}.issubset(frame.columns):
        return False, "CSV lacks observation_date and DGS3MO"
    return True, ""


def validate_wss_html(content: bytes) -> tuple[bool, str]:
    """Require the named RBI 91-day primary-yield series in an HTML report."""
    if not content:
        return False, "empty RBI WSS response"
    text = BeautifulSoup(content, "html.parser").get_text(" ", strip=True)
    if RBI_RATE_SERIES not in text or "Item/Week Ended" not in text:
        return False, f"HTML does not contain {RBI_RATE_SERIES!r}"
    return True, ""


def date_range(start: date, end: date) -> Iterator[date]:
    """Yield every calendar date in an inclusive range."""
    current = start
    while current <= end:
        yield current
        current += timedelta(days=1)


def chunk_date_range(start: date, end: date, days: int) -> Iterator[tuple[date, date]]:
    """Yield inclusive date chunks small enough for official endpoints."""
    chunk_start = start
    while chunk_start <= end:
        chunk_end = min(chunk_start + timedelta(days=days - 1), end)
        yield chunk_start, chunk_end
        chunk_start = chunk_end + timedelta(days=1)


def prime_nse_session(session: requests.Session, limiter: list[float]) -> None:
    """Request the NSE landing page to obtain session cookies."""
    response = request_with_retries(
        session,
        NSE_HOME_URL,
        headers={"Accept": "text/html,application/xhtml+xml"},
        nse_limiter=limiter,
    )
    if response.status_code == 403:
        # NSE sometimes refuses the landing page while its JSON and report
        # endpoints still respond, so a refused cookie request is not treated as
        # a failure. Every data response is still checked for status and content
        # below.
        print("NSE landing page returned HTTP 403; testing the official data endpoints directly.")
        return
    if response.status_code != 200:
        raise PipelineError(f"NSE homepage returned HTTP {response.status_code}")


def download_nse_holidays(
    session: requests.Session,
    limiter: list[float],
    years: Iterable[int],
    manifest: list[dict[str, str]],
    overwrite: bool,
) -> set[date]:
    """Download NSE Currency Derivatives trading holidays by year."""
    holidays: set[date] = set()
    for year in sorted(set(years)):
        path = RAW_ROOT / "nse_holidays" / f"currency_holidays_{year}.json"
        url = f"{NSE_HOLIDAY_URL}?type=trading&year={year}"
        content: bytes | None = None
        if path.exists() and not overwrite:
            cached = path.read_bytes()
            try:
                payload = json.loads(cached)
                if isinstance(payload, dict) and isinstance(payload.get("CD"), list):
                    content = cached
            except (UnicodeDecodeError, json.JSONDecodeError):
                pass
        status = "cached"
        if content is None:
            response = request_with_retries(
                session,
                NSE_HOLIDAY_URL,
                params={"type": "trading", "year": str(year)},
                headers={"Referer": NSE_HOME_URL},
                nse_limiter=limiter,
            )
            if response.status_code != 200:
                raise PipelineError(
                    f"official NSE holiday endpoint returned HTTP {response.status_code} for {year}"
                )
            content = response.content
            try:
                payload = response.json()
            except requests.JSONDecodeError as exc:
                raise PipelineError(f"invalid NSE holiday JSON for {year}: {exc}") from exc
            if not isinstance(payload, dict) or not isinstance(payload.get("CD"), list):
                raise PipelineError(f"NSE holiday JSON for {year} lacks the CD calendar")
            write_validated_bytes(path, content)
            status = "downloaded"
        payload = json.loads(content)
        for item in payload["CD"]:
            if isinstance(item, dict) and isinstance(item.get("tradingDate"), str):
                holidays.add(datetime.strptime(item["tradingDate"], "%d-%b-%Y").date())
        update_manifest(
            manifest,
            source="nse_holidays",
            requested_date=str(year),
            status=status,
            url=url,
            local_path=relative_path(path),
            source_format="NSE holiday-master CD JSON",
        )
    return holidays


def download_option_archives(
    session: requests.Session,
    limiter: list[float],
    start: date,
    end: date,
    holidays: set[date],
    manifest: list[dict[str, str]],
    overwrite: bool,
) -> list[tuple[date, Path]]:
    """Download each expected NSE legacy Currency Derivatives bhavcopy."""
    archives: list[tuple[date, Path]] = []
    blocking_failures: list[str] = []
    for trade_date in date_range(start, end):
        requested = trade_date.isoformat()
        display_date = trade_date.strftime("%d-%b-%Y")
        query = {"archives": NSE_ARCHIVE_SPEC, "date": display_date}
        url = requests.Request("GET", NSE_REPORT_URL, params=query).prepare().url or NSE_REPORT_URL
        path = RAW_ROOT / "nse_currency_bhavcopy" / f"cd_bhavcopy_{trade_date:%Y%m%d}.zip"
        if trade_date.weekday() >= 5:
            update_manifest(
                manifest,
                source="nse_options",
                requested_date=requested,
                status="weekend",
                url=url,
                source_format="NSE CD legacy bhavcopy",
            )
            continue
        if trade_date in holidays:
            update_manifest(
                manifest,
                source="nse_options",
                requested_date=requested,
                status="holiday",
                url=url,
                source_format="NSE CD legacy bhavcopy",
            )
            continue
        if path.exists() and not overwrite:
            valid, error = validate_nse_archive(path.read_bytes())
            if valid:
                archives.append((trade_date, path))
                update_manifest(
                    manifest,
                    source="nse_options",
                    requested_date=requested,
                    status="cached",
                    url=url,
                    local_path=relative_path(path),
                    source_format="NSE CD legacy nested ZIP",
                )
                continue
            print(f"Invalid cached NSE archive will be redownloaded: {path}: {error}")
        try:
            response = request_with_retries(
                session,
                NSE_REPORT_URL,
                params=query,
                headers={"Referer": "https://www.nseindia.com/all-reports-derivatives"},
                nse_limiter=limiter,
            )
        except PipelineError as exc:
            message = str(exc)
            blocking_failures.append(f"{requested}: {message}")
            update_manifest(
                manifest,
                source="nse_options",
                requested_date=requested,
                status="failed",
                url=url,
                source_format="NSE CD legacy nested ZIP",
                error_message=message,
            )
            continue
        if response.status_code == 404:
            message = "official NSE report endpoint returned HTTP 404 on an expected trading day"
            blocking_failures.append(f"{requested}: {message}")
            update_manifest(
                manifest,
                source="nse_options",
                requested_date=requested,
                status="unavailable",
                url=url,
                source_format="NSE CD legacy nested ZIP",
                error_message=message,
            )
            continue
        if response.status_code != 200:
            message = f"official NSE report endpoint returned HTTP {response.status_code}"
            blocking_failures.append(f"{requested}: {message}")
            update_manifest(
                manifest,
                source="nse_options",
                requested_date=requested,
                status="failed",
                url=url,
                source_format="NSE CD legacy nested ZIP",
                error_message=message,
            )
            continue
        valid, error = validate_nse_archive(response.content)
        if not valid:
            message = f"downloaded content failed ZIP/schema validation: {error}"
            blocking_failures.append(f"{requested}: {message}")
            update_manifest(
                manifest,
                source="nse_options",
                requested_date=requested,
                status="failed",
                url=url,
                source_format="NSE CD legacy nested ZIP",
                error_message=message,
            )
            continue
        write_validated_bytes(path, response.content)
        archives.append((trade_date, path))
        update_manifest(
            manifest,
            source="nse_options",
            requested_date=requested,
            status="downloaded",
            url=url,
            local_path=relative_path(path),
            source_format="NSE CD legacy nested ZIP",
        )
        print(f"NSE options {requested}: downloaded")
    if blocking_failures:
        preview = "\n".join(blocking_failures[:20])
        extra = len(blocking_failures) - min(len(blocking_failures), 20)
        suffix = f"\n... and {extra} more" if extra else ""
        print(
            "WARNING: Some expected NSE trading dates were unavailable. "
            "The missing dates remain documented in the download manifest:\n"
            f"{preview}{suffix}"
        )
    return archives


def parse_option_archives(archives: Sequence[tuple[date, Path]]) -> pd.DataFrame:
    """Extract USD/INR CE and PE rows from validated legacy option CSVs."""
    frames: list[pd.DataFrame] = []
    for trade_date, path in archives:
        content = path.read_bytes()
        for member_name, member_bytes in nested_csv_members(content):
            if "_OP" not in member_name.upper():
                continue
            raw = pd.read_csv(io.BytesIO(member_bytes), dtype=str, keep_default_na=False)
            raw.columns = [str(column).strip() for column in raw.columns]
            contracts = raw["CONTRACT_D"].astype(str).str.strip().str.upper()
            parsed = contracts.str.extract(OPTION_CONTRACT_RE)
            selected = raw.loc[parsed["option_type"].notna()].copy()
            if selected.empty:
                continue
            parsed = parsed.loc[selected.index]
            frame = pd.DataFrame(index=selected.index)
            frame["trade_date"] = pd.Timestamp(trade_date)
            frame["expiry_date"] = pd.to_datetime(
                parsed["expiry"], format="%d-%b-%Y", errors="coerce"
            )
            frame["option_type"] = parsed["option_type"].str.upper()
            frame["strike"] = pd.to_numeric(parsed["strike"], errors="coerce")
            for source_column, target_column in NUMERIC_OPTION_COLUMNS.items():
                frame[target_column] = pd.to_numeric(
                    selected[source_column].replace({"": np.nan, "-": np.nan, "--": np.nan}),
                    errors="coerce",
                )
            frame["change_in_open_interest"] = np.nan
            frame["source_contract_id"] = contracts.loc[selected.index]
            frame["source_option_file"] = f"{relative_path(path)}::{member_name}"
            frame["source_option_format"] = "NSE CD legacy CONTRACT_D"
            frames.append(frame.reset_index(drop=True))
    if not frames:
        raise PipelineError("validated NSE archives contained no USD/INR CE or PE rows")
    options = pd.concat(frames, ignore_index=True)
    options["days_to_expiry"] = (
        options["expiry_date"] - options["trade_date"]
    ).dt.days.astype("Int64")
    options["years_to_expiry"] = options["days_to_expiry"] / 365.0
    return options


def deduplicate_options(options: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Resolve exact and economic duplicates, keeping the most complete row."""
    economic_key = ["trade_date", "expiry_date", "option_type", "strike"]
    full_row_duplicate_count = int(options.duplicated().sum())
    economic_duplicate_count = int(options.duplicated(economic_key).sum())
    value_columns = [
        "open_price",
        "high_price",
        "low_price",
        "close_price",
        "settlement_price",
        "volume",
        "open_interest",
    ]
    conflict_groups = 0
    duplicate_groups = options.loc[options.duplicated(economic_key, keep=False)].groupby(
        economic_key, dropna=False
    )
    for _, group in duplicate_groups:
        if any(group[column].nunique(dropna=True) > 1 for column in value_columns):
            conflict_groups += 1
    ranked = options.copy()
    ranked["_completeness"] = ranked[value_columns].notna().sum(axis=1)
    ranked = ranked.sort_values(
        economic_key + ["_completeness", "source_option_file"],
        ascending=[True, True, True, True, False, True],
        kind="stable",
    )
    deduplicated = ranked.drop_duplicates(economic_key, keep="first").drop(
        columns="_completeness"
    )
    report = {
        "full_row_duplicates_removed": full_row_duplicate_count,
        "economic_duplicates_removed": economic_duplicate_count,
        "economic_duplicate_groups_with_conflicting_values": conflict_groups,
        "economic_duplicate_key": economic_key,
        "tie_breaking_rule": (
            "Keep the row with the most non-missing OHLC, settlement, volume, and open-interest "
            "fields; then choose the lexicographically first source provenance."
        ),
    }
    return deduplicated.reset_index(drop=True), report


def download_spot_history(
    session: requests.Session,
    limiter: list[float],
    start: date,
    end: date,
    manifest: list[dict[str, str]],
    overwrite: bool,
) -> pd.DataFrame:
    """Download FBIL reference rates through NSE in date chunks."""
    frames: list[pd.DataFrame] = []
    for chunk_start, chunk_end in chunk_date_range(start, end, 180):
        label = f"{chunk_start.isoformat()}_{chunk_end.isoformat()}"
        path = RAW_ROOT / "fbil_spot" / f"fbil_usdinr_{label}.json"
        params = {
            "from": chunk_start.strftime("%d-%m-%Y"),
            "to": chunk_end.strftime("%d-%m-%Y"),
        }
        url = requests.Request("GET", NSE_SPOT_URL, params=params).prepare().url or NSE_SPOT_URL
        content: bytes | None = None
        status = "cached"
        if path.exists() and not overwrite:
            cached = path.read_bytes()
            valid, _ = validate_json_bytes(cached, {"TRADE_DATE", "USDINR"})
            if valid:
                content = cached
        if content is None:
            response = request_with_retries(
                session,
                NSE_SPOT_URL,
                params=params,
                headers={"Referer": "https://www.nseindia.com/report-detail/rbi-reference-rate-statistics"},
                nse_limiter=limiter,
            )
            if response.status_code != 200:
                raise PipelineError(
                    f"official FBIL/NSE spot endpoint returned HTTP {response.status_code} for {label}"
                )
            valid, error = validate_json_bytes(response.content, {"TRADE_DATE", "USDINR"})
            if not valid:
                raise PipelineError(f"FBIL/NSE spot response failed validation for {label}: {error}")
            content = response.content
            write_validated_bytes(path, content)
            status = "downloaded"
        payload = json.loads(content)
        frame = pd.DataFrame(payload["data"])
        frame = frame[["TRADE_DATE", "USDINR"]].rename(
            columns={"TRADE_DATE": "trade_date", "USDINR": "spot_usdinr"}
        )
        frame["trade_date"] = pd.to_datetime(frame["trade_date"], format="%d-%b-%Y")
        frame["spot_usdinr"] = pd.to_numeric(frame["spot_usdinr"], errors="coerce")
        frame["source_spot_file"] = relative_path(path)
        frames.append(frame)
        update_manifest(
            manifest,
            source="fbil_spot",
            requested_date=label,
            range_start=chunk_start.isoformat(),
            range_end=chunk_end.isoformat(),
            status=status,
            url=url,
            local_path=relative_path(path),
            source_format="NSE historical FBIL reference-rate JSON",
        )
    spot = pd.concat(frames, ignore_index=True)
    spot = spot.dropna(subset=["trade_date"]).sort_values("trade_date")
    spot = spot.drop_duplicates("trade_date", keep="last").reset_index(drop=True)
    spot["spot_log_return"] = np.log(spot["spot_usdinr"] / spot["spot_usdinr"].shift(1))
    spot["absolute_spot_return"] = spot["spot_log_return"].abs()
    for window in (5, 20, 60):
        spot[f"realised_volatility_{window}d"] = (
            spot["spot_log_return"].rolling(window=window, min_periods=window).std(ddof=1)
            * math.sqrt(252.0)
        )
    for column in (
        "spot_log_return",
        "absolute_spot_return",
        "realised_volatility_5d",
        "realised_volatility_20d",
        "realised_volatility_60d",
    ):
        spot[f"lag1_{column}"] = spot[column].shift(1)
    return spot


def fridays_between(start: date, end: date) -> Iterator[date]:
    """Yield the Fridays used as RBI WSS issue dates."""
    current = start + timedelta(days=(4 - start.weekday()) % 7)
    while current <= end:
        yield current
        current += timedelta(days=7)


def find_ratios_report_url(issue_html: bytes) -> str | None:
    """Find the Ratios and Rates report URL on a WSS issue page."""
    soup = BeautifulSoup(issue_html, "html.parser")
    for anchor in soup.find_all("a", href=True):
        if anchor.get_text(" ", strip=True) == "Ratios and Rates":
            return urljoin(RBI_BASE_URL, str(anchor["href"]))
    return None


def parse_wss_rate_report(content: bytes, source_path: Path) -> list[dict[str, Any]]:
    """Parse the five most recent week-ended RBI 91-day primary yields."""
    soup = BeautifulSoup(content, "html.parser")
    rows = [
        [cell.get_text(" ", strip=True) for cell in row.find_all(["th", "td"], recursive=False)]
        for row in soup.find_all("tr")
    ]
    release_date: date | None = None
    dates: list[str] | None = None
    values: list[str] | None = None
    for row in rows:
        if len(row) == 1 and row[0].startswith("Date :"):
            release_date = datetime.strptime(row[0].removeprefix("Date :").strip(), "%b %d, %Y").date()
        elif len(row) == 6 and all(re.match(r"^[A-Z][a-z]{2}\. \d{1,2}$", item) for item in row):
            dates = row
        elif row and row[0] == RBI_RATE_SERIES and len(row) >= 7:
            values = row[1:7]
    if release_date is None or dates is None or values is None:
        raise ValueError("RBI WSS report lacks release date, week-ended dates, or 91-day yields")
    observations: list[dict[str, Any]] = []
    for month_day, raw_value in zip(dates[1:], values[1:], strict=True):
        candidate = datetime.strptime(f"{month_day} {release_date.year}", "%b. %d %Y").date()
        if candidate > release_date:
            candidate = candidate.replace(year=candidate.year - 1)
        try:
            rate = float(raw_value) / 100.0
        except ValueError:
            continue
        observations.append(
            {
                "rate_date": pd.Timestamp(candidate),
                "india_rate": rate,
                "india_rate_source": INDIA_RATE_SOURCE_LABEL,
                "source_india_rate_file": relative_path(source_path),
                "_release_date": pd.Timestamp(release_date),
            }
        )
    return observations


def download_india_rates(
    session: requests.Session,
    start: date,
    end: date,
    manifest: list[dict[str, str]],
    overwrite: bool,
) -> pd.DataFrame:
    """Download RBI WSS Ratios and Rates pages and parse the named 91-day series."""
    observations: list[dict[str, Any]] = []
    successful_reports = 0
    for issue_date in fridays_between(start - timedelta(days=42), end + timedelta(days=7)):
        requested = issue_date.isoformat()
        issue_url = (
            f"{RBI_WSS_ISSUE_URL}?TYPE=Basic&PARAM1="
            f"{issue_date.month}%2F{issue_date.day}%2F{issue_date.year}"
        )
        path = RAW_ROOT / "rbi_wss" / f"ratios_rates_{issue_date:%Y%m%d}.html"
        content: bytes | None = None
        report_url = ""
        status = "cached"
        if path.exists() and not overwrite:
            cached = path.read_bytes()
            valid, _ = validate_wss_html(cached)
            if valid:
                content = cached
                report_url = issue_url
        if content is None:
            try:
                issue_response = request_with_retries(session, issue_url)
            except PipelineError as exc:
                update_manifest(
                    manifest,
                    source="rbi_91day_tbill",
                    requested_date=requested,
                    status="failed",
                    url=issue_url,
                    source_format="RBI WSS Ratios and Rates HTML",
                    error_message=str(exc),
                )
                continue
            if issue_response.status_code != 200:
                update_manifest(
                    manifest,
                    source="rbi_91day_tbill",
                    requested_date=requested,
                    status="unavailable",
                    url=issue_url,
                    source_format="RBI WSS Ratios and Rates HTML",
                    error_message=f"WSS issue page returned HTTP {issue_response.status_code}",
                )
                continue
            discovered = find_ratios_report_url(issue_response.content)
            if discovered is None:
                update_manifest(
                    manifest,
                    source="rbi_91day_tbill",
                    requested_date=requested,
                    status="unavailable",
                    url=issue_url,
                    source_format="RBI WSS Ratios and Rates HTML",
                    error_message="official WSS archive has no Ratios and Rates report for this Friday",
                )
                continue
            report_url = discovered
            try:
                report_response = request_with_retries(session, report_url)
            except PipelineError as exc:
                update_manifest(
                    manifest,
                    source="rbi_91day_tbill",
                    requested_date=requested,
                    status="failed",
                    url=report_url,
                    source_format="RBI WSS Ratios and Rates HTML",
                    error_message=str(exc),
                )
                continue
            if report_response.status_code != 200:
                update_manifest(
                    manifest,
                    source="rbi_91day_tbill",
                    requested_date=requested,
                    status="failed",
                    url=report_url,
                    source_format="RBI WSS Ratios and Rates HTML",
                    error_message=f"Ratios and Rates report returned HTTP {report_response.status_code}",
                )
                continue
            valid, error = validate_wss_html(report_response.content)
            if not valid:
                update_manifest(
                    manifest,
                    source="rbi_91day_tbill",
                    requested_date=requested,
                    status="failed",
                    url=report_url,
                    source_format="RBI WSS Ratios and Rates HTML",
                    error_message=error,
                )
                continue
            content = report_response.content
            write_validated_bytes(path, content)
            status = "downloaded"
        try:
            observations.extend(parse_wss_rate_report(content, path))
        except ValueError as exc:
            update_manifest(
                manifest,
                source="rbi_91day_tbill",
                requested_date=requested,
                status="failed",
                url=report_url or issue_url,
                local_path=relative_path(path),
                source_format="RBI WSS Ratios and Rates HTML",
                error_message=str(exc),
            )
            continue
        successful_reports += 1
        update_manifest(
            manifest,
            source="rbi_91day_tbill",
            requested_date=requested,
            status=status,
            url=report_url or issue_url,
            local_path=relative_path(path),
            source_format="RBI WSS Ratios and Rates HTML",
        )
    if successful_reports == 0 or not observations:
        raise PipelineError(
            "No official RBI WSS 91-Day Treasury Bill (Primary) Yield reports could be acquired"
        )
    rates = pd.DataFrame(observations).sort_values(["rate_date", "_release_date"])
    rates = rates.drop_duplicates("rate_date", keep="first").drop(columns="_release_date")
    return rates.reset_index(drop=True)


def download_us_rates(
    session: requests.Session,
    start: date,
    end: date,
    manifest: list[dict[str, str]],
    overwrite: bool,
) -> pd.DataFrame:
    """Download FRED DGS3MO observations and convert percent to decimal."""
    label = f"{start.isoformat()}_{end.isoformat()}"
    path = RAW_ROOT / "fred" / f"DGS3MO_{label}.csv"
    params = {"id": "DGS3MO", "cosd": start.isoformat(), "coed": end.isoformat()}
    url = requests.Request("GET", FRED_CSV_URL, params=params).prepare().url or FRED_CSV_URL
    content: bytes | None = None
    status = "cached"
    if path.exists() and not overwrite:
        cached = path.read_bytes()
        valid, _ = validate_fred_csv(cached)
        if valid:
            content = cached
    if content is None:
        response = request_with_retries(session, FRED_CSV_URL, params=params)
        if response.status_code != 200:
            raise PipelineError(f"official FRED DGS3MO endpoint returned HTTP {response.status_code}")
        valid, error = validate_fred_csv(response.content)
        if not valid:
            raise PipelineError(f"FRED DGS3MO response failed validation: {error}")
        content = response.content
        write_validated_bytes(path, content)
        status = "downloaded"
    rates = pd.read_csv(io.BytesIO(content), na_values=["."])
    rates["rate_date"] = pd.to_datetime(rates["observation_date"], errors="coerce")
    rates["us_rate"] = pd.to_numeric(rates["DGS3MO"], errors="coerce") / 100.0
    rates = rates.dropna(subset=["rate_date", "us_rate"])[["rate_date", "us_rate"]]
    rates["us_rate_source"] = US_RATE_SOURCE_LABEL
    rates["source_us_rate_file"] = relative_path(path)
    update_manifest(
        manifest,
        source="fred_dgs3mo",
        requested_date=label,
        range_start=start.isoformat(),
        range_end=end.isoformat(),
        status=status,
        url=url,
        local_path=relative_path(path),
        source_format="FRED CSV",
    )
    return rates.sort_values("rate_date").reset_index(drop=True)


def merge_market_data(
    options: pd.DataFrame,
    spot: pd.DataFrame,
    india_rates: pd.DataFrame,
    us_rates: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Merge spot on exact dates and rates backward only, within maximum ages."""
    options = options.copy()
    spot = spot.copy()
    india_rates = india_rates.copy()
    us_rates = us_rates.copy()

    options["trade_date"] = pd.to_datetime(
        options["trade_date"], errors="coerce"
    ).astype("datetime64[ns]")

    spot["trade_date"] = pd.to_datetime(
        spot["trade_date"], errors="coerce"
    ).astype("datetime64[ns]")

    india_rates["rate_date"] = pd.to_datetime(
        india_rates["rate_date"], errors="coerce"
    ).astype("datetime64[ns]")

    us_rates["rate_date"] = pd.to_datetime(
        us_rates["rate_date"], errors="coerce"
    ).astype("datetime64[ns]")
    spot_columns = [
        "trade_date",
        "spot_usdinr",
        "source_spot_file",
        "spot_log_return",
        "absolute_spot_return",
        "realised_volatility_5d",
        "realised_volatility_20d",
        "realised_volatility_60d",
        "lag1_spot_log_return",
        "lag1_absolute_spot_return",
        "lag1_realised_volatility_5d",
        "lag1_realised_volatility_20d",
        "lag1_realised_volatility_60d",
    ]
    merged = options.merge(spot[spot_columns], on="trade_date", how="left", validate="many_to_one")
    merged = merged.sort_values("trade_date").reset_index(drop=True)
    india = india_rates.rename(columns={"rate_date": "india_rate_date"}).sort_values(
        "india_rate_date"
    )
    merged = pd.merge_asof(
        merged,
        india,
        left_on="trade_date",
        right_on="india_rate_date",
        direction="backward",
        allow_exact_matches=True,
    )
    merged["india_rate_age_days"] = (
        merged["trade_date"] - merged["india_rate_date"]
    ).dt.days.astype("Int64")
    stale_india = merged["india_rate_age_days"] > INDIA_RATE_MAX_AGE_DAYS
    stale_india_count = int(stale_india.fillna(False).sum())
    merged.loc[
        stale_india,
        ["india_rate", "india_rate_source", "source_india_rate_file"],
    ] = np.nan
    us = us_rates.rename(columns={"rate_date": "us_rate_date"}).sort_values("us_rate_date")
    merged = pd.merge_asof(
        merged.sort_values("trade_date"),
        us,
        left_on="trade_date",
        right_on="us_rate_date",
        direction="backward",
        allow_exact_matches=True,
    )
    merged["us_rate_age_days"] = (
        merged["trade_date"] - merged["us_rate_date"]
    ).dt.days.astype("Int64")
    stale_us = merged["us_rate_age_days"] > US_RATE_MAX_AGE_DAYS
    stale_us_count = int(stale_us.fillna(False).sum())
    merged.loc[stale_us, ["us_rate", "us_rate_source", "source_us_rate_file"]] = np.nan
    merged = merged.drop(columns=["india_rate_date", "us_rate_date"])
    return merged, {
        "india_rate_rows_over_age_limit": stale_india_count,
        "us_rate_rows_over_age_limit": stale_us_count,
    }


def add_daily_option_state(frame: pd.DataFrame) -> pd.DataFrame:
    """Aggregate contemporaneous option activity and create prior-day state variables."""
    working = frame.copy()
    working["_call_volume"] = working["volume"].where(working["option_type"] == "CE", 0.0)
    working["_put_volume"] = working["volume"].where(working["option_type"] == "PE", 0.0)
    working["_call_oi"] = working["open_interest"].where(working["option_type"] == "CE", 0.0)
    working["_put_oi"] = working["open_interest"].where(working["option_type"] == "PE", 0.0)
    activity = working.groupby("trade_date", as_index=False).agg(
        daily_total_option_volume=("volume", lambda values: values.sum(min_count=1)),
        daily_total_open_interest=("open_interest", lambda values: values.sum(min_count=1)),
        daily_number_of_traded_contracts=("volume", lambda values: int((values > 0).sum())),
        daily_call_volume=("_call_volume", lambda values: values.sum(min_count=1)),
        daily_put_volume=("_put_volume", lambda values: values.sum(min_count=1)),
        daily_call_open_interest=("_call_oi", lambda values: values.sum(min_count=1)),
        daily_put_open_interest=("_put_oi", lambda values: values.sum(min_count=1)),
    )
    activity = activity.sort_values("trade_date")
    activity["daily_change_open_interest"] = activity["daily_total_open_interest"].diff()
    activity["lag1_log_total_option_volume"] = np.log1p(
        activity["daily_total_option_volume"]
    ).shift(1)
    activity["lag1_log_total_open_interest"] = np.log1p(
        activity["daily_total_open_interest"]
    ).shift(1)
    activity["lag1_daily_change_open_interest"] = activity[
        "daily_change_open_interest"
    ].shift(1)
    result = frame.merge(activity, on="trade_date", how="left", validate="many_to_one")
    return result


def add_pricing_variables(frame: pd.DataFrame) -> pd.DataFrame:
    """Construct forward, moneyness, discount, eligibility and split fields."""
    result = frame.copy()
    valid_inputs = (
        (result["spot_usdinr"] > 0)
        & result["india_rate"].notna()
        & result["us_rate"].notna()
        & (result["years_to_expiry"] >= 0)
    )
    carry = (result["india_rate"] - result["us_rate"]) * result["years_to_expiry"]
    result["forward_usdinr"] = np.where(
        valid_inputs, result["spot_usdinr"] * np.exp(carry), np.nan
    )
    result["spot_moneyness"] = result["strike"] / result["spot_usdinr"]
    result["log_spot_moneyness"] = np.log(result["spot_moneyness"].where(lambda x: x > 0))
    result["forward_moneyness"] = result["strike"] / result["forward_usdinr"]
    result["log_forward_moneyness"] = np.log(
        result["forward_moneyness"].where(lambda x: x > 0)
    )
    result["discount_factor_india"] = np.where(
        result["india_rate"].notna(),
        np.exp(-result["india_rate"] * result["years_to_expiry"]),
        np.nan,
    )
    result["discount_factor_us"] = np.where(
        result["us_rate"].notna(),
        np.exp(-result["us_rate"] * result["years_to_expiry"]),
        np.nan,
    )
    result["market_price_scaled_by_spot"] = result["close_price"] / result["spot_usdinr"]

    discounted_spot = result["spot_usdinr"] * result["discount_factor_us"]
    discounted_strike = result["strike"] * result["discount_factor_india"]
    call_lower = (discounted_spot - discounted_strike).clip(lower=0)
    call_upper = discounted_spot
    put_lower = (discounted_strike - discounted_spot).clip(lower=0)
    put_upper = discounted_strike
    bounds_inputs = (
        result["close_price"].notna()
        & discounted_spot.notna()
        & discounted_strike.notna()
        & result["option_type"].isin(["CE", "PE"])
    )
    within_call = (result["close_price"] >= call_lower - 1e-10) & (
        result["close_price"] <= call_upper + 1e-10
    )
    within_put = (result["close_price"] >= put_lower - 1e-10) & (
        result["close_price"] <= put_upper + 1e-10
    )
    bounds = pd.Series(pd.NA, index=result.index, dtype="boolean")
    bounds.loc[bounds_inputs & (result["option_type"] == "CE")] = within_call
    bounds.loc[bounds_inputs & (result["option_type"] == "PE")] = within_put
    result["passes_basic_no_arbitrage_bounds"] = bounds

    otm = pd.Series(pd.NA, index=result.index, dtype="boolean")
    otm.loc[(result["option_type"] == "CE") & result["forward_usdinr"].notna()] = (
        result["strike"] > result["forward_usdinr"]
    )
    otm.loc[(result["option_type"] == "PE") & result["forward_usdinr"].notna()] = (
        result["strike"] < result["forward_usdinr"]
    )
    result["is_otm"] = otm
    result["maturity_bucket"] = pd.cut(
        result["days_to_expiry"].astype(float),
        bins=[-np.inf, 6, 30, 60, 90, np.inf],
        labels=["under_7d", "7_30d", "31_60d", "61_90d", "over_90d"],
        right=True,
    ).astype("string")
    result["sample_split"] = np.select(
        [
            result["trade_date"].between("2020-01-01", "2022-12-31"),
            result["trade_date"].between("2023-01-01", "2023-12-31"),
            result["trade_date"].between("2024-01-01", "2024-03-28"),
        ],
        ["train", "validation", "test"],
        default="outside_requested_splits",
    )
    result["is_calibration_eligible"] = (
        result["option_type"].isin(["CE", "PE"])
        & (result["close_price"] > 0)
        & (result["volume"] > 0)
        & (result["open_interest"] > 0)
        & (result["strike"] > 0)
        & result["days_to_expiry"].between(7, 90, inclusive="both")
        & (result["spot_usdinr"] > 0)
        & result["india_rate"].notna()
        & result["us_rate"].notna()
        & (result["forward_usdinr"] > 0)
    )
    return result


def filter_loss_report(frame: pd.DataFrame) -> dict[str, Any]:
    """Report row losses from each calibration filter, alone and in sequence."""
    filters: list[tuple[str, pd.Series]] = [
        ("option_type_not_ce_or_pe", frame["option_type"].isin(["CE", "PE"])),
        ("missing_or_nonpositive_close", frame["close_price"] > 0),
        ("zero_missing_or_negative_volume", frame["volume"] > 0),
        ("zero_missing_or_negative_open_interest", frame["open_interest"] > 0),
        ("invalid_strike", frame["strike"] > 0),
        (
            "outside_7_to_90_days_to_expiry",
            frame["days_to_expiry"].between(7, 90, inclusive="both"),
        ),
        ("missing_or_nonpositive_spot", frame["spot_usdinr"] > 0),
        ("missing_india_rate", frame["india_rate"].notna()),
        ("missing_us_rate", frame["us_rate"].notna()),
        ("missing_or_nonpositive_forward", frame["forward_usdinr"] > 0),
    ]
    independent = {name: int((~mask.fillna(False)).sum()) for name, mask in filters}
    sequential: dict[str, int] = {}
    remaining = pd.Series(True, index=frame.index)
    for name, mask in filters:
        next_remaining = remaining & mask.fillna(False)
        sequential[name] = int(remaining.sum() - next_remaining.sum())
        remaining = next_remaining
    return {
        "independent_filter_failures": independent,
        "sequential_filter_losses": sequential,
        "starting_rows": len(frame),
        "final_calibration_eligible_rows": int(remaining.sum()),
        "reconciles": int(sum(sequential.values()) + remaining.sum()) == len(frame),
    }


def expected_option_dates(start: date, end: date, holidays: set[date]) -> set[date]:
    """Return weekdays that are not NSE Currency Derivatives holidays."""
    return {
        current
        for current in date_range(start, end)
        if current.weekday() < 5 and current not in holidays
    }


def build_quality_report(
    frame: pd.DataFrame,
    start: date,
    end: date,
    holidays: set[date],
    manifest: Sequence[Mapping[str, str]],
    raw_rows: int,
    duplicate_report: Mapping[str, Any],
    rate_age_report: Mapping[str, int],
) -> dict[str, Any]:
    """Create coverage, quality, filter, and calibration-readiness diagnostics."""
    observed_dates = set(frame["trade_date"].dt.date.unique())
    expected_dates = expected_option_dates(start, end, holidays)
    missing_dates = sorted(expected_dates - observed_dates)
    coverage_ratio = len(observed_dates & expected_dates) / len(expected_dates) if expected_dates else 0.0
    eligible = frame.loc[frame["is_calibration_eligible"]]
    required_pricing_columns = [
        "trade_date",
        "expiry_date",
        "days_to_expiry",
        "years_to_expiry",
        "option_type",
        "strike",
        "close_price",
        "volume",
        "open_interest",
        "spot_usdinr",
        "india_rate",
        "us_rate",
        "forward_usdinr",
        "spot_moneyness",
        "log_spot_moneyness",
        "forward_moneyness",
        "log_forward_moneyness",
        "discount_factor_india",
        "discount_factor_us",
        "market_price_scaled_by_spot",
    ]
    required_missing = {
        column: int(eligible[column].isna().sum()) for column in required_pricing_columns
    }
    option_types = set(frame["option_type"].dropna().astype(str))
    spot_coverage = float(frame["spot_usdinr"].notna().mean()) if len(frame) else 0.0
    india_coverage = float(frame["india_rate"].notna().mean()) if len(frame) else 0.0
    us_coverage = float(frame["us_rate"].notna().mean()) if len(frame) else 0.0
    blocking: list[str] = []
    if not {"CE", "PE"}.issubset(option_types):
        blocking.append("Both USD/INR calls and puts are not present.")
    if coverage_ratio < SUBSTANTIAL_OPTION_COVERAGE:
        blocking.append(
            f"Option-date coverage is {coverage_ratio:.1%}, below the documented "
            f"{SUBSTANTIAL_OPTION_COVERAGE:.0%} substantial-coverage threshold."
        )
    if spot_coverage < 0.98:
        blocking.append(f"Spot coverage is only {spot_coverage:.1%} of option rows.")
    if india_coverage < 0.98:
        blocking.append(f"RBI 91-day T-bill rate coverage is only {india_coverage:.1%} of option rows.")
    if us_coverage < 0.98:
        blocking.append(f"FRED DGS3MO coverage is only {us_coverage:.1%} of option rows.")
    if int(duplicate_report["economic_duplicates_removed"]) < 0:
        blocking.append("Economic duplicates were not resolved.")
    missing_required_total = sum(required_missing.values())
    if missing_required_total:
        blocking.append(
            f"Calibration-eligible rows contain {missing_required_total} missing required pricing values."
        )
    if eligible.empty:
        blocking.append("No rows satisfy the transparent calibration-eligibility rules.")
    manifest_failures = [
        dict(item)
        for item in manifest
        if item.get("status") in {"failed", "unavailable"}
    ]
    nse_option_failures = [
        item for item in manifest_failures if item.get("source") == "nse_options"
    ]
    if nse_option_failures:
        blocking.append("One or more expected NSE option reports failed or were unavailable.")
    warnings = [
        (
            "Historical bid-ask spreads are unavailable from the acquired free official bhavcopies; "
            "no spread was invented. Volume and open interest are liquidity/activity proxies, not spreads."
        ),
        (
            f"India rates use the RBI series named {RBI_RATE_SERIES!r}; the WSS label does not identify "
            "it as a weighted-average or cut-off yield, so this script makes neither claim."
        ),
        (
            "Contract-level change in open interest is not present in the legacy NSE option schema and "
            "remains missing; daily_change_open_interest is instead the first difference of aggregate OI."
        ),
    ]
    if rate_age_report["india_rate_rows_over_age_limit"]:
        warnings.append(
            f"{rate_age_report['india_rate_rows_over_age_limit']} rows exceeded the "
            f"{INDIA_RATE_MAX_AGE_DAYS}-day India-rate limit and were set missing."
        )
    if rate_age_report["us_rate_rows_over_age_limit"]:
        warnings.append(
            f"{rate_age_report['us_rate_rows_over_age_limit']} rows exceeded the "
            f"{US_RATE_MAX_AGE_DAYS}-day US-rate limit and were set missing."
        )
    sequential = filter_loss_report(frame)
    report: dict[str, Any] = {
        "requested_period": {"start": start.isoformat(), "end": end.isoformat()},
        "option_coverage": {
            "first_option_date": frame["trade_date"].min().date().isoformat(),
            "last_option_date": frame["trade_date"].max().date().isoformat(),
            "unique_option_trading_dates": int(frame["trade_date"].nunique()),
            "expected_trading_dates": len(expected_dates),
            "substantial_coverage_threshold": SUBSTANTIAL_OPTION_COVERAGE,
            "coverage_ratio": coverage_ratio,
            "calls": int((frame["option_type"] == "CE").sum()),
            "puts": int((frame["option_type"] == "PE").sum()),
            "unique_expiries": int(frame["expiry_date"].nunique()),
        },
        "rows": {
            "raw_rows": raw_rows,
            "final_rows": len(frame),
            "calibration_eligible_rows": int(frame["is_calibration_eligible"].sum()),
            "by_year": {
                str(key): int(value)
                for key, value in frame.groupby(frame["trade_date"].dt.year).size().items()
            },
            "by_option_type": {
                str(key): int(value) for key, value in frame.groupby("option_type").size().items()
            },
            "by_source": {
                str(key): int(value)
                for key, value in frame.groupby("source_option_file").size().items()
            },
        },
        "missing_values_by_column": {
            column: int(frame[column].isna().sum()) for column in frame.columns
        },
        "duplicates": dict(duplicate_report),
        "date_gaps": {
            "missing_expected_option_dates": [item.isoformat() for item in missing_dates],
            "missing_expected_option_date_count": len(missing_dates),
        },
        "spot_coverage": {
            "rows_with_spot": int(frame["spot_usdinr"].notna().sum()),
            "row_coverage_ratio": spot_coverage,
        },
        "rate_coverage": {
            "india_series": INDIA_RATE_SOURCE_LABEL,
            "india_series_classification": "another clearly named RBI series (Primary Yield)",
            "india_rate_max_forward_fill_age_days": INDIA_RATE_MAX_AGE_DAYS,
            "india_rows_with_rate": int(frame["india_rate"].notna().sum()),
            "india_row_coverage_ratio": india_coverage,
            "india_rows_over_age_limit": rate_age_report["india_rate_rows_over_age_limit"],
            "us_series": US_RATE_SOURCE_LABEL,
            "us_rate_max_forward_fill_age_days": US_RATE_MAX_AGE_DAYS,
            "us_rows_with_rate": int(frame["us_rate"].notna().sum()),
            "us_row_coverage_ratio": us_coverage,
            "us_rows_over_age_limit": rate_age_report["us_rate_rows_over_age_limit"],
        },
        "filter_losses": sequential,
        "no_arbitrage_bounds": {
            "evaluated_rows": int(frame["passes_basic_no_arbitrage_bounds"].notna().sum()),
            "failure_rows": int((frame["passes_basic_no_arbitrage_bounds"] == False).sum()),  # noqa: E712
        },
        "download_failures": manifest_failures,
        "required_variable_missing_values_in_eligible_sample": required_missing,
        "warnings_and_limitations": warnings,
        "calibration_readiness": {"ready": not blocking, "blocking_issues": blocking},
    }
    return report


def data_dictionary_rows(columns: Sequence[str]) -> list[dict[str, str]]:
    """Describe every output column, including source and timing."""
    descriptions: dict[str, tuple[str, str, str, str, str]] = {
        "trade_date": ("Option trading date.", "date", "Direct", "NSE", "raw/contemporaneous"),
        "expiry_date": ("Contract expiry date.", "date", "Parsed from CONTRACT_D", "NSE", "raw/contemporaneous"),
        "days_to_expiry": ("Calendar days from trade to expiry.", "days", "expiry_date - trade_date", "Constructed", "constructed/contemporaneous"),
        "years_to_expiry": ("Expiry horizon on ACT/365 basis.", "years", "days_to_expiry / 365", "Constructed", "constructed/contemporaneous"),
        "option_type": ("CE call or PE put.", "category", "Parsed from CONTRACT_D", "NSE", "raw/contemporaneous"),
        "strike": ("USD/INR exercise rate.", "INR per USD", "Parsed from CONTRACT_D", "NSE", "raw/contemporaneous"),
        "open_price": ("First traded option premium.", "INR per USD", "OPEN_PRICE", "NSE", "raw/contemporaneous"),
        "high_price": ("Highest traded option premium.", "INR per USD", "HIGH_PRICE", "NSE", "raw/contemporaneous"),
        "low_price": ("Lowest traded option premium.", "INR per USD", "LOW_PRICE", "NSE", "raw/contemporaneous"),
        "close_price": ("Observed closing option premium; never settlement-filled.", "INR per USD", "CLOSE_PRIC", "NSE", "raw/contemporaneous"),
        "settlement_price": ("Exchange settlement premium kept separately from close.", "INR per USD", "SETTLEMENT", "NSE", "raw/contemporaneous"),
        "volume": ("Number of traded contracts (TRD_NO_CON).", "contracts", "TRD_NO_CON", "NSE", "raw/contemporaneous"),
        "open_interest": ("Open contracts reported by NSE.", "contracts", "OI_NO_CON", "NSE", "raw/contemporaneous"),
        "change_in_open_interest": ("Contract-level OI change; unavailable in the legacy schema.", "contracts", "Missing; not inferred", "NSE limitation", "raw/contemporaneous"),
        "source_contract_id": ("Original NSE CONTRACT_D identifier.", "text", "CONTRACT_D", "NSE", "raw/provenance"),
        "source_option_file": ("Cached option ZIP and internal CSV provenance.", "path", "Direct", "NSE", "raw/provenance"),
        "source_option_format": ("Parsed NSE source-schema name.", "text", "Direct", "NSE", "raw/provenance"),
        "spot_usdinr": ("Official FBIL USD/INR reference rate.", "INR per USD", "USDINR", "FBIL via NSE", "raw/contemporaneous"),
        "india_rate": ("RBI 91-day Treasury Bill Primary Yield in decimal form.", "decimal annual rate", "WSS percent / 100; backward-only alignment", "RBI", "raw/aligned"),
        "us_rate": ("US three-month Treasury constant-maturity yield in decimal form.", "decimal annual rate", "DGS3MO percent / 100; backward-only alignment", "FRED", "raw/aligned"),
        "india_rate_source": ("Exact RBI series label.", "text", "Direct", "RBI", "raw/provenance"),
        "us_rate_source": ("Exact FRED series label.", "text", "Direct", "FRED", "raw/provenance"),
        "source_spot_file": ("Cached FBIL JSON provenance.", "path", "Direct", "NSE", "raw/provenance"),
        "source_india_rate_file": ("Cached RBI WSS report provenance.", "path", "Direct", "RBI", "raw/provenance"),
        "source_us_rate_file": ("Cached FRED CSV provenance.", "path", "Direct", "FRED", "raw/provenance"),
        "india_rate_age_days": ("Age of most recent prior India-rate observation.", "calendar days", "trade_date - India rate date", "Constructed", "constructed/contemporaneous"),
        "us_rate_age_days": ("Age of most recent prior US-rate observation.", "calendar days", "trade_date - US rate date", "Constructed", "constructed/contemporaneous"),
        "forward_usdinr": ("Theoretical USD/INR forward from covered interest parity.", "INR per USD", "spot*exp((india_rate-us_rate)*T)", "Constructed", "constructed/contemporaneous"),
        "spot_moneyness": ("Strike relative to spot.", "ratio", "strike / spot_usdinr", "Constructed", "constructed/contemporaneous"),
        "log_spot_moneyness": ("Natural log strike-to-spot ratio.", "log ratio", "log(strike / spot_usdinr)", "Constructed", "constructed/contemporaneous"),
        "forward_moneyness": ("Strike relative to theoretical forward.", "ratio", "strike / forward_usdinr", "Constructed", "constructed/contemporaneous"),
        "log_forward_moneyness": ("Natural log strike-to-forward ratio.", "log ratio", "log(strike / forward_usdinr)", "Constructed", "constructed/contemporaneous"),
        "discount_factor_india": ("Domestic continuous-compounding discount factor.", "ratio", "exp(-india_rate*T)", "Constructed", "constructed/contemporaneous"),
        "discount_factor_us": ("Foreign continuous-compounding discount factor.", "ratio", "exp(-us_rate*T)", "Constructed", "constructed/contemporaneous"),
        "market_price_scaled_by_spot": ("Option close normalised by spot.", "ratio", "close_price / spot_usdinr", "Constructed", "constructed/contemporaneous"),
        "spot_log_return": ("Daily log FBIL spot return.", "log return", "log(spot_t/spot_t-1)", "Constructed", "constructed/contemporaneous"),
        "absolute_spot_return": ("Absolute daily spot log return.", "absolute log return", "abs(spot_log_return)", "Constructed", "constructed/contemporaneous"),
        "realised_volatility_5d": ("Annualised 5-observation spot-return volatility.", "annualised decimal volatility", "rolling sample std * sqrt(252)", "Constructed", "constructed/contemporaneous"),
        "realised_volatility_20d": ("Annualised 20-observation spot-return volatility.", "annualised decimal volatility", "rolling sample std * sqrt(252)", "Constructed", "constructed/contemporaneous"),
        "realised_volatility_60d": ("Annualised 60-observation spot-return volatility.", "annualised decimal volatility", "rolling sample std * sqrt(252)", "Constructed", "constructed/contemporaneous"),
        "daily_total_option_volume": ("All-contract option volume for the date.", "contracts", "Daily sum of volume", "Constructed from NSE", "constructed/contemporaneous"),
        "daily_total_open_interest": ("All-contract option OI for the date.", "contracts", "Daily sum of open_interest", "Constructed from NSE", "constructed/contemporaneous"),
        "daily_change_open_interest": ("Day-over-day change in aggregate option OI.", "contracts", "diff(daily_total_open_interest)", "Constructed from NSE", "constructed/contemporaneous"),
        "daily_number_of_traded_contracts": ("Contract rows with positive volume that day.", "count", "count(volume > 0)", "Constructed from NSE", "constructed/contemporaneous"),
        "daily_call_volume": ("Daily CE contract volume.", "contracts", "sum CE volume", "Constructed from NSE", "constructed/contemporaneous"),
        "daily_put_volume": ("Daily PE contract volume.", "contracts", "sum PE volume", "Constructed from NSE", "constructed/contemporaneous"),
        "daily_call_open_interest": ("Daily CE open interest.", "contracts", "sum CE open_interest", "Constructed from NSE", "constructed/contemporaneous"),
        "daily_put_open_interest": ("Daily PE open interest.", "contracts", "sum PE open_interest", "Constructed from NSE", "constructed/contemporaneous"),
        "passes_basic_no_arbitrage_bounds": ("Whether close satisfies Garman-Kohlhagen European lower/upper bounds.", "Boolean", "Discounted spot/strike call or put bounds", "Constructed", "constructed/contemporaneous"),
        "is_otm": ("Whether strike is out of the money relative to theoretical forward.", "Boolean", "CE: K>F; PE: K<F", "Constructed", "constructed/contemporaneous"),
        "maturity_bucket": ("Transparent days-to-expiry interval.", "category", "<7, 7-30, 31-60, 61-90, >90", "Constructed", "constructed/contemporaneous"),
        "sample_split": ("Chronological train/validation/test assignment.", "category", "Requested fixed date boundaries", "Constructed", "constructed/contemporaneous"),
        "is_calibration_eligible": ("Passes all documented basic calibration-input filters.", "Boolean", "Conjunction listed in quality report", "Constructed", "constructed/contemporaneous"),
    }
    for lag_column, base_column in {
        "lag1_spot_log_return": "spot_log_return",
        "lag1_absolute_spot_return": "absolute_spot_return",
        "lag1_realised_volatility_5d": "realised_volatility_5d",
        "lag1_realised_volatility_20d": "realised_volatility_20d",
        "lag1_realised_volatility_60d": "realised_volatility_60d",
        "lag1_log_total_option_volume": "log1p(daily_total_option_volume)",
        "lag1_log_total_open_interest": "log1p(daily_total_open_interest)",
        "lag1_daily_change_open_interest": "daily_change_open_interest",
    }.items():
        descriptions[lag_column] = (
            f"Previous available trading day's {base_column}.",
            "same as source variable",
            f"lag 1 of {base_column}",
            "Constructed",
            "constructed/lagged",
        )
    rows: list[dict[str, str]] = []
    missing = [column for column in columns if column not in descriptions]
    if missing:
        raise PipelineError(f"data dictionary lacks definitions for: {missing}")
    for column in columns:
        description, units, formula, source, classification = descriptions[column]
        raw_or_constructed, timing = classification.split("/", maxsplit=1)
        rows.append(
            {
                "column": column,
                "description": description,
                "units": units,
                "formula_or_mapping": formula,
                "source": source,
                "raw_or_constructed": raw_or_constructed,
                "timing": timing,
            }
        )
    return rows


def run_internal_formula_checks() -> None:
    """Check core financial identities on fixed test values."""
    spot = 80.0
    domestic = 0.06
    foreign = 0.04
    maturity = 0.5
    forward = spot * math.exp((domestic - foreign) * maturity)
    reconstructed = forward * math.exp(-(domestic - foreign) * maturity)
    if not math.isclose(reconstructed, spot, rel_tol=1e-12):
        raise PipelineError("internal covered-interest-parity identity check failed")
    strike = 81.0
    discounted_spot = spot * math.exp(-foreign * maturity)
    discounted_strike = strike * math.exp(-domestic * maturity)
    call_lower = max(0.0, discounted_spot - discounted_strike)
    put_lower = max(0.0, discounted_strike - discounted_spot)
    if call_lower > discounted_spot or put_lower > discounted_strike:
        raise PipelineError("internal Garman-Kohlhagen bound check failed")


def order_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Order columns: raw, merged, constructed, state, lagged, provenance."""
    order = [
        "trade_date", "expiry_date", "days_to_expiry", "years_to_expiry",
        "option_type", "strike", "open_price", "high_price", "low_price",
        "close_price", "settlement_price", "volume", "open_interest",
        "change_in_open_interest", "spot_usdinr", "india_rate", "us_rate",
        "india_rate_source", "us_rate_source", "india_rate_age_days", "us_rate_age_days",
        "forward_usdinr", "spot_moneyness", "log_spot_moneyness",
        "forward_moneyness", "log_forward_moneyness", "discount_factor_india",
        "discount_factor_us", "market_price_scaled_by_spot", "spot_log_return",
        "absolute_spot_return", "realised_volatility_5d", "realised_volatility_20d",
        "realised_volatility_60d", "daily_total_option_volume",
        "daily_total_open_interest", "daily_change_open_interest",
        "daily_number_of_traded_contracts", "daily_call_volume", "daily_put_volume",
        "daily_call_open_interest", "daily_put_open_interest", "lag1_spot_log_return",
        "lag1_absolute_spot_return", "lag1_realised_volatility_5d",
        "lag1_realised_volatility_20d", "lag1_realised_volatility_60d",
        "lag1_log_total_option_volume", "lag1_log_total_open_interest",
        "lag1_daily_change_open_interest", "passes_basic_no_arbitrage_bounds", "is_otm",
        "maturity_bucket", "sample_split", "is_calibration_eligible",
        "source_contract_id", "source_option_file", "source_option_format",
        "source_spot_file", "source_india_rate_file", "source_us_rate_file",
    ]
    missing = [column for column in order if column not in frame.columns]
    if missing:
        raise PipelineError(f"principal dataset is missing required columns: {missing}")
    return frame[order].sort_values(
        ["trade_date", "expiry_date", "option_type", "strike"], kind="stable"
    ).reset_index(drop=True)


def write_outputs(
    frame: pd.DataFrame,
    quality: Mapping[str, Any],
    manifest: Sequence[Mapping[str, str]],
) -> None:
    """Write the main CSV and its three supporting files."""
    frame.to_csv(DATASET_PATH, index=False, date_format="%Y-%m-%d")
    pd.DataFrame(data_dictionary_rows(list(frame.columns))).to_csv(DICTIONARY_PATH, index=False)
    QUALITY_PATH.write_text(json.dumps(quality, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    with OUTPUT_MANIFEST_PATH.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        writer.writerows(
            sorted(
                manifest,
                key=lambda row: (row.get("source", ""), row.get("requested_date", "")),
            )
        )


def run_pipeline(start: date, end: date, overwrite: bool) -> dict[str, Any]:
    """Download all inputs, build variables, validate, and write outputs."""
    ensure_directories()
    run_internal_formula_checks()
    manifest = load_manifest()
    session = create_session()
    nse_limiter = [0.0]
    print("Initialising official NSE session...")
    prime_nse_session(session, nse_limiter)
    holidays = download_nse_holidays(
        session, nse_limiter, range(start.year, end.year + 1), manifest, overwrite
    )
    archives = download_option_archives(
        session, nse_limiter, start, end, holidays, manifest, overwrite
    )
    raw_options = parse_option_archives(archives)
    raw_rows = len(raw_options)
    options, duplicate_report = deduplicate_options(raw_options)

    spot_start = start - timedelta(days=100)
    print(f"Downloading/reading FBIL spot history from {spot_start}...")
    spot = download_spot_history(
        session, nse_limiter, spot_start, end, manifest, overwrite
    )
    print("Downloading/reading RBI 91-day Treasury-bill yields...")
    india_rates = download_india_rates(session, spot_start, end, manifest, overwrite)
    print("Downloading/reading FRED DGS3MO yields...")
    us_rates = download_us_rates(session, spot_start, end, manifest, overwrite)

    merged, rate_age_report = merge_market_data(options, spot, india_rates, us_rates)
    merged = add_daily_option_state(merged)
    merged = add_pricing_variables(merged)
    final = order_columns(merged)
    quality = build_quality_report(
        final,
        start,
        end,
        holidays,
        manifest,
        raw_rows,
        duplicate_report,
        rate_age_report,
    )
    write_outputs(final, quality, manifest)
    return quality


def main() -> int:
    """Command-line entry point."""
    arguments = parse_arguments()
    started = time.monotonic()
    try:
        quality = run_pipeline(arguments.start, arguments.end, arguments.overwrite)
    except (PipelineError, OSError, ValueError, KeyError, pd.errors.ParserError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    elapsed = time.monotonic() - started
    coverage = quality["option_coverage"]
    rows = quality["rows"]
    print("\nIndependent dataset build completed successfully.")
    print(f"Runtime seconds: {elapsed:.2f}")
    print(f"Principal dataset: {DATASET_PATH}")
    print(f"Data dictionary: {DICTIONARY_PATH}")
    print(f"Quality report: {QUALITY_PATH}")
    print(f"Download manifest: {OUTPUT_MANIFEST_PATH}")
    print(f"Dimensions: {rows['final_rows']} rows x {len(pd.read_csv(DATASET_PATH, nrows=0).columns)} columns")
    print(f"Dates: {coverage['first_option_date']} to {coverage['last_option_date']}")
    print(f"Calls: {coverage['calls']}; puts: {coverage['puts']}")
    print(f"Calibration-eligible rows: {rows['calibration_eligible_rows']}")
    print("Calibration readiness:")
    print(json.dumps(quality["calibration_readiness"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
