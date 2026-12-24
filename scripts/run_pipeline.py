"""Command-line data pipeline for USD/INR option data.

The pipeline reads raw NSE files without modifying them and writes
standardised option and futures tables. It does not price options.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from datetime import date, datetime, timedelta, timezone
from io import BytesIO
from pathlib import Path
from typing import Any, BinaryIO, Sequence
from urllib.parse import urlencode
from zipfile import BadZipFile, ZipFile

import pandas as pd


from options_study.paths import PROJECT_ROOT  # noqa: E402
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
DOWNLOAD_DIR = RAW_DIR / "nse_usdinr_options"
HISTORY_DIR = RAW_DIR / "nse_cd_history"
HISTORY_MANIFEST_PATH = HISTORY_DIR / "manifest.json"
REPORT_KEY = "CD-UDIFF-BHAVCOPY-CSV"
NSE_REPORTS_PAGE = "https://www.nseindia.com/all-reports-derivatives"
NSE_REPORTS_API = "https://www.nseindia.com/api/reports"
NSE_HOLIDAY_API = "https://www.nseindia.com/api/holiday-master"
LEGACY_HISTORY_SOURCE_FORMAT = "nse_legacy_cd_bhavcopy_nested_zip"
LEGACY_HISTORY_START = date(2020, 1, 1)
UDIFF_SWITCH_DATE = date(2024, 7, 8)
LEGACY_REPORT_SELECTION = [
    {
        "name": "CD - Bhavcopy",
        "type": "archives",
        "category": "derivatives",
        "section": "currency",
    }
]
LEGACY_FUTURES_COLUMNS = {
    "CONTRACT_D",
    "PREVIOUS_S",
    "OPEN_PRICE",
    "HIGH_PRICE",
    "LOW_PRICE",
    "CLOSE_PRIC",
    "SETTLEMENT",
    "NET_CHANGE",
    "OI_NO_CON",
    "TRADED_QUA",
    "TRD_NO_CON",
    "TRADED_VAL",
}
LEGACY_OPTIONS_COLUMNS = {
    "CONTRACT_D",
    "PREVIOUS_S",
    "OPEN_PRICE",
    "HIGH_PRICE",
    "LOW_PRICE",
    "CLOSE_PRIC",
    "SETTLEMENT",
    "NET_CHANGE",
    "OI_NO_CON",
    "TRADED_QUA",
    "TRD_NO_CON",
    "UNDRLNG_ST",
    "NOTIONAL_V",
    "PREMIUM_TR",
}

SOURCE_FORMAT_UDIFF = "nse_udiff_currency_derivatives"
SOURCE_FORMAT_CONTRACT_D = "nse_contract_d_currency_derivatives"
SOURCE_FORMAT_CONTRACTWISE = "nse_contractwise_usdinr_history"

COMMON_COLUMNS = [
    "source_file",
    "source_format",
    "trade_date",
    "expiry_date",
    "days_to_expiry",
    "years_to_expiry",
    "instrument",
    "symbol",
    "option_type",
    "strike",
    "open_price",
    "high_price",
    "low_price",
    "close_price",
    "last_price",
    "settlement_price",
    "underlying_price",
    "volume",
    "open_interest",
    "change_in_open_interest",
    "source_instrument_type",
    "source_instrument_id",
    "source_instrument_name",
    "source_symbol",
]

NUMERIC_COLUMNS = [
    "strike",
    "open_price",
    "high_price",
    "low_price",
    "close_price",
    "last_price",
    "settlement_price",
    "underlying_price",
    "volume",
    "open_interest",
    "change_in_open_interest",
]

OUTPUT_FILENAMES = {
    "all_standardised": "usdinr_all_standardised.csv",
    "options_history": "usdinr_options_standardised.csv",
    "futures_history": "usdinr_futures_standardised.csv",
    "initial_modelling_sample": "usdinr_initial_modelling_sample.csv",
    "data_quality_report": "usdinr_data_quality_report.json",
}

UDIFF_REQUIRED_COLUMNS = {
    "TradDt",
    "FinInstrmTp",
    "TckrSymb",
    "XpryDt",
    "OptnTp",
    "ClsPric",
}

CONTRACT_D_REQUIRED_COLUMNS = {
    "INSTRUMENT",
    "SYMBOL",
    "EXPIRY_DT",
    "OPTION_TYP",
    "CLOSE",
    "TIMESTAMP",
}

CONTRACTWISE_REQUIRED_COLUMNS = {
    "Trade Date",
    "Instrument",
    "Underlyings",
    "Option Type",
    "Strike Price",
    "Close Price",
}


def clean_headers(data: pd.DataFrame) -> pd.DataFrame:
    """Strip whitespace and a possible byte-order mark from CSV headers."""

    cleaned = data.copy()
    cleaned.columns = [str(column).lstrip("\ufeff").strip() for column in data.columns]
    if len(set(cleaned.columns)) != len(cleaned.columns):
        raise ValueError("Column names are not unique after whitespace is stripped.")
    return cleaned


def text_values(data: pd.DataFrame, column: str) -> pd.Series:
    """Return trimmed nullable strings, or an all-missing series if absent."""

    if column not in data.columns:
        return pd.Series(pd.NA, index=data.index, dtype="string")
    values = data[column].astype("string").str.strip()
    return values.mask(values.isin(["", "-", "--", "NA", "N/A", "NULL"]))


def numeric_values(data: pd.DataFrame, column: str) -> pd.Series:
    """Convert a source column to numbers, coercing blanks and invalid values."""

    values = text_values(data, column).str.replace(",", "", regex=False)
    return pd.to_numeric(values, errors="coerce")


def date_values(
    data: pd.DataFrame,
    column: str,
    date_format: str | None = None,
) -> pd.Series:
    """Convert a source column to normalized dates, coercing invalid values."""

    values = text_values(data, column)
    parsed = pd.to_datetime(values, format=date_format, errors="coerce")
    return parsed.dt.normalize()


def normalized_usdinr_mask(values: pd.Series) -> pd.Series:
    """Identify USD/INR symbols while tolerating separators and whitespace."""

    normalized = (
        values.astype("string")
        .str.upper()
        .str.replace(r"[^A-Z]", "", regex=True)
    )
    return normalized.eq("USDINR").fillna(False)


def classify_instruments(
    source_instruments: pd.Series,
    option_types: pd.Series,
    source_names: pd.Series,
) -> pd.Series:
    """Map NSE instrument labels to the common OPTIONS/FUTURES categories."""

    source_upper = source_instruments.astype("string").str.upper()
    names_upper = source_names.astype("string").str.upper()
    option_upper = option_types.astype("string").str.upper()

    result = pd.Series(pd.NA, index=source_instruments.index, dtype="string")
    futures = (
        source_upper.isin(["CDF", "FUTCUR"])
        | source_upper.str.contains("FUT", na=False)
        | names_upper.str.endswith("FUT", na=False)
    )
    options = (
        option_upper.isin(["CE", "PE"])
        | source_upper.isin(["CDO", "OPTCUR"])
        | source_upper.str.contains("OPT", na=False)
    )
    result.loc[futures] = "FUTURES"
    result.loc[options] = "OPTIONS"
    return result


def finish_standardisation(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate maturity fields and return columns in the common order."""

    result = data.copy()
    result["days_to_expiry"] = (
        result["expiry_date"] - result["trade_date"]
    ).dt.days.astype("Int64")
    result["years_to_expiry"] = result["days_to_expiry"] / 365.0
    for column in COMMON_COLUMNS:
        if column not in result.columns:
            result[column] = pd.NA
    return result[COMMON_COLUMNS].reset_index(drop=True)


def standardise_udiff(data: pd.DataFrame, source_file: str) -> pd.DataFrame:
    """Standardise a newer NSE UDiFF Currency Derivatives bhavcopy."""

    symbol = text_values(data, "TckrSymb")
    source_instrument = text_values(data, "FinInstrmTp")
    option_type = text_values(data, "OptnTp").str.upper()
    source_name = text_values(data, "FinInstrmNm")
    instrument = classify_instruments(source_instrument, option_type, source_name)
    keep = normalized_usdinr_mask(symbol) & instrument.notna()
    selected = data.loc[keep].copy()

    result = pd.DataFrame(index=selected.index)
    result["source_file"] = source_file
    result["source_format"] = SOURCE_FORMAT_UDIFF
    result["trade_date"] = date_values(selected, "TradDt", "%Y-%m-%d")
    result["expiry_date"] = date_values(selected, "XpryDt", "%Y-%m-%d")
    result["instrument"] = instrument.loc[keep]
    result["symbol"] = "USDINR"
    result["option_type"] = option_type.loc[keep].where(
        option_type.loc[keep].isin(["CE", "PE"])
    )
    result["strike"] = numeric_values(selected, "StrkPric")
    result["open_price"] = numeric_values(selected, "OpnPric")
    result["high_price"] = numeric_values(selected, "HghPric")
    result["low_price"] = numeric_values(selected, "LwPric")
    result["close_price"] = numeric_values(selected, "ClsPric")
    result["last_price"] = numeric_values(selected, "LastPric")
    result["settlement_price"] = numeric_values(selected, "SttlmPric")
    result["underlying_price"] = numeric_values(selected, "UndrlygPric")
    result["volume"] = numeric_values(selected, "TtlTradgVol")
    result["open_interest"] = numeric_values(selected, "OpnIntrst")
    result["change_in_open_interest"] = numeric_values(
        selected, "ChngInOpnIntrst"
    )
    result["source_instrument_type"] = text_values(selected, "FinInstrmTp")
    result["source_instrument_id"] = text_values(selected, "FinInstrmId")
    result["source_instrument_name"] = text_values(selected, "FinInstrmNm")
    result["source_symbol"] = text_values(selected, "TckrSymb")
    return finish_standardisation(result)


def standardise_contract_d(data: pd.DataFrame, source_file: str) -> pd.DataFrame:
    """Standardise the classic NSE CONTRACT_D currency bhavcopy schema."""

    symbol = text_values(data, "SYMBOL")
    source_instrument = text_values(data, "INSTRUMENT")
    option_type = text_values(data, "OPTION_TYP").str.upper()
    source_name = text_values(data, "SYMBOL")
    instrument = classify_instruments(source_instrument, option_type, source_name)
    keep = normalized_usdinr_mask(symbol) & instrument.notna()
    selected = data.loc[keep].copy()

    result = pd.DataFrame(index=selected.index)
    result["source_file"] = source_file
    result["source_format"] = SOURCE_FORMAT_CONTRACT_D
    result["trade_date"] = date_values(selected, "TIMESTAMP", "%d-%b-%Y")
    result["expiry_date"] = date_values(selected, "EXPIRY_DT", "%d-%b-%Y")
    result["instrument"] = instrument.loc[keep]
    result["symbol"] = "USDINR"
    result["option_type"] = option_type.loc[keep].where(
        option_type.loc[keep].isin(["CE", "PE"])
    )
    result["strike"] = numeric_values(selected, "STRIKE_PR")
    result["open_price"] = numeric_values(selected, "OPEN")
    result["high_price"] = numeric_values(selected, "HIGH")
    result["low_price"] = numeric_values(selected, "LOW")
    result["close_price"] = numeric_values(selected, "CLOSE")
    result["settlement_price"] = numeric_values(selected, "SETTLE_PR")
    result["volume"] = numeric_values(selected, "CONTRACTS")
    result["open_interest"] = numeric_values(selected, "OPEN_INT")
    result["change_in_open_interest"] = numeric_values(selected, "CHG_IN_OI")
    result["source_instrument_type"] = text_values(selected, "INSTRUMENT")
    result["source_instrument_name"] = text_values(selected, "SYMBOL")
    result["source_symbol"] = text_values(selected, "SYMBOL")
    return finish_standardisation(result)


def standardise_contractwise(
    data: pd.DataFrame,
    source_file: str,
) -> pd.DataFrame:
    """Standardise NSE contract-wise USD/INR historical-download rows."""

    contract_names = text_values(data, "Underlyings")
    symbol_tokens = contract_names.str.extract(
        r"^\s*([A-Za-z/ ]+?)\s+\d{6}\s*$", expand=False
    )
    expiry_tokens = contract_names.str.extract(r"(\d{6})\s*$", expand=False)
    source_instrument = text_values(data, "Instrument")
    option_type = text_values(data, "Option Type").str.upper()
    instrument = classify_instruments(
        source_instrument,
        option_type,
        contract_names,
    )
    keep = normalized_usdinr_mask(symbol_tokens) & instrument.notna()
    selected = data.loc[keep].copy()

    result = pd.DataFrame(index=selected.index)
    result["source_file"] = source_file
    result["source_format"] = SOURCE_FORMAT_CONTRACTWISE
    result["trade_date"] = date_values(selected, "Trade Date", "%d-%b-%Y")
    result["expiry_date"] = pd.to_datetime(
        expiry_tokens.loc[keep], format="%d%m%y", errors="coerce"
    ).dt.normalize()
    result["instrument"] = instrument.loc[keep]
    result["symbol"] = "USDINR"
    result["option_type"] = option_type.loc[keep].where(
        option_type.loc[keep].isin(["CE", "PE"])
    )
    result["strike"] = numeric_values(selected, "Strike Price")
    result["open_price"] = numeric_values(selected, "Open Price")
    result["high_price"] = numeric_values(selected, "High Price")
    result["low_price"] = numeric_values(selected, "Low Price")
    result["close_price"] = numeric_values(selected, "Close Price")
    result["settlement_price"] = numeric_values(
        selected, "Daily Settlement Price"
    )
    result["volume"] = numeric_values(selected, "No. of contracts")
    result["open_interest"] = numeric_values(selected, "Open Interest")
    result["source_instrument_type"] = text_values(selected, "Instrument")
    result["source_instrument_name"] = text_values(selected, "Underlyings")
    result["source_symbol"] = symbol_tokens.loc[keep].astype("string").str.strip()
    return finish_standardisation(result)


def identify_schema(columns: Sequence[str]) -> str | None:
    """Return the supported source format matching a collection of columns."""

    available = set(columns)
    if UDIFF_REQUIRED_COLUMNS.issubset(available):
        return SOURCE_FORMAT_UDIFF
    if CONTRACT_D_REQUIRED_COLUMNS.issubset(available):
        return SOURCE_FORMAT_CONTRACT_D
    if CONTRACTWISE_REQUIRED_COLUMNS.issubset(available):
        return SOURCE_FORMAT_CONTRACTWISE
    return None


def standardise_table(
    data: pd.DataFrame,
    source_file: str,
) -> tuple[str | None, pd.DataFrame | None]:
    """Detect and standardise one CSV table."""

    cleaned = clean_headers(data)
    source_format = identify_schema(list(cleaned.columns))
    if source_format == SOURCE_FORMAT_UDIFF:
        return source_format, standardise_udiff(cleaned, source_file)
    if source_format == SOURCE_FORMAT_CONTRACT_D:
        return source_format, standardise_contract_d(cleaned, source_file)
    if source_format == SOURCE_FORMAT_CONTRACTWISE:
        return source_format, standardise_contractwise(cleaned, source_file)
    return None, None


def read_csv_table(file_object: Path | BinaryIO) -> pd.DataFrame:
    """Read source values as strings so conversion rules remain explicit."""

    return pd.read_csv(file_object, dtype=str, low_memory=False)


def discover_raw_files(raw_dir: Path) -> list[Path]:
    """Recursively discover CSV and ZIP source files without changing them."""

    return sorted(
        path
        for path in raw_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in {".csv", ".zip"}
    )


def relative_source_name(path: Path) -> str:
    """Return stable project-relative provenance for a raw source file."""

    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(path.resolve())


def inspect_table(
    data: pd.DataFrame,
    source_name: str,
    standardised_frames: list[pd.DataFrame],
    recognised_schemas: list[dict[str, Any]],
    skipped_schemas: list[dict[str, Any]],
    parsing_failures: list[dict[str, str]],
) -> None:
    """Standardise one table and record its recognition or parsing outcome."""

    try:
        source_format, standardised = standardise_table(data, source_name)
    except Exception as error:
        parsing_failures.append(
            {
                "source_file": source_name,
                "error": f"{type(error).__name__}: {error}",
            }
        )
        return

    if source_format is None or standardised is None:
        skipped_schemas.append(
            {
                "source_file": source_name,
                "reason": "Unrecognised CSV schema",
                "columns": [str(column).strip() for column in data.columns],
            }
        )
        return

    recognised_schemas.append(
        {
            "source_file": source_name,
            "source_format": source_format,
            "source_rows": int(len(data)),
            "usdinr_rows": int(len(standardised)),
        }
    )
    standardised_frames.append(standardised)


def collect_standardised_data(
    raw_files: Sequence[Path],
) -> tuple[
    list[pd.DataFrame],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, str]],
]:
    """Read discovered sources and collect data plus inspection diagnostics."""

    frames: list[pd.DataFrame] = []
    recognised: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []

    for path in raw_files:
        source_path = relative_source_name(path)
        if path.suffix.lower() == ".csv":
            try:
                table = read_csv_table(path)
            except Exception as error:
                failures.append(
                    {
                        "source_file": source_path,
                        "error": f"{type(error).__name__}: {error}",
                    }
                )
                continue
            inspect_table(table, source_path, frames, recognised, skipped, failures)
            continue

        try:
            with ZipFile(path) as archive:
                csv_members = sorted(
                    name
                    for name in archive.namelist()
                    if not name.endswith("/") and name.lower().endswith(".csv")
                )
                if not csv_members:
                    skipped.append(
                        {
                            "source_file": source_path,
                            "reason": "ZIP contains no CSV members",
                            "columns": [],
                        }
                    )
                    continue
                for member in csv_members:
                    member_source = f"{source_path}::{member}"
                    try:
                        with archive.open(member) as csv_file:
                            table = read_csv_table(csv_file)
                    except Exception as error:
                        failures.append(
                            {
                                "source_file": member_source,
                                "error": f"{type(error).__name__}: {error}",
                            }
                        )
                        continue
                    inspect_table(
                        table,
                        member_source,
                        frames,
                        recognised,
                        skipped,
                        failures,
                    )
        except (BadZipFile, OSError) as error:
            failures.append(
                {
                    "source_file": source_path,
                    "error": f"{type(error).__name__}: {error}",
                }
            )

    return frames, recognised, skipped, failures


def remove_duplicates(data: pd.DataFrame) -> tuple[pd.DataFrame, int, int]:
    """Remove exact duplicate rows and repeated observations of one contract.

    The contract key is trade date, expiry, instrument, symbol, option type and
    strike. Option type and strike are missing for futures. When sources
    overlap, UDiFF rows are preferred, then CONTRACT_D, then contract-wise
    history; ties are broken by the number of non-missing fields.
    """

    exact_deduplicated = data.drop_duplicates().copy()
    exact_removed = len(data) - len(exact_deduplicated)
    if exact_deduplicated.empty:
        return exact_deduplicated, exact_removed, 0

    economic_key = [
        "trade_date",
        "expiry_date",
        "instrument",
        "symbol",
        "option_type",
        "strike",
    ]
    valid_base = exact_deduplicated[
        ["trade_date", "expiry_date", "instrument", "symbol"]
    ].notna().all(axis=1)
    valid_options = (
        exact_deduplicated["instrument"].eq("OPTIONS")
        & exact_deduplicated[["option_type", "strike"]].notna().all(axis=1)
    )
    valid_futures = exact_deduplicated["instrument"].eq("FUTURES")
    candidates = exact_deduplicated.loc[
        valid_base & (valid_options | valid_futures)
    ].copy()

    source_priority = {
        SOURCE_FORMAT_UDIFF: 3,
        SOURCE_FORMAT_CONTRACT_D: 2,
        SOURCE_FORMAT_CONTRACTWISE: 1,
    }
    candidates["_source_priority"] = (
        candidates["source_format"].map(source_priority).fillna(0)
    )
    candidates["_completeness"] = candidates[NUMERIC_COLUMNS].notna().sum(axis=1)
    candidates = candidates.sort_values(
        economic_key + ["_source_priority", "_completeness", "source_file"],
        ascending=[True, True, True, True, True, True, False, False, True],
        na_position="first",
        kind="stable",
    )
    duplicate_mask = candidates.duplicated(subset=economic_key, keep="first")
    duplicate_indices = candidates.index[duplicate_mask]
    result = exact_deduplicated.drop(index=duplicate_indices)
    economic_removed = int(duplicate_mask.sum())
    result = result.sort_values(
        [
            "trade_date",
            "expiry_date",
            "instrument",
            "strike",
            "option_type",
            "source_file",
        ],
        na_position="last",
        kind="stable",
    ).reset_index(drop=True)
    return result, exact_removed, economic_removed


def build_initial_modelling_sample(options: pd.DataFrame) -> pd.DataFrame:
    """Apply the liquidity, validity and maturity filters."""

    keep = (
        options["option_type"].isin(["CE", "PE"])
        & options["close_price"].gt(0)
        & options["volume"].gt(0)
        & options["open_interest"].gt(0)
        & options["strike"].gt(0)
        & options["days_to_expiry"].between(7, 90, inclusive="both")
    )
    return options.loc[keep].reset_index(drop=True)


def iso_date(value: Any) -> str | None:
    """Serialize a pandas date-like scalar as YYYY-MM-DD."""

    if pd.isna(value):
        return None
    return pd.Timestamp(value).date().isoformat()


def quality_counts(data: pd.DataFrame) -> dict[str, int]:
    """Return counts of missing closing prices and zero-volume rows."""

    return {
        "rows": int(len(data)),
        "missing_close_rows": int(data["close_price"].isna().sum()),
        "zero_volume_rows": int(data["volume"].eq(0).sum()),
    }


def write_data_outputs(
    all_rows: pd.DataFrame,
    options: pd.DataFrame,
    futures: pd.DataFrame,
    modelling_sample: pd.DataFrame,
) -> dict[str, Path]:
    """Write the four CSV outputs and return every intended output path."""

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    output_paths = {
        name: PROCESSED_DIR / filename
        for name, filename in OUTPUT_FILENAMES.items()
    }
    all_rows.to_csv(output_paths["all_standardised"], index=False)
    options.to_csv(output_paths["options_history"], index=False)
    futures.to_csv(output_paths["futures_history"], index=False)
    modelling_sample.to_csv(
        output_paths["initial_modelling_sample"], index=False
    )
    return output_paths


def print_build_summary(report: dict[str, Any]) -> None:
    """Print a summary of the data-quality report."""

    print("Source files inspected:")
    for source_file in report["source_files_inspected"]:
        print(f"  - {source_file}")

    print("Recognised schemas:")
    if report["recognised_schemas"]:
        for item in report["recognised_schemas"]:
            print(
                f"  - {item['source_file']}: {item['source_format']} "
                f"({item['usdinr_rows']:,} USD/INR rows)"
            )
    else:
        print("  - none")

    print("Skipped schemas:")
    if report["skipped_schemas"]:
        for item in report["skipped_schemas"]:
            print(f"  - {item['source_file']}: {item['reason']}")
    else:
        print("  - none")

    print("Parsing failures:")
    if report["parsing_failures"]:
        for item in report["parsing_failures"]:
            print(f"  - {item['source_file']}: {item['error']}")
    else:
        print("  - none")

    coverage = report["trading_date_coverage"]
    counts = report["row_counts"]
    print(f"First trading date: {coverage['first_trading_date']}")
    print(f"Last trading date: {coverage['last_trading_date']}")
    print(f"Unique trading dates: {coverage['unique_trading_dates']:,}")
    print(f"Option rows: {counts['options']:,}")
    print(f"Futures rows: {counts['futures']:,}")
    print(f"Initial modelling rows: {counts['initial_modelling_sample']:,}")
    print(
        "Missing-close rows: "
        f"all={report['quality']['all']['missing_close_rows']:,}, "
        f"options={report['quality']['options']['missing_close_rows']:,}, "
        f"futures={report['quality']['futures']['missing_close_rows']:,}"
    )
    print(
        "Zero-volume rows: "
        f"all={report['quality']['all']['zero_volume_rows']:,}, "
        f"options={report['quality']['options']['zero_volume_rows']:,}, "
        f"futures={report['quality']['futures']['zero_volume_rows']:,}"
    )
    print("Output paths:")
    for name, output_path in report["output_paths"].items():
        print(f"  - {name}: {output_path}")


def build_data() -> int:
    """Discover, standardise, deduplicate and save USD/INR market data."""

    raw_files = discover_raw_files(RAW_DIR)
    if not raw_files:
        raise FileNotFoundError(f"No CSV or ZIP files found under {RAW_DIR}.")

    frames, recognised, skipped, failures = collect_standardised_data(raw_files)
    if not frames:
        raise ValueError(
            "No supported USD/INR data was parsed. Review skipped schemas and "
            "parsing failures."
        )

    combined = pd.concat(frames, ignore_index=True)
    all_rows, exact_removed, economic_removed = remove_duplicates(combined)
    options = all_rows.loc[all_rows["instrument"].eq("OPTIONS")].reset_index(
        drop=True
    )
    futures = all_rows.loc[all_rows["instrument"].eq("FUTURES")].reset_index(
        drop=True
    )
    modelling_sample = build_initial_modelling_sample(options)
    output_paths = write_data_outputs(
        all_rows,
        options,
        futures,
        modelling_sample,
    )

    valid_trade_dates = all_rows["trade_date"].dropna()
    report: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "project_root": str(PROJECT_ROOT),
        "raw_directory": str(RAW_DIR),
        "raw_data_modified": False,
        "source_files_inspected": [relative_source_name(path) for path in raw_files],
        "recognised_schemas": recognised,
        "skipped_schemas": skipped,
        "parsing_failures": failures,
        "deduplication": {
            "economic_key": [
                "trade_date",
                "expiry_date",
                "instrument",
                "symbol",
                "option_type",
                "strike",
            ],
            "rule": (
                "After exact-row removal, one row is retained for each economic "
                "contract observation. UDiFF is preferred over CONTRACT_D, which "
                "is preferred over contract-wise history; numeric completeness "
                "then source filename break ties."
            ),
            "exact_rows_removed": int(exact_removed),
            "economic_rows_removed": int(economic_removed),
        },
        "trading_date_coverage": {
            "first_trading_date": (
                iso_date(valid_trade_dates.min()) if not valid_trade_dates.empty else None
            ),
            "last_trading_date": (
                iso_date(valid_trade_dates.max()) if not valid_trade_dates.empty else None
            ),
            "unique_trading_dates": int(valid_trade_dates.nunique()),
        },
        "row_counts": {
            "all_standardised": int(len(all_rows)),
            "options": int(len(options)),
            "futures": int(len(futures)),
            "initial_modelling_sample": int(len(modelling_sample)),
        },
        "quality": {
            "all": quality_counts(all_rows),
            "options": quality_counts(options),
            "futures": quality_counts(futures),
        },
        "initial_modelling_filters": [
            "option_type is CE or PE",
            "close_price > 0",
            "volume > 0",
            "open_interest > 0",
            "strike > 0",
            "7 <= days_to_expiry <= 90",
        ],
        "close_price_policy": (
            "Close prices are preserved as reported and are never filled from "
            "settlement prices."
        ),
        "output_paths": {
            name: str(path) for name, path in output_paths.items()
        },
    }
    report_path = output_paths["data_quality_report"]
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print_build_summary(report)
    return 0


def find_bhavcopy_report(metadata: dict[str, Any]) -> dict[str, Any]:
    """Find the latest UDiFF currency bhavcopy in NSE daily metadata."""

    for day_group in ("CurrentDay", "PreviousDay"):
        reports = metadata.get(day_group, [])
        if not isinstance(reports, list):
            continue
        for report in reports:
            if isinstance(report, dict) and report.get("fileKey") == REPORT_KEY:
                return report
    raise FileNotFoundError("Currency bhavcopy report was not found in NSE metadata.")


def validate_zip_content(content: bytes) -> list[str]:
    """Validate downloaded bytes as a readable ZIP containing at least one CSV."""

    try:
        with ZipFile(BytesIO(content)) as archive:
            csv_members = [
                name
                for name in archive.namelist()
                if not name.endswith("/") and name.lower().endswith(".csv")
            ]
            if not csv_members:
                raise ValueError("Downloaded ZIP contains no CSV file.")
            corrupt_member = archive.testzip()
            if corrupt_member is not None:
                raise ValueError(f"Downloaded ZIP has a corrupt member: {corrupt_member}")
            for member in csv_members:
                with archive.open(member) as csv_file:
                    csv_file.read(1)
            return csv_members
    except BadZipFile as error:
        raise ValueError("Downloaded content is not a readable ZIP file.") from error


def download_latest(overwrite: bool = False) -> int:
    """Download only the latest NSE UDiFF currency bhavcopy from daily metadata."""

    try:
        import requests
        from nse import NSE
    except ImportError as error:
        raise RuntimeError(
            "download-latest requires the installed 'requests' and 'nse' packages."
        ) from error

    DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)
    with NSE(download_folder=DOWNLOAD_DIR, server=False) as nse:
        metadata = nse.fetch_daily_reports_file_metadata(segment="CD")
    report = find_bhavcopy_report(metadata)

    required_fields = ["filePath", "fileActlName", "tradingDate"]
    missing_fields = [field for field in required_fields if not report.get(field)]
    if missing_fields:
        raise ValueError(
            f"NSE report metadata is missing required fields: {missing_fields}"
        )

    file_path = str(report["filePath"])
    file_name = Path(str(report["fileActlName"])).name
    trading_date = str(report["tradingDate"])
    url = f"{file_path}{report['fileActlName']}"
    destination = DOWNLOAD_DIR / file_name

    if destination.exists() and not overwrite:
        print(f"Trading date: {trading_date}")
        print(f"Already downloaded; skipped: {destination}")
        print("Use --overwrite to download and replace this latest file.")
        return 0

    response = requests.get(
        url,
        headers={"User-Agent": "Mozilla/5.0"},
        timeout=30,
    )
    response.raise_for_status()
    csv_members = validate_zip_content(response.content)
    destination.write_bytes(response.content)

    print(f"Trading date: {trading_date}")
    print(f"Source: {url}")
    print(f"Saved to: {destination}")
    print(f"Downloaded bytes: {len(response.content):,}")
    print(f"Validated CSV members: {', '.join(csv_members)}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Create the pipeline command-line parser."""

    parser = argparse.ArgumentParser(
        description=(
            "Build standardised USD/INR research data or download the latest "
            "NSE Currency Derivatives bhavcopy."
        )
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser(
        "build-data",
        help="Discover raw sources and build standardised USD/INR datasets.",
    )
    download_parser = subparsers.add_parser(
        "download-latest",
        help=(
            "Download the latest metadata-listed NSE Currency Derivatives "
            "bhavcopy; this is not a historical downloader."
        ),
    )
    download_parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace the latest file if it is already present.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the selected pipeline subcommand."""

    parser = build_parser()
    arguments = parser.parse_args(argv)
    if arguments.command == "build-data":
        return build_data()
    if arguments.command == "download-latest":
        return download_latest(overwrite=bool(arguments.overwrite))
    parser.error(f"Unknown command: {arguments.command}")
    return 2




if __name__ == "__main__":
    raise SystemExit(main())
