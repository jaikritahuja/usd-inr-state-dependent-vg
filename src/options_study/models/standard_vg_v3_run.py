"""Resumable full-history run of the Standard VG v3 benchmark.

The model and experiment design are defined in other modules. This module
handles planning, atomic checkpoints, resume verification, per-date
execution and final aggregation. A checkpoint is used only after its run
fingerprint, payload hashes, rolling-window split and warm-start chain are
verified.
"""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import io
import json
import math
import os
import re
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np
import pandas as pd

from options_study.models.experiment_design_v3 import (
    CONTRACTS_PER_TRAINING_DATE,
    ECONOMIC_KEY,
    SIGNED_ERROR_CONVENTION,
    WINDOW_SIZE,
    RollingDesign,
    add_objective_weights,
    build_rolling_design,
    eligible_v3_dates,
    select_calibration_sample,
)
from options_study.models.standard_vg_v3 import (
    CalibrationConfigV3,
    StandardVGV3Error,
    VGParameters,
    add_price_identity_checks,
    calculate_error_metrics_v3,
    calibrate_standard_vg_v3,
    price_standard_vg_v3,
)
from options_study.models.vg_forward_pricing import (
    OracleConfig,
    VGPricingError,
    carr_madan_forward_vg_price,
    validate_vg_parameters,
)
from options_study.models.vg_forward_validation import (
    COS_ORACLE_TOLERANCE,
    ForwardVGValidationRun,
)

CHECKPOINT_SCHEMA_VERSION = "standard-vg-v3-date-checkpoint-1"
RUN_SCHEMA_VERSION = "standard-vg-v3-full-run-1"
FINAL_SCHEMA_VERSION = "standard-vg-v3-full-results-1"
EXPECTED_FULL_DATE_COUNT = 243
EXPECTED_FIRST_DATE = pd.Timestamp("2022-09-01")
EXPECTED_LAST_DATE = pd.Timestamp("2024-03-28")
EXPECTED_FULL_TEST_CONTRACTS = 13_544
ORACLE_CONTRACTS_PER_TEST_DATE = 3
PARAMETER_BOUNDARY_COLUMNS = tuple(
    f"{parameter}_at_{side}_bound"
    for parameter in ("sigma", "theta", "nu")
    for side in ("lower", "upper")
)
CHECKPOINT_PAYLOAD_NAMES = (
    "parameters.csv",
    "pricing.csv",
    "daily_metrics.csv",
    "training_dates.csv",
    "calibration_sample.csv",
    "multistart_diagnostics.csv",
    "date_runtime.csv",
)
RUN_VALIDATION_PAYLOAD_NAMES = (
    "vg_forward_pricer_validation_grid.csv",
    "vg_forward_pricer_convergence.csv",
    "vg_forward_pricer_candidate_configurations.csv",
)
_CHECKPOINT_DIRECTORY_PATTERN = re.compile(
    r"^date_(?P<order>\d{3})_(?P<date>\d{4}-\d{2}-\d{2})$"
)


class FullRunV3Error(StandardVGV3Error):
    """Raised when a full-run consistency check fails."""


@dataclass(frozen=True)
class FullRunPlanEntry:
    """Plan for one test date."""

    test_date_order: int
    test_date: pd.Timestamp
    training_start_date: pd.Timestamp
    training_end_date: pd.Timestamp
    training_unique_dates: int
    training_observations: int
    test_observations: int
    calibration_sample_identity_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "test_date_order": self.test_date_order,
            "test_date": _iso_date(self.test_date),
            "training_start_date": _iso_date(self.training_start_date),
            "training_end_date": _iso_date(self.training_end_date),
            "training_unique_dates": self.training_unique_dates,
            "training_observations": self.training_observations,
            "test_observations": self.test_observations,
            "calibration_sample_identity_sha256": (
                self.calibration_sample_identity_sha256
            ),
        }


@dataclass(frozen=True)
class VerifiedCheckpoint:
    """One verified checkpoint in a contiguous prefix."""

    test_date_order: int
    test_date: pd.Timestamp
    directory: Path
    manifest: dict[str, Any]
    parameters: VGParameters


@dataclass(frozen=True)
class DateExecutionResult:
    """Per-date results ready to be written as a checkpoint."""

    test_date_order: int
    test_date: pd.Timestamp
    parameters: VGParameters
    payloads: dict[str, bytes]
    metadata: dict[str, Any]


def _iso_date(value: Any) -> str:
    return pd.Timestamp(value).date().isoformat()


def sha256_bytes(payload: bytes) -> str:
    """Return a lowercase SHA-256 hexadecimal digest."""

    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    """Hash one file without loading it wholly into memory."""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json_value(value: Any) -> Any:
    """Return the JSON-decoded form of ``value``.

    JSON has no tuple type, so a decoded manifest cannot be compared directly
    with the original Python object. A round trip gives the form used for
    storage, fingerprints and identity comparison, and rejects unsupported or
    non-finite values.
    """

    return json.loads(
        json.dumps(value, sort_keys=True, allow_nan=False)
    )


def canonical_json_bytes(value: Any) -> bytes:
    """Serialise the canonical JSON value and reject NaN/Infinity."""

    return (
        json.dumps(
            canonical_json_value(value),
            indent=2,
            sort_keys=True,
            allow_nan=False,
        ).encode("utf-8")
        + b"\n"
    )


def _format_frame_for_csv(frame: pd.DataFrame) -> pd.DataFrame:
    output = frame.copy()
    date_columns = {
        name
        for name in output.columns
        if name.endswith("_date")
        or name
        in {
            "trade_date",
            "expiry_date",
            "test_date",
            "training_date",
            "training_start_date",
            "training_end_date",
        }
    }
    for name in sorted(date_columns):
        if name not in output:
            continue
        parsed = pd.to_datetime(output[name], errors="coerce")
        output[name] = parsed.dt.strftime("%Y-%m-%d").where(
            parsed.notna(), ""
        )
    return output


def csv_bytes(frame: pd.DataFrame) -> bytes:
    """Serialise a frame with stable dates, order, precision, and newlines."""

    return _format_frame_for_csv(frame).to_csv(
        index=False,
        lineterminator="\n",
        float_format="%.17g",
    ).encode("utf-8")


def dataframe_from_csv_bytes(payload: bytes) -> pd.DataFrame:
    """Read an in-memory checkpoint CSV."""

    return pd.read_csv(
        io.BytesIO(payload),
        low_memory=False,
        float_precision="round_trip",
    )


def run_fingerprint(run_identity: dict[str, Any]) -> str:
    """Hash every setting that must match to resume a run."""

    return sha256_bytes(canonical_json_bytes(run_identity))


def tree_hash(project_root: Path, path: Path) -> str:
    """Return the path-sensitive tree hash."""

    files = [path] if path.is_file() else sorted(
        item for item in path.rglob("*") if item.is_file()
    )
    if not files:
        raise FullRunV3Error(f"protected path has no files: {path}")
    digest = hashlib.sha256()
    for file_path in files:
        relative = file_path.relative_to(project_root).as_posix().encode()
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        digest.update(bytes.fromhex(sha256_file(file_path)))
    return digest.hexdigest()


def verify_protected_hashes(
    project_root: Path,
    expected: dict[str, str],
) -> dict[str, str]:
    """Raise if any protected path is modified or missing."""

    observed: dict[str, str] = {}
    for relative, expected_hash in expected.items():
        path = project_root / relative
        if not path.exists():
            raise FullRunV3Error(f"protected path is missing: {relative}")
        observed[relative] = tree_hash(project_root, path)
        if observed[relative] != expected_hash:
            raise FullRunV3Error(
                f"protected path changed: {relative}; expected "
                f"{expected_hash}, observed {observed[relative]}"
            )
    return observed


def _sample_identity_columns(frame: pd.DataFrame) -> list[str]:
    preferred = [
        "validated_v3_panel_row_number",
        "trade_date",
        "expiry_date",
        "option_type",
        "strike",
        "source_contract_id",
        "normalised_option_type",
        "selection_rank_within_option_type",
        "selection_rank_within_date",
        "selection_target_moneyness_percentile",
        "selection_target_maturity_percentile",
        "selection_distance",
        "within_date_liquidity_weight",
        "date_balanced_weight",
        "pooled_liquidity_weight",
    ]
    missing = sorted(set(preferred) - set(frame.columns))
    if missing:
        raise FullRunV3Error(
            f"calibration sample identity lacks columns: {missing}"
        )
    return preferred


def calibration_sample_identity_sha256(frame: pd.DataFrame) -> str:
    """Hash the selected contracts, ranks, and exact objective weights."""

    columns = _sample_identity_columns(frame)
    identity = frame[columns].sort_values(
        [
            "trade_date",
            "normalised_option_type",
            "selection_rank_within_option_type",
            "validated_v3_panel_row_number",
        ],
        kind="stable",
    )
    return sha256_bytes(csv_bytes(identity.reset_index(drop=True)))


def full_history_dates(panel: pd.DataFrame) -> tuple[pd.Timestamp, ...]:
    """Return and validate the 243 test dates."""

    eligible = eligible_v3_dates(panel)
    feasible = tuple(pd.Timestamp(value) for value in eligible[WINDOW_SIZE:])
    if len(feasible) != EXPECTED_FULL_DATE_COUNT:
        raise FullRunV3Error(
            f"expected 243 feasible dates, observed {len(feasible)}"
        )
    if (
        feasible[0] != EXPECTED_FIRST_DATE
        or feasible[-1] != EXPECTED_LAST_DATE
    ):
        raise FullRunV3Error(
            "full-history date range differs from 2022-09-01 through "
            "2024-03-28"
        )
    if any(later <= earlier for earlier, later in zip(feasible, feasible[1:])):
        raise FullRunV3Error("full-history dates are not strictly ordered")
    return feasible


def _validate_design(
    design: RollingDesign,
    *,
    expected_test_date: pd.Timestamp,
) -> None:
    sample = design.calibration_sample
    test = design.test_contracts
    if design.test_date != expected_test_date:
        raise FullRunV3Error("rolling design returned the wrong test date")
    if (
        len(design.training_dates) != WINDOW_SIZE
        or len(set(design.training_dates)) != WINDOW_SIZE
        or any(date >= design.test_date for date in design.training_dates)
    ):
        raise FullRunV3Error("rolling design is not exactly 60 prior dates")
    if len(sample) != WINDOW_SIZE * CONTRACTS_PER_TRAINING_DATE:
        raise FullRunV3Error("rolling calibration sample is not 600 rows")
    per_date = sample.groupby("trade_date").size()
    if len(per_date) != WINDOW_SIZE or not per_date.eq(10).all():
        raise FullRunV3Error("a training date does not contribute ten rows")
    per_type = sample.groupby(
        ["trade_date", "normalised_option_type"]
    ).size()
    if (
        not set(
            per_type.index.get_level_values("normalised_option_type")
        ).issubset({"call", "put"})
        or not per_type.eq(5).all()
        or len(per_type) != 2 * WINDOW_SIZE
    ):
        raise FullRunV3Error("training selection is not five CE and five PE")
    if sample.duplicated(list(ECONOMIC_KEY)).any():
        raise FullRunV3Error("calibration sample contains duplicates")
    if test.duplicated(list(ECONOMIC_KEY)).any():
        raise FullRunV3Error("test sample contains duplicates")
    if set(sample["validated_v3_panel_row_number"]).intersection(
        test["validated_v3_panel_row_number"]
    ):
        raise FullRunV3Error("calibration and test rows overlap")
    if not np.allclose(
        sample.groupby("trade_date")[
            "within_date_liquidity_weight"
        ].sum(),
        1.0,
        rtol=0.0,
        atol=1.0e-12,
    ):
        raise FullRunV3Error("within-date weights are not normalised")
    if not np.allclose(
        sample.groupby("trade_date")["date_balanced_weight"].sum(),
        1.0 / WINDOW_SIZE,
        rtol=0.0,
        atol=1.0e-12,
    ):
        raise FullRunV3Error("training dates do not have equal weight")
    if (
        not math.isclose(
            float(sample["pooled_liquidity_weight"].sum()),
            1.0,
            rel_tol=0.0,
            abs_tol=1.0e-12,
        )
        or not math.isclose(
            float(test["pooled_liquidity_weight"].sum()),
            1.0,
            rel_tol=0.0,
            abs_tol=1.0e-12,
        )
    ):
        raise FullRunV3Error("pooled weights are not normalised")


def build_full_history_plan(
    panel: pd.DataFrame,
) -> tuple[FullRunPlanEntry, ...]:
    """Validate every split and return the 243-date plan without writing."""

    entries: list[FullRunPlanEntry] = []
    eligible = eligible_v3_dates(panel)
    dates = full_history_dates(panel)
    selection_cache: dict[pd.Timestamp, pd.DataFrame] = {}
    for chunk_start in range(0, len(eligible), WINDOW_SIZE):
        chunk = eligible[chunk_start : chunk_start + WINDOW_SIZE]
        if len(chunk) < WINDOW_SIZE:
            chunk = eligible[-WINDOW_SIZE:]
        chunk_sample = select_calibration_sample(panel, tuple(chunk))
        for date, frame in chunk_sample.groupby("trade_date", sort=True):
            normalised_date = pd.Timestamp(date)
            if normalised_date in selection_cache:
                identity_columns = [
                    "validated_v3_panel_row_number",
                    "selection_rank_within_option_type",
                    "selection_rank_within_date",
                ]
                existing = selection_cache[normalised_date][
                    identity_columns
                ].sort_values(identity_columns, kind="stable")
                candidate = frame[identity_columns].sort_values(
                    identity_columns, kind="stable"
                )
                if not existing.reset_index(drop=True).equals(
                    candidate.reset_index(drop=True)
                ):
                    raise FullRunV3Error(
                        "date selection changed across cache chunks"
                    )
            else:
                selection_cache[normalised_date] = frame.copy()
    if set(selection_cache) != set(pd.Timestamp(value) for value in eligible):
        raise FullRunV3Error("selection cache omits an eligible date")

    test_total = 0
    for order, test_date in enumerate(dates, start=1):
        position = int(eligible.searchsorted(test_date, side="left"))
        training_dates = tuple(
            pd.Timestamp(value)
            for value in eligible[position - WINDOW_SIZE : position]
        )
        sample = pd.concat(
            [selection_cache[date] for date in training_dates],
            ignore_index=True,
        )
        sample = add_objective_weights(sample, training_dates)
        test_contracts = panel.loc[
            panel["trade_date"].eq(test_date)
        ].copy()
        test_contracts = add_objective_weights(
            test_contracts, (test_date,)
        )
        design = RollingDesign(
            test_date=test_date,
            training_dates=training_dates,
            calibration_sample=sample,
            test_contracts=test_contracts,
        )
        _validate_design(design, expected_test_date=test_date)
        test_total += len(design.test_contracts)
        entries.append(
            FullRunPlanEntry(
                test_date_order=order,
                test_date=test_date,
                training_start_date=design.training_dates[0],
                training_end_date=design.training_dates[-1],
                training_unique_dates=len(design.training_dates),
                training_observations=len(design.calibration_sample),
                test_observations=len(design.test_contracts),
                calibration_sample_identity_sha256=(
                    calibration_sample_identity_sha256(
                        design.calibration_sample
                    )
                ),
            )
        )
    if test_total != EXPECTED_FULL_TEST_CONTRACTS:
        raise FullRunV3Error(
            f"expected 13,544 full-history test rows, observed {test_total}"
        )
    return tuple(entries)


def plan_frame(entries: Sequence[FullRunPlanEntry]) -> pd.DataFrame:
    """Convert a plan to a DataFrame."""

    return pd.DataFrame.from_records([entry.to_dict() for entry in entries])


def checkpoint_directory_name(order: int, test_date: Any) -> str:
    """Return the canonical per-date checkpoint directory name."""

    if order < 1:
        raise ValueError("checkpoint order must be positive")
    return f"date_{order:03d}_{_iso_date(test_date)}"


def _write_exclusive_file(path: Path, payload: bytes) -> None:
    with path.open("xb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())


def _checkpoint_manifest(
    *,
    order: int,
    test_date: pd.Timestamp,
    fingerprint: str,
    previous_parameters: VGParameters | None,
    payloads: dict[str, bytes],
    metadata: dict[str, Any],
) -> dict[str, Any]:
    if set(payloads) != set(CHECKPOINT_PAYLOAD_NAMES):
        raise FullRunV3Error(
            "checkpoint payload set differs from the required schema"
        )
    return {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "test_date_order": order,
        "test_date": _iso_date(test_date),
        "run_fingerprint": fingerprint,
        "previous_warm_start": (
            None
            if previous_parameters is None
            else previous_parameters.to_dict()
        ),
        "payload_hashes_sha256": {
            name: sha256_bytes(payload)
            for name, payload in sorted(payloads.items())
        },
        "payload_sizes_bytes": {
            name: len(payload) for name, payload in sorted(payloads.items())
        },
        "metadata": metadata,
    }


def write_checkpoint_atomic(
    checkpoint_root: Path,
    *,
    order: int,
    test_date: pd.Timestamp,
    fingerprint: str,
    previous_parameters: VGParameters | None,
    payloads: dict[str, bytes],
    metadata: dict[str, Any],
) -> Path:
    """Write one date to a temporary directory, then atomically rename it."""

    if not checkpoint_root.is_dir():
        raise FullRunV3Error("checkpoint root is absent")
    target = checkpoint_root / checkpoint_directory_name(order, test_date)
    if target.exists():
        raise FullRunV3Error(
            f"refusing to overwrite completed checkpoint: {target.name}"
        )
    manifest = _checkpoint_manifest(
        order=order,
        test_date=test_date,
        fingerprint=fingerprint,
        previous_parameters=previous_parameters,
        payloads=payloads,
        metadata=metadata,
    )
    temporary = Path(
        tempfile.mkdtemp(
            prefix=f".{target.name}.tmp-",
            dir=checkpoint_root,
        )
    )
    for name, payload in sorted(payloads.items()):
        _write_exclusive_file(temporary / name, payload)
    _write_exclusive_file(
        temporary / "checkpoint_manifest.json",
        canonical_json_bytes(manifest),
    )
    if target.exists():
        raise FullRunV3Error(
            f"checkpoint appeared concurrently: {target.name}"
        )
    os.rename(temporary, target)
    return target


def _load_checkpoint_manifest(directory: Path) -> dict[str, Any]:
    path = directory / "checkpoint_manifest.json"
    if not path.is_file():
        raise FullRunV3Error(
            f"checkpoint manifest is missing: {directory.name}"
        )
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise FullRunV3Error(
            f"checkpoint manifest is corrupt: {directory.name}"
        ) from exc
    return manifest


def _verify_checkpoint_payloads(
    directory: Path,
    manifest: dict[str, Any],
) -> None:
    expected_hashes = manifest.get("payload_hashes_sha256")
    expected_sizes = manifest.get("payload_sizes_bytes")
    if (
        not isinstance(expected_hashes, dict)
        or set(expected_hashes) != set(CHECKPOINT_PAYLOAD_NAMES)
        or not isinstance(expected_sizes, dict)
        or set(expected_sizes) != set(CHECKPOINT_PAYLOAD_NAMES)
    ):
        raise FullRunV3Error(
            f"checkpoint payload manifest is malformed: {directory.name}"
        )
    visible_files = {
        item.name for item in directory.iterdir() if item.is_file()
    }
    expected_files = {
        *CHECKPOINT_PAYLOAD_NAMES,
        "checkpoint_manifest.json",
    }
    if visible_files != expected_files:
        raise FullRunV3Error(
            f"checkpoint file set is invalid: {directory.name}"
        )
    for name in CHECKPOINT_PAYLOAD_NAMES:
        path = directory / name
        if path.stat().st_size != int(expected_sizes[name]):
            raise FullRunV3Error(
                f"checkpoint size mismatch: {directory.name}/{name}"
            )
        if sha256_file(path) != expected_hashes[name]:
            raise FullRunV3Error(
                f"checkpoint hash mismatch: {directory.name}/{name}"
            )


def _parameters_from_checkpoint(directory: Path) -> VGParameters:
    try:
        frame = pd.read_csv(
            directory / "parameters.csv",
            float_precision="round_trip",
        )
    except Exception as exc:
        raise FullRunV3Error(
            f"checkpoint parameters are unreadable: {directory.name}"
        ) from exc
    if len(frame) != 1:
        raise FullRunV3Error(
            f"checkpoint must contain one parameter row: {directory.name}"
        )
    row = frame.iloc[0]
    try:
        return VGParameters(
            float(row["sigma"]),
            float(row["theta"]),
            float(row["nu"]),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise FullRunV3Error(
            f"checkpoint parameters are invalid: {directory.name}"
        ) from exc


def verify_single_checkpoint(
    directory: Path,
    *,
    order: int,
    expected_date: pd.Timestamp,
    fingerprint: str,
    previous_parameters: VGParameters | None,
) -> VerifiedCheckpoint:
    """Verify one checkpoint's identity, warm-start link, and payload hashes."""

    expected_name = checkpoint_directory_name(order, expected_date)
    if directory.name != expected_name:
        raise FullRunV3Error(
            "checkpoint date/order does not match the expected prefix"
        )
    manifest = _load_checkpoint_manifest(directory)
    if manifest.get("schema_version") != CHECKPOINT_SCHEMA_VERSION:
        raise FullRunV3Error(
            f"checkpoint schema mismatch: {directory.name}"
        )
    if (
        int(manifest.get("test_date_order", -1)) != order
        or manifest.get("test_date") != _iso_date(expected_date)
        or manifest.get("run_fingerprint") != fingerprint
    ):
        raise FullRunV3Error(
            f"checkpoint identity mismatch: {directory.name}"
        )
    expected_previous = (
        None
        if previous_parameters is None
        else previous_parameters.to_dict()
    )
    if manifest.get("previous_warm_start") != expected_previous:
        raise FullRunV3Error(
            f"checkpoint warm-start chain mismatch: {directory.name}"
        )
    _verify_checkpoint_payloads(directory, manifest)
    parameters = _parameters_from_checkpoint(directory)
    return VerifiedCheckpoint(
        test_date_order=order,
        test_date=pd.Timestamp(expected_date),
        directory=directory,
        manifest=manifest,
        parameters=parameters,
    )


def load_contiguous_checkpoint_prefix(
    checkpoint_root: Path,
    expected_dates: Sequence[pd.Timestamp],
    fingerprint: str,
) -> tuple[VerifiedCheckpoint, ...]:
    """Verify hashes and return only an exact contiguous date prefix."""

    if not checkpoint_root.is_dir():
        raise FullRunV3Error("checkpoint root is absent")
    discovered: list[tuple[int, pd.Timestamp, Path]] = []
    for item in checkpoint_root.iterdir():
        if not item.is_dir() or item.name.startswith("."):
            continue
        match = _CHECKPOINT_DIRECTORY_PATTERN.fullmatch(item.name)
        if match is None:
            raise FullRunV3Error(
                f"unexpected checkpoint directory: {item.name}"
            )
        discovered.append(
            (
                int(match.group("order")),
                pd.Timestamp(match.group("date")),
                item,
            )
        )
    discovered.sort(key=lambda value: value[0])
    orders = [value[0] for value in discovered]
    if orders != list(range(1, len(discovered) + 1)):
        raise FullRunV3Error(
            "checkpoints are not an exact contiguous prefix"
        )
    if len(discovered) > len(expected_dates):
        raise FullRunV3Error("checkpoint prefix exceeds expected dates")

    verified: list[VerifiedCheckpoint] = []
    previous: VGParameters | None = None
    for order, date, directory in discovered:
        expected_date = pd.Timestamp(expected_dates[order - 1])
        if date != expected_date:
            raise FullRunV3Error(
                "checkpoint date/order does not match the expected prefix"
            )
        checkpoint = verify_single_checkpoint(
            directory,
            order=order,
            expected_date=expected_date,
            fingerprint=fingerprint,
            previous_parameters=previous,
        )
        verified.append(checkpoint)
        previous = checkpoint.parameters
    return tuple(verified)


def recover_previous_warm_start(
    checkpoints: Sequence[VerifiedCheckpoint],
) -> VGParameters | None:
    """Return the previous date's accepted estimate when resuming."""

    return None if not checkpoints else checkpoints[-1].parameters


def initialise_checkpoint_run(
    checkpoint_root: Path,
    *,
    run_identity: dict[str, Any],
    validation: ForwardVGValidationRun,
) -> None:
    """Create the run-level checkpoint metadata and validation files atomically."""

    canonical_identity = canonical_json_value(run_identity)
    if not isinstance(canonical_identity, dict):
        raise FullRunV3Error("run identity must be a JSON object")
    if checkpoint_root.exists():
        raise FullRunV3Error(
            "checkpoint root already exists; use explicit resume mode"
        )
    checkpoint_root.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(
        tempfile.mkdtemp(
            prefix=f".{checkpoint_root.name}.tmp-",
            dir=checkpoint_root.parent,
        )
    )
    validation_payloads = {
        RUN_VALIDATION_PAYLOAD_NAMES[0]: csv_bytes(
            validation.validation_grid
        ),
        RUN_VALIDATION_PAYLOAD_NAMES[1]: csv_bytes(
            validation.convergence
        ),
        RUN_VALIDATION_PAYLOAD_NAMES[2]: csv_bytes(
            validation.configuration_summary
        ),
    }
    for name, payload in validation_payloads.items():
        _write_exclusive_file(temporary / name, payload)
    manifest = {
        "schema_version": RUN_SCHEMA_VERSION,
        "run_created_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "run_fingerprint": run_fingerprint(canonical_identity),
        "run_identity": canonical_identity,
        "validation_payload_hashes_sha256": {
            name: sha256_bytes(payload)
            for name, payload in sorted(validation_payloads.items())
        },
    }
    _write_exclusive_file(
        temporary / "run_manifest.json",
        canonical_json_bytes(manifest),
    )
    if checkpoint_root.exists():
        raise FullRunV3Error("checkpoint root appeared concurrently")
    os.rename(temporary, checkpoint_root)


def verify_checkpoint_run(
    checkpoint_root: Path,
    run_identity: dict[str, Any],
) -> dict[str, Any]:
    """Verify the run identity and numerical-validation files."""

    path = checkpoint_root / "run_manifest.json"
    if not path.is_file():
        raise FullRunV3Error("run manifest is missing")
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise FullRunV3Error("run manifest is corrupt") from exc
    canonical_identity = canonical_json_value(run_identity)
    if not isinstance(canonical_identity, dict):
        raise FullRunV3Error("run identity must be a JSON object")
    fingerprint = run_fingerprint(canonical_identity)
    if (
        manifest.get("schema_version") != RUN_SCHEMA_VERSION
        or manifest.get("run_fingerprint") != fingerprint
        or manifest.get("run_identity") != canonical_identity
    ):
        raise FullRunV3Error(
            "run manifest does not match current inputs/configuration/code"
        )
    hashes = manifest.get("validation_payload_hashes_sha256")
    if not isinstance(hashes, dict) or set(hashes) != set(
        RUN_VALIDATION_PAYLOAD_NAMES
    ):
        raise FullRunV3Error("run validation hash manifest is malformed")
    for name, expected in hashes.items():
        path = checkpoint_root / name
        if not path.is_file() or sha256_file(path) != expected:
            raise FullRunV3Error(
                f"run validation artifact hash mismatch: {name}"
            )
    return manifest


@contextlib.contextmanager
def exclusive_run_lock(lock_path: Path) -> Iterator[None]:
    """Hold an advisory lock for the process; it is released if the process exits."""

    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+b") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise FullRunV3Error(
                "another Standard VG v3 full runner holds the lock"
            ) from exc
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _oracle_subset_indices(frame: pd.DataFrame) -> list[Any]:
    ranked = frame.sort_values(
        [
            "log_forward_moneyness_futures_close",
            "normalised_option_type",
            "expiry_date",
            "strike",
            "source_contract_id",
        ],
        kind="stable",
    )
    number = min(ORACLE_CONTRACTS_PER_TEST_DATE, len(ranked))
    positions = np.linspace(0, len(ranked) - 1, number, dtype=int)
    return list(ranked.iloc[np.unique(positions)].index)


def _add_oracle_checks(
    priced: pd.DataFrame,
    parameters: VGParameters,
    oracle_config: OracleConfig,
) -> pd.DataFrame:
    checked = priced.copy()
    checked["oracle_selected"] = False
    checked["oracle_selection_rank"] = pd.array(
        [pd.NA] * len(checked), dtype="Int64"
    )
    checked["oracle_price"] = np.nan
    checked["cos_oracle_signed_difference"] = np.nan
    checked["cos_oracle_absolute_difference"] = np.nan
    checked["oracle_success"] = pd.array(
        [pd.NA] * len(checked), dtype="boolean"
    )
    checked["oracle_failure"] = ""
    diagnostic_names = (
        "alpha",
        "damping_moment_order",
        "damping_moment_margin",
        "directly_integrated_side",
        "integration_mode",
        "estimated_integral_error",
        "function_evaluations",
        "subintervals",
        "fourier_cycles",
        "bound_correction",
    )
    for name in diagnostic_names:
        checked[f"oracle_{name}"] = (
            ""
            if name in {"directly_integrated_side", "integration_mode"}
            else np.nan
        )
    for rank, index in enumerate(_oracle_subset_indices(checked), start=1):
        row = checked.loc[index]
        try:
            price, diagnostics = carr_madan_forward_vg_price(
                float(row["pricing_forward_futures_close"]),
                float(row["strike"]),
                float(row["years_to_expiry"]),
                float(row["india_rate_continuous"]),
                row["option_type"],
                parameters.sigma,
                parameters.theta,
                parameters.nu,
                config=oracle_config,
                return_diagnostics=True,
            )
        except (VGPricingError, ValueError) as exc:
            raise FullRunV3Error(
                "adaptive forward oracle failed on selected contract "
                f"{row['source_contract_id']}: {exc}"
            ) from exc
        difference = float(row["model_price"]) - float(price)
        checked.at[index, "oracle_selected"] = True
        checked.at[index, "oracle_selection_rank"] = rank
        checked.at[index, "oracle_price"] = float(price)
        checked.at[index, "cos_oracle_signed_difference"] = difference
        checked.at[index, "cos_oracle_absolute_difference"] = abs(difference)
        checked.at[index, "oracle_success"] = True
        for name, value in diagnostics.to_dict().items():
            checked.at[index, f"oracle_{name}"] = value
    selected = checked.loc[checked["oracle_selected"]]
    if len(selected) != min(ORACLE_CONTRACTS_PER_TEST_DATE, len(checked)):
        raise FullRunV3Error("oracle subset has the wrong size")
    if not selected["oracle_success"].astype(bool).all():
        raise FullRunV3Error("oracle subset contains a failure")
    maximum = float(selected["cos_oracle_absolute_difference"].max())
    if not math.isfinite(maximum) or maximum > COS_ORACLE_TOLERANCE:
        raise FullRunV3Error(
            f"full-run COS/oracle disagreement is {maximum:.16g}"
        )
    return checked


def _parameter_record(
    test_date: pd.Timestamp,
    training_dates: tuple[pd.Timestamp, ...],
    test_observations: int,
    result: Any,
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "test_date": test_date,
        **result.parameters.to_dict(),
        "convergence": True,
        "training_start_date": training_dates[0],
        "training_end_date": training_dates[-1],
        "training_unique_dates": len(training_dates),
        "training_observations": result.metrics.observations,
        "test_observations": test_observations,
        "selected_start_index": result.selected_start_index,
        "optimizer_message": result.optimiser_message,
        "iterations": result.iterations,
        "function_evaluations": result.function_evaluations,
        "runtime_seconds": result.runtime_seconds,
        "admissibility_margin": result.admissibility_margin,
        "calibration_date_balanced_lwrmse": (
            result.metrics.date_balanced_lwrmse
        ),
        "calibration_pooled_lwrmse": result.metrics.pooled_lwrmse,
        "calibration_rmse": result.metrics.rmse,
        "calibration_mae": result.metrics.mae,
        "calibration_mean_signed_error": result.metrics.mean_signed_error,
        "maximum_calibration_bound_violation": (
            result.maximum_bound_violation
        ),
        "maximum_calibration_parity_residual": (
            result.maximum_parity_residual
        ),
        **result.parameter_boundary_flags,
    }
    record.update(
        {
            f"cos_{key}": value
            for key, value in result.pricing_diagnostics.to_dict().items()
        }
    )
    return record


def _daily_record(
    test_date: pd.Timestamp,
    metrics: Any,
    priced: pd.DataFrame,
) -> dict[str, Any]:
    oracle = priced.loc[priced["oracle_selected"]]
    return {
        "test_date": test_date,
        "convergence": True,
        **metrics.to_dict(),
        "maximum_bound_violation": float(
            priced["model_price_bound_violation"].max()
        ),
        "maximum_parity_residual": float(
            priced["put_call_parity_residual"].max()
        ),
        "oracle_contracts": int(len(oracle)),
        "maximum_cos_oracle_absolute_error": float(
            oracle["cos_oracle_absolute_difference"].max()
        ),
    }


def execute_full_run_date(
    panel: pd.DataFrame,
    *,
    test_date_order: int,
    test_date: pd.Timestamp,
    calibration_config: CalibrationConfigV3,
    oracle_config: OracleConfig,
    previous_parameters: VGParameters | None,
) -> DateExecutionResult:
    """Calibrate, price, validate, and serialise exactly one planned date."""

    total_start = time.perf_counter()
    design = build_rolling_design(panel, test_date)
    _validate_design(design, expected_test_date=test_date)
    sample_identity = calibration_sample_identity_sha256(
        design.calibration_sample
    )
    calibration_start = time.perf_counter()
    result = calibrate_standard_vg_v3(
        design.calibration_sample,
        config=calibration_config,
        previous=previous_parameters,
    )
    calibration_seconds = time.perf_counter() - calibration_start

    date_positions = {
        date: position
        for position, date in enumerate(design.training_dates, start=1)
    }
    fitted = result.fitted_sample.copy()
    fitted.insert(0, "test_date", test_date)
    fitted.insert(1, "test_date_order", test_date_order)
    fitted["training_date_position"] = fitted["trade_date"].map(
        date_positions
    )
    if fitted["training_date_position"].isna().any():
        raise FullRunV3Error("fitted row has no training-date position")

    diagnostics = result.multistart_diagnostics.copy()
    diagnostics.insert(0, "test_date", test_date)
    diagnostics.insert(1, "test_date_order", test_date_order)
    pricing_start = time.perf_counter()
    priced = price_standard_vg_v3(
        design.test_contracts,
        result.parameters,
        cos_config=calibration_config.cos_config,
    )
    priced = add_price_identity_checks(
        priced,
        result.parameters,
        cos_config=calibration_config.cos_config,
        parity_tolerance=calibration_config.parity_tolerance,
    )
    priced = _add_oracle_checks(priced, result.parameters, oracle_config)
    priced.insert(0, "test_date", test_date)
    priced.insert(1, "test_date_order", test_date_order)
    pricing_seconds = time.perf_counter() - pricing_start

    if set(
        priced["validated_v3_panel_row_number"]
    ).intersection(fitted["validated_v3_panel_row_number"]):
        raise FullRunV3Error("test row entered calibration")
    metrics = calculate_error_metrics_v3(priced)
    parameter_frame = pd.DataFrame.from_records(
        [
            {
                "test_date_order": test_date_order,
                **_parameter_record(
                    test_date,
                    design.training_dates,
                    len(priced),
                    result,
                ),
            }
        ]
    )
    daily_frame = pd.DataFrame.from_records(
        [
            {
                "test_date_order": test_date_order,
                **_daily_record(test_date, metrics, priced),
            }
        ]
    )
    training_frame = pd.DataFrame.from_records(
        [
            {
                "test_date": test_date,
                "test_date_order": test_date_order,
                "training_date": training_date,
                "training_date_position": position,
                "calendar_days_before_test": (
                    test_date - training_date
                ).days,
            }
            for position, training_date in enumerate(
                design.training_dates, start=1
            )
        ]
    )
    if parameter_frame[list(PARAMETER_BOUNDARY_COLUMNS)].any(axis=None):
        raise FullRunV3Error("chosen parameter hit a configured boundary")
    if (
        len(fitted) != 600
        or len(training_frame) != 60
        or (training_frame["training_date"] >= test_date).any()
    ):
        raise FullRunV3Error("saved per-date rolling design is invalid")
    if not np.array_equal(
        priced["market_price"].to_numpy(dtype=float),
        priced["close_price"].to_numpy(dtype=float),
    ):
        raise FullRunV3Error("full-run target is not exactly close_price")
    if not np.allclose(
        priced["pricing_error"],
        priced["model_price"] - priced["market_price"],
        rtol=0.0,
        atol=0.0,
    ):
        raise FullRunV3Error("saved signed pricing error is inconsistent")
    if diagnostics["chosen"].sum() != 1 or not diagnostics.loc[
        diagnostics["chosen"], "accepted"
    ].astype(bool).all():
        raise FullRunV3Error("multistart winner is not uniquely accepted")
    accepted = diagnostics.loc[diagnostics["accepted"]].sort_values(
        ["validated_objective", "start_index"], kind="stable"
    )
    if int(accepted.iloc[0]["start_index"]) != result.selected_start_index:
        raise FullRunV3Error("multistart winner is not the minimum objective")

    total_seconds = time.perf_counter() - total_start
    runtime_frame = pd.DataFrame.from_records(
        [
            {
                "test_date_order": test_date_order,
                "test_date": test_date,
                "calibration_runtime_seconds": calibration_seconds,
                "test_pricing_and_oracle_runtime_seconds": pricing_seconds,
                "total_date_runtime_seconds": total_seconds,
            }
        ]
    )
    payloads = {
        "parameters.csv": csv_bytes(parameter_frame),
        "pricing.csv": csv_bytes(priced),
        "daily_metrics.csv": csv_bytes(daily_frame),
        "training_dates.csv": csv_bytes(training_frame),
        "calibration_sample.csv": csv_bytes(fitted),
        "multistart_diagnostics.csv": csv_bytes(diagnostics),
        "date_runtime.csv": csv_bytes(runtime_frame),
    }
    metadata = {
        "test_date_order": test_date_order,
        "test_date": _iso_date(test_date),
        "training_dates": [
            _iso_date(value) for value in design.training_dates
        ],
        "training_observations": len(fitted),
        "test_observations": len(priced),
        "calibration_sample_identity_sha256": sample_identity,
        "selected_parameters": result.parameters.to_dict(),
        "chosen_objective": result.metrics.date_balanced_lwrmse,
        "runtime_seconds": {
            "calibration": calibration_seconds,
            "test_pricing_and_oracle": pricing_seconds,
            "total_date": total_seconds,
        },
    }
    return DateExecutionResult(
        test_date_order=test_date_order,
        test_date=test_date,
        parameters=result.parameters,
        payloads=payloads,
        metadata=metadata,
    )


def _assert_close(
    observed: Any,
    expected: Any,
    *,
    label: str,
    tolerance: float = 2.0e-15,
) -> None:
    if not np.isclose(
        float(observed),
        float(expected),
        rtol=0.0,
        atol=tolerance,
    ):
        raise FullRunV3Error(f"checkpoint semantic mismatch: {label}")


def verify_checkpoint_semantics(
    checkpoint: VerifiedCheckpoint,
    panel: pd.DataFrame,
    calibration_config: CalibrationConfigV3,
) -> None:
    """Rebuild the split for a checkpoint and validate its contents."""

    directory = checkpoint.directory
    design = build_rolling_design(panel, checkpoint.test_date)
    _validate_design(design, expected_test_date=checkpoint.test_date)
    manifest_metadata = checkpoint.manifest.get("metadata")
    if not isinstance(manifest_metadata, dict):
        raise FullRunV3Error("checkpoint metadata is malformed")
    expected_sample_hash = calibration_sample_identity_sha256(
        design.calibration_sample
    )
    if (
        manifest_metadata.get("calibration_sample_identity_sha256")
        != expected_sample_hash
    ):
        raise FullRunV3Error("checkpoint calibration-sample hash mismatch")

    try:
        parameters = pd.read_csv(
            directory / "parameters.csv",
            float_precision="round_trip",
        )
        pricing = pd.read_csv(
            directory / "pricing.csv",
            low_memory=False,
            float_precision="round_trip",
        )
        daily = pd.read_csv(
            directory / "daily_metrics.csv",
            float_precision="round_trip",
        )
        training = pd.read_csv(directory / "training_dates.csv")
        calibration = pd.read_csv(
            directory / "calibration_sample.csv",
            low_memory=False,
            float_precision="round_trip",
        )
        multistart = pd.read_csv(
            directory / "multistart_diagnostics.csv",
            float_precision="round_trip",
        )
        runtime = pd.read_csv(
            directory / "date_runtime.csv",
            float_precision="round_trip",
        )
    except Exception as exc:
        raise FullRunV3Error(
            f"checkpoint CSV is unreadable: {directory.name}"
        ) from exc
    frames = (
        parameters,
        pricing,
        daily,
        training,
        calibration,
        multistart,
        runtime,
    )
    if any(frame.empty for frame in frames):
        raise FullRunV3Error("checkpoint contains an empty required CSV")
    for frame in frames:
        numeric = frame.select_dtypes(include=[np.number])
        if not numeric.empty and np.isinf(
            numeric.to_numpy(dtype=float, na_value=np.nan)
        ).any():
            raise FullRunV3Error("checkpoint contains an infinite value")
    if len(parameters) != 1 or len(daily) != 1 or len(runtime) != 1:
        raise FullRunV3Error("checkpoint singleton CSV has the wrong size")
    if len(training) != 60 or len(calibration) != 600:
        raise FullRunV3Error("checkpoint rolling sample has the wrong size")
    expected_test_rows = len(design.test_contracts)
    if len(pricing) != expected_test_rows:
        raise FullRunV3Error("checkpoint test sample has the wrong size")
    order = checkpoint.test_date_order
    date_text = _iso_date(checkpoint.test_date)
    for frame in frames:
        if "test_date_order" in frame and not frame[
            "test_date_order"
        ].eq(order).all():
            raise FullRunV3Error("checkpoint test-date order is inconsistent")
        if "test_date" in frame and not pd.to_datetime(
            frame["test_date"]
        ).dt.strftime("%Y-%m-%d").eq(date_text).all():
            raise FullRunV3Error("checkpoint test date is inconsistent")
    expected_training = [_iso_date(value) for value in design.training_dates]
    observed_training = (
        training.sort_values("training_date_position")["training_date"]
        .astype(str)
        .tolist()
    )
    if observed_training != expected_training:
        raise FullRunV3Error("checkpoint training dates do not match design")
    if calibration.groupby("trade_date").size().ne(10).any():
        raise FullRunV3Error("checkpoint does not have ten rows per date")
    types = calibration.groupby(
        ["trade_date", "normalised_option_type"]
    ).size()
    if len(types) != 120 or not types.eq(5).all():
        raise FullRunV3Error("checkpoint does not have five CE and five PE")
    if calibration.duplicated(list(ECONOMIC_KEY)).any():
        raise FullRunV3Error("checkpoint calibration rows are duplicated")
    if pricing.duplicated(list(ECONOMIC_KEY)).any():
        raise FullRunV3Error("checkpoint test rows are duplicated")
    expected_test_ids = set(
        design.test_contracts["validated_v3_panel_row_number"]
    )
    observed_test_ids = set(pricing["validated_v3_panel_row_number"])
    if observed_test_ids != expected_test_ids:
        raise FullRunV3Error("checkpoint does not price every test contract")
    if set(calibration["validated_v3_panel_row_number"]).intersection(
        observed_test_ids
    ):
        raise FullRunV3Error("checkpoint calibration/test rows overlap")
    if calibration_sample_identity_sha256(calibration) != expected_sample_hash:
        raise FullRunV3Error(
            "checkpoint calibration identity differs from rebuilt design"
        )
    if not np.array_equal(
        pricing["market_price"].to_numpy(dtype=float),
        pricing["close_price"].to_numpy(dtype=float),
    ):
        raise FullRunV3Error("checkpoint target is not close_price")
    if not np.allclose(
        pricing["pricing_error"],
        pricing["model_price"] - pricing["market_price"],
        rtol=0.0,
        atol=2.0e-15,
    ):
        raise FullRunV3Error("checkpoint signed error is inconsistent")
    if (
        pricing["model_price_bound_violation"].max()
        > calibration_config.cos_config.bound_tolerance
        or pricing["put_call_parity_residual"].max()
        > calibration_config.parity_tolerance
    ):
        raise FullRunV3Error("checkpoint pricing identity check failed")
    selected_oracle = pricing.loc[pricing["oracle_selected"].astype(bool)]
    if (
        len(selected_oracle) != ORACLE_CONTRACTS_PER_TEST_DATE
        or not selected_oracle["oracle_success"].astype(bool).all()
        or selected_oracle["cos_oracle_absolute_difference"].max()
        > COS_ORACLE_TOLERANCE
    ):
        raise FullRunV3Error("checkpoint oracle validation failed")

    metrics = calculate_error_metrics_v3(pricing)
    for name, value in metrics.to_dict().items():
        _assert_close(
            daily.iloc[0][name],
            value,
            label=f"daily {name}",
        )
    calibration_metrics = calculate_error_metrics_v3(calibration)
    for output_name, metric_name in (
        ("calibration_date_balanced_lwrmse", "date_balanced_lwrmse"),
        ("calibration_pooled_lwrmse", "pooled_lwrmse"),
        ("calibration_rmse", "rmse"),
        ("calibration_mae", "mae"),
        ("calibration_mean_signed_error", "mean_signed_error"),
    ):
        _assert_close(
            parameters.iloc[0][output_name],
            getattr(calibration_metrics, metric_name),
            label=output_name,
        )
    parameter_values = VGParameters(
        float(parameters.iloc[0]["sigma"]),
        float(parameters.iloc[0]["theta"]),
        float(parameters.iloc[0]["nu"]),
    )
    if parameter_values != checkpoint.parameters:
        raise FullRunV3Error("checkpoint parameter reconstruction changed")
    bounds = calibration_config.parameter_bounds
    if not bounds.contains(parameter_values):
        raise FullRunV3Error("checkpoint chosen parameters are outside bounds")
    validate_vg_parameters(
        *parameter_values.as_array(),
        admissibility_buffer=bounds.admissibility_buffer,
    )
    expected_flags = bounds.boundary_flags(parameter_values)
    for name, value in expected_flags.items():
        if bool(parameters.iloc[0][name]) != value:
            raise FullRunV3Error("checkpoint boundary flag is inconsistent")
    if any(expected_flags.values()):
        raise FullRunV3Error("checkpoint chosen parameter hit a boundary")
    if (
        not multistart["optimizer_success"].astype(bool).any()
        or multistart["chosen"].astype(bool).sum() != 1
    ):
        raise FullRunV3Error("checkpoint multistart result is invalid")
    chosen = multistart.loc[multistart["chosen"].astype(bool)]
    if not chosen["accepted"].astype(bool).all():
        raise FullRunV3Error("checkpoint chosen endpoint was not accepted")
    accepted = multistart.loc[
        multistart["accepted"].astype(bool)
    ].sort_values(["validated_objective", "start_index"], kind="stable")
    if accepted.empty or int(accepted.iloc[0]["start_index"]) != int(
        chosen.iloc[0]["start_index"]
    ):
        raise FullRunV3Error("checkpoint multistart winner is incorrect")
    for parameter in ("sigma", "theta", "nu"):
        _assert_close(
            chosen.iloc[0][f"final_{parameter}"],
            getattr(parameter_values, parameter),
            label=f"chosen {parameter}",
            tolerance=5.0e-15,
        )


def concatenate_checkpoint_csvs(
    checkpoints: Sequence[VerifiedCheckpoint],
    payload_name: str,
) -> bytes:
    """Concatenate raw checkpoint CSV bodies without float re-parsing."""

    if payload_name not in CHECKPOINT_PAYLOAD_NAMES:
        raise ValueError(f"unknown checkpoint payload: {payload_name}")
    header: bytes | None = None
    bodies: list[bytes] = []
    for checkpoint in checkpoints:
        payload = (checkpoint.directory / payload_name).read_bytes()
        first_newline = payload.find(b"\n")
        if first_newline < 0:
            raise FullRunV3Error(
                f"checkpoint CSV has no header: {payload_name}"
            )
        candidate_header = payload[: first_newline + 1]
        if header is None:
            header = candidate_header
        elif candidate_header != header:
            raise FullRunV3Error(
                f"checkpoint CSV headers differ: {payload_name}"
            )
        bodies.append(payload[first_newline + 1 :])
    if header is None:
        raise FullRunV3Error("cannot aggregate an empty checkpoint set")
    return header + b"".join(bodies)


def _markdown_table(frame: pd.DataFrame) -> str:
    columns = list(frame.columns)
    header = "| " + " | ".join(columns) + " |"
    separator = "| " + " | ".join("---" for _ in columns) + " |"
    rows = [
        "| "
        + " | ".join(
            str(value).replace("|", "\\|") for value in row
        )
        + " |"
        for row in frame.itertuples(index=False, name=None)
    ]
    return "\n".join([header, separator, *rows])


def _full_report(
    *,
    parameters: pd.DataFrame,
    daily: pd.DataFrame,
    runtimes: pd.DataFrame,
    validation_summary: dict[str, Any],
    total_test_contracts: int,
) -> str:
    objective = pd.to_numeric(
        parameters["calibration_date_balanced_lwrmse"]
    )
    boundary_columns = [
        name for name in PARAMETER_BOUNDARY_COLUMNS if name in parameters
    ]
    boundary_dates = int(parameters[boundary_columns].any(axis=1).sum())
    convergence_failures = int((~parameters["convergence"].astype(bool)).sum())
    summary = pd.DataFrame.from_records(
        [
            {
                "test_dates": len(parameters),
                "test_contracts": total_test_contracts,
                "mean_daily_db_lwrmse": (
                    pd.to_numeric(daily["date_balanced_lwrmse"]).mean()
                ),
                "mean_daily_rmse": pd.to_numeric(daily["rmse"]).mean(),
                "mean_daily_mae": pd.to_numeric(daily["mae"]).mean(),
                "maximum_daily_db_lwrmse": (
                    pd.to_numeric(daily["date_balanced_lwrmse"]).max()
                ),
            }
        ]
    )
    display = summary.copy()
    for column in display.columns:
        if column not in {"test_dates", "test_contracts"}:
            display[column] = display[column].map(
                lambda value: f"{value:.10g}"
            )
    total_runtime = float(
        pd.to_numeric(runtimes["total_date_runtime_seconds"]).sum()
    )
    return (
        "# Standard VG v3 full-history rolling experiment\n\n"
        "This report is produced only after every one of the 243 atomic "
        "date checkpoints passes hash and semantic verification.\n\n"
        "## Convention and information set\n\n"
        "Pricing uses the exact same-date/same-expiry NSE USD/INR futures "
        "close as `F`, India continuously compounded rate as "
        "`D=exp(-r_d*T)`, and `C-P=D*(F-K)`. FBIL spot, the US rate and the "
        "rate-implied forward are diagnostics/state provenance and do not "
        "enter Standard VG v3 prices. The target is "
        "`market_price=close_price`.\n\n"
        "This is rolling out-of-sample conditional pricing. Each parameter "
        "estimate uses exactly ten selected contracts from each of the 60 "
        "preceding eligible dates. Same-day liquidity determines the "
        "conditional pricing universe, tie-breaking, and within-date "
        "weights; this is not described as a fully ex-ante trading forecast. "
        "All primary contracts on the test date are evaluated.\n\n"
        "## Numerical configuration\n\n"
        f"- COS terms: {validation_summary['selected_terms']}\n"
        f"- COS truncation L: {validation_summary['selected_truncation_l']}\n"
        "- Maximum validation COS/oracle error: "
        f"{validation_summary['maximum_cos_oracle_absolute_error']:.12g}\n"
        "- Maximum validation higher-N difference: "
        f"{validation_summary['maximum_difference_vs_n16384_same_l']:.12g}\n"
        "- Maximum validation wider-L difference: "
        f"{validation_summary['maximum_difference_vs_same_n_wider_l']:.12g}\n"
        "- Maximum validation parity residual: "
        f"{validation_summary['maximum_parity_residual']:.12g}\n"
        "- Maximum validation bound violation: "
        f"{validation_summary['maximum_bound_violation']:.12g}\n\n"
        "## Full-history summary\n\n"
        f"{_markdown_table(display)}\n\n"
        f"- Date range: {_iso_date(parameters['test_date'].iloc[0])} through "
        f"{_iso_date(parameters['test_date'].iloc[-1])}\n"
        f"- Calibration objective range: {objective.min():.12g} through "
        f"{objective.max():.12g}\n"
        f"- Optimiser/convergence failures: {convergence_failures}\n"
        f"- Chosen parameter-boundary dates: {boundary_dates}\n"
        f"- Sum of recorded per-date runtimes: {total_runtime:.3f} seconds\n"
        f"- Signed-error convention: `{SIGNED_ERROR_CONVENTION}`\n\n"
        "The checkpoint directory is retained. This report makes no claim "
        "about SDC-VG, other models, hedging, or statistical comparisons.\n"
    )


def build_final_payloads(
    checkpoint_root: Path,
    checkpoints: Sequence[VerifiedCheckpoint],
    *,
    run_manifest: dict[str, Any],
) -> tuple[dict[str, bytes], dict[str, Any]]:
    """Build the final outputs from verified checkpoints."""

    if len(checkpoints) != EXPECTED_FULL_DATE_COUNT:
        raise FullRunV3Error("finalisation requires all 243 checkpoints")
    mapping = {
        "standard_vg_v3_full_parameters.csv": "parameters.csv",
        "standard_vg_v3_full_pricing.csv": "pricing.csv",
        "standard_vg_v3_full_daily_metrics.csv": "daily_metrics.csv",
        "standard_vg_v3_full_training_dates.csv": "training_dates.csv",
        "standard_vg_v3_full_calibration_samples.csv": (
            "calibration_sample.csv"
        ),
        "standard_vg_v3_full_multistart_diagnostics.csv": (
            "multistart_diagnostics.csv"
        ),
        "standard_vg_v3_full_date_runtimes.csv": "date_runtime.csv",
    }
    payloads = {
        output_name: concatenate_checkpoint_csvs(
            checkpoints, checkpoint_name
        )
        for output_name, checkpoint_name in mapping.items()
    }
    for name in RUN_VALIDATION_PAYLOAD_NAMES:
        payloads[name] = (checkpoint_root / name).read_bytes()

    parameters = dataframe_from_csv_bytes(
        payloads["standard_vg_v3_full_parameters.csv"]
    )
    pricing = dataframe_from_csv_bytes(
        payloads["standard_vg_v3_full_pricing.csv"]
    )
    daily = dataframe_from_csv_bytes(
        payloads["standard_vg_v3_full_daily_metrics.csv"]
    )
    training = dataframe_from_csv_bytes(
        payloads["standard_vg_v3_full_training_dates.csv"]
    )
    calibration = dataframe_from_csv_bytes(
        payloads["standard_vg_v3_full_calibration_samples.csv"]
    )
    multistart = dataframe_from_csv_bytes(
        payloads["standard_vg_v3_full_multistart_diagnostics.csv"]
    )
    runtimes = dataframe_from_csv_bytes(
        payloads["standard_vg_v3_full_date_runtimes.csv"]
    )
    if (
        len(parameters) != EXPECTED_FULL_DATE_COUNT
        or len(daily) != EXPECTED_FULL_DATE_COUNT
        or len(runtimes) != EXPECTED_FULL_DATE_COUNT
        or len(pricing) != EXPECTED_FULL_TEST_CONTRACTS
        or len(training) != EXPECTED_FULL_DATE_COUNT * WINDOW_SIZE
        or len(calibration)
        != EXPECTED_FULL_DATE_COUNT
        * WINDOW_SIZE
        * CONTRACTS_PER_TRAINING_DATE
    ):
        raise FullRunV3Error("final aggregate row counts are invalid")
    if (
        parameters["test_date"].duplicated().any()
        or pricing["validated_v3_panel_row_number"].duplicated().any()
        or training.groupby("test_date").size().ne(60).any()
        or calibration.groupby("test_date").size().ne(600).any()
        or multistart.groupby("test_date")["chosen"].sum().ne(1).any()
    ):
        raise FullRunV3Error("final aggregate uniqueness is invalid")
    if not np.array_equal(
        pricing["market_price"].to_numpy(dtype=float),
        pricing["close_price"].to_numpy(dtype=float),
    ):
        raise FullRunV3Error("final target is not close_price")
    if not np.allclose(
        pricing["pricing_error"],
        pricing["model_price"] - pricing["market_price"],
        rtol=0.0,
        atol=2.0e-15,
    ):
        raise FullRunV3Error("final signed errors are inconsistent")

    run_identity = run_manifest["run_identity"]
    config = {
        "schema_version": FINAL_SCHEMA_VERSION,
        "run_fingerprint": run_manifest["run_fingerprint"],
        "run_created_timestamp_utc": run_manifest[
            "run_created_timestamp_utc"
        ],
        "run_identity": run_identity,
        "checkpoint_schema_version": CHECKPOINT_SCHEMA_VERSION,
        "checkpoint_directory_retained": (
            run_identity["checkpointing"]["root"]
        ),
        "expected_test_dates": run_identity["expected_test_dates"],
        "completed_test_dates": [
            _iso_date(value) for value in parameters["test_date"]
        ],
        "observed_counts": {
            "test_dates": len(parameters),
            "test_contracts": len(pricing),
            "training_date_records": len(training),
            "calibration_sample_records": len(calibration),
            "multistart_records": len(multistart),
        },
        "total_recorded_runtime_seconds": float(
            pd.to_numeric(
                runtimes["total_date_runtime_seconds"]
            ).sum()
        ),
    }
    config_name = "standard_vg_v3_full_config.json"
    payloads[config_name] = canonical_json_bytes(config)
    report_name = "standard_vg_v3_full_report.md"
    payloads[report_name] = _full_report(
        parameters=parameters,
        daily=daily,
        runtimes=runtimes,
        validation_summary=run_identity["numerical_validation_summary"],
        total_test_contracts=len(pricing),
    ).encode("utf-8")
    checkpoint_manifest_hashes = {
        checkpoint.directory.name: sha256_file(
            checkpoint.directory / "checkpoint_manifest.json"
        )
        for checkpoint in checkpoints
    }
    final_manifest = {
        "schema_version": FINAL_SCHEMA_VERSION,
        "run_fingerprint": run_manifest["run_fingerprint"],
        "output_hashes_sha256": {
            name: sha256_bytes(payload)
            for name, payload in sorted(payloads.items())
        },
        "output_sizes_bytes": {
            name: len(payload) for name, payload in sorted(payloads.items())
        },
        "checkpoint_manifest_hashes_sha256": (
            checkpoint_manifest_hashes
        ),
        "manifest_self_hash_note": (
            "the manifest cannot recursively contain its own SHA-256"
        ),
    }
    return payloads, final_manifest


def finalise_full_results_atomic(
    checkpoint_root: Path,
    final_output_directory: Path,
    checkpoints: Sequence[VerifiedCheckpoint],
    *,
    run_manifest: dict[str, Any],
) -> None:
    """Write the final outputs to a staging directory, verify them, then rename atomically."""

    if final_output_directory.exists():
        raise FullRunV3Error(
            f"refusing to overwrite final output: {final_output_directory}"
        )
    payloads, manifest = build_final_payloads(
        checkpoint_root,
        checkpoints,
        run_manifest=run_manifest,
    )
    temporary = Path(
        tempfile.mkdtemp(
            prefix=f".{final_output_directory.name}.tmp-",
            dir=final_output_directory.parent,
        )
    )
    for name, payload in sorted(payloads.items()):
        _write_exclusive_file(temporary / name, payload)
    _write_exclusive_file(
        temporary / "standard_vg_v3_full_manifest.json",
        canonical_json_bytes(manifest),
    )
    for name, expected in manifest["output_hashes_sha256"].items():
        if sha256_file(temporary / name) != expected:
            raise FullRunV3Error(
                f"final staging hash mismatch: {name}"
            )
    if final_output_directory.exists():
        raise FullRunV3Error("final output appeared concurrently")
    os.rename(temporary, final_output_directory)


def validate_final_output_manifest(final_output_directory: Path) -> None:
    """Verify all final output files against their manifest."""

    path = (
        final_output_directory / "standard_vg_v3_full_manifest.json"
    )
    if not path.is_file():
        raise FullRunV3Error("final output manifest is missing")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != FINAL_SCHEMA_VERSION:
        raise FullRunV3Error("final output manifest schema mismatch")
    for name, expected in manifest["output_hashes_sha256"].items():
        artifact = final_output_directory / name
        if not artifact.is_file() or sha256_file(artifact) != expected:
            raise FullRunV3Error(f"final output hash mismatch: {name}")


__all__ = [
    "CHECKPOINT_PAYLOAD_NAMES",
    "CHECKPOINT_SCHEMA_VERSION",
    "DateExecutionResult",
    "EXPECTED_FIRST_DATE",
    "EXPECTED_FULL_DATE_COUNT",
    "EXPECTED_FULL_TEST_CONTRACTS",
    "EXPECTED_LAST_DATE",
    "FINAL_SCHEMA_VERSION",
    "FullRunPlanEntry",
    "FullRunV3Error",
    "PARAMETER_BOUNDARY_COLUMNS",
    "RUN_SCHEMA_VERSION",
    "VerifiedCheckpoint",
    "build_final_payloads",
    "build_full_history_plan",
    "calibration_sample_identity_sha256",
    "canonical_json_bytes",
    "canonical_json_value",
    "checkpoint_directory_name",
    "concatenate_checkpoint_csvs",
    "csv_bytes",
    "exclusive_run_lock",
    "execute_full_run_date",
    "finalise_full_results_atomic",
    "full_history_dates",
    "initialise_checkpoint_run",
    "load_contiguous_checkpoint_prefix",
    "plan_frame",
    "recover_previous_warm_start",
    "run_fingerprint",
    "sha256_bytes",
    "sha256_file",
    "tree_hash",
    "validate_final_output_manifest",
    "verify_checkpoint_run",
    "verify_checkpoint_semantics",
    "verify_protected_hashes",
    "verify_single_checkpoint",
    "write_checkpoint_atomic",
]
