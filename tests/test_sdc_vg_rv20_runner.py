"""Tests for the resumable SDC-VG-RV20 runner."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest

import options_study.models.sdc_vg_rv20_run as run_module
from options_study.models.experiment_design_v3 import ValidatedV3Columns
from options_study.models.sdc_vg_rv20 import (
    SDCCalibrationConfig,
    SDCVGRV20Error,
    SDCVGParameters,
)
from options_study.models.sdc_vg_rv20_run import (
    SDC_CHECKPOINT_PAYLOAD_NAMES,
    VerifiedStandardDependency,
    checkpoint_directory_name,
    cluster_optimised_endpoints,
    finalise_sdc_results_atomic,
    initialise_sdc_checkpoint_run,
    load_sdc_contiguous_checkpoint_prefix,
    select_production_candidate,
    verify_sdc_checkpoint_run,
    verify_standard_full_dependency,
    write_sdc_checkpoint_atomic,
)
from options_study.models.standard_vg_v2 import VGParameters
from options_study.models.standard_vg_v3_run import (
    CHECKPOINT_PAYLOAD_NAMES,
    FINAL_SCHEMA_VERSION,
    FullRunPlanEntry,
    canonical_json_bytes,
    sha256_bytes,
    sha256_file,
    write_checkpoint_atomic,
)

from options_study.paths import PROJECT_ROOT  # noqa: E402
DATES = tuple(pd.date_range("2024-01-01", periods=3, freq="D"))
FINGERPRINT = "f" * 64


def _load_runner() -> ModuleType:
    path = PROJECT_ROOT / "scripts/run_sdc_vg_rv20_full.py"
    spec = importlib.util.spec_from_file_location("_sdc_full_runner", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("could not load SDC full runner")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _payloads(value: int = 1) -> dict[str, bytes]:
    return {
        name: f"value\n{value}\n".encode()
        for name in SDC_CHECKPOINT_PAYLOAD_NAMES
    }


def _write_sdc(
    root: Path,
    order: int,
    parameters: SDCVGParameters,
    previous: SDCVGParameters | None,
) -> Path:
    return write_sdc_checkpoint_atomic(
        root,
        order=order,
        test_date=DATES[order - 1],
        fingerprint=FINGERPRINT,
        parameters=parameters,
        previous_parameters=previous,
        payloads=_payloads(order),
        metadata={"order": order},
    )


def _objective_sample() -> pd.DataFrame:
    columns = ValidatedV3Columns()
    return pd.DataFrame(
        {
            columns.forward: [80.0, 80.0],
            columns.strike: [79.0, 81.0],
            columns.maturity: [0.1, 0.2],
            columns.domestic_rate: [0.05, 0.05],
            columns.option_type: ["call", "put"],
            columns.market_price: [1.2, 1.3],
            columns.lagged_rv20: [0.05, 0.05],
            "date_balanced_weight": [0.5, 0.5],
        }
    )


def test_raw_n16384_exploration_uses_one_unanchored_price(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sample = _objective_sample()
    columns = ValidatedV3Columns()
    calls: list[tuple[int, float]] = []

    def raw(*args: Any, config: Any, **kwargs: Any) -> np.ndarray:
        calls.append((config.terms, config.truncation_l))
        return sample[columns.market_price].to_numpy(dtype=float)

    monkeypatch.setattr(run_module, "cos_sdc_vg_prices", raw)
    monkeypatch.setattr(
        run_module,
        "cos_normalised_sdc_vg_prices",
        lambda *args, **kwargs: pytest.fail("anchored price entered stage 1"),
    )
    config = SDCCalibrationConfig(pricing_configuration_validated=True)
    counters = {"evaluations": 0, "failures": 0, "last_failure": ""}
    objective = run_module._objective_function(
        sample,
        SimpleNamespace(clock_speed=lambda values, beta: np.ones(2)),
        config,
        columns,
        anchored=False,
        counters=counters,
    )
    assert objective(np.array([0.1, 0.0, 0.1, 0.2])) == 0.0
    assert calls == [(16384, 10.0)]
    assert counters["failures"] == 0


def test_anchored_refinement_uses_audited_endpoint_formula(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sample = _objective_sample()
    columns = ValidatedV3Columns()
    observed: list[tuple[int, int]] = []

    def anchored(*args: Any, increment_config: Any, standard_anchor_config: Any, **kwargs: Any) -> np.ndarray:
        observed.append((increment_config.terms, standard_anchor_config.terms))
        return sample[columns.market_price].to_numpy(dtype=float)

    monkeypatch.setattr(run_module, "cos_normalised_sdc_vg_prices", anchored)
    monkeypatch.setattr(
        run_module,
        "cos_sdc_vg_prices",
        lambda *args, **kwargs: pytest.fail("raw price entered stage 2"),
    )
    config = SDCCalibrationConfig(pricing_configuration_validated=True)
    objective = run_module._objective_function(
        sample,
        SimpleNamespace(clock_speed=lambda values, beta: np.ones(2)),
        config,
        columns,
        anchored=True,
        counters={"evaluations": 0, "failures": 0, "last_failure": ""},
    )
    assert objective(np.array([0.1, 0.0, 0.1, 0.0])) == 0.0
    assert observed == [(16384, 8192)]


def test_baseline_is_separate_and_only_two_distinct_basins_are_retained() -> None:
    endpoints = [
        {
            "start_index": 1,
            "candidate_kind": "optimised-a",
            "validated_objective": 0.1,
            "final": SDCVGParameters(0.1, 0.0, 0.1, 0.2),
        },
        {
            "start_index": 2,
            "candidate_kind": "optimised-a-near",
            "validated_objective": 0.1001,
            "final": SDCVGParameters(0.1000001, 0.0, 0.1, 0.2),
        },
        {
            "start_index": 3,
            "candidate_kind": "optimised-b",
            "validated_objective": 0.11,
            "final": SDCVGParameters(0.2, 0.0, 0.1, -0.2),
        },
        {
            "start_index": 4,
            "candidate_kind": "optimised-c",
            "validated_objective": 0.12,
            "final": SDCVGParameters(0.3, 0.0, 0.1, 0.7),
        },
    ]
    retained, diagnostics = cluster_optimised_endpoints(endpoints)
    assert [item["start_index"] for item in retained] == [1, 3]
    assert diagnostics["basin_id"].tolist() == [1, 1, 2, 3]
    assert diagnostics["retained_for_stage2"].sum() == 2
    assert not diagnostics["stage1_candidate_kind"].str.contains(
        "standard", case=False
    ).any()


def test_endpoint_selection_is_deterministic_and_never_worse_than_nested() -> None:
    candidates = [
        {
            "diagnostic_index": 2,
            "metrics": SimpleNamespace(date_balanced_lwrmse=0.09),
        },
        {
            "diagnostic_index": 1,
            "metrics": SimpleNamespace(date_balanced_lwrmse=0.09),
        },
    ]
    assert select_production_candidate(
        candidates, nested_objective=0.1, tolerance=1e-12
    )["diagnostic_index"] == 1
    with pytest.raises(SDCVGRV20Error, match="worse than nested"):
        select_production_candidate(
            candidates, nested_objective=0.08, tolerance=1e-12
        )


def test_checkpoint_corruption_missing_middle_reorder_and_warm_chain(
    tmp_path: Path,
) -> None:
    first = SDCVGParameters(0.1, 0.0, 0.1, 0.2)
    second = SDCVGParameters(0.11, 0.01, 0.12, 0.3)
    root = tmp_path / "valid"
    root.mkdir()
    _write_sdc(root, 1, first, None)
    _write_sdc(root, 2, second, first)
    verified = load_sdc_contiguous_checkpoint_prefix(root, DATES, FINGERPRINT)
    assert [item.parameters for item in verified] == [first, second]

    (root / checkpoint_directory_name(2, DATES[1]) / "pricing.csv").write_bytes(
        b"corrupt\n"
    )
    with pytest.raises(SDCVGRV20Error, match="hash mismatch"):
        load_sdc_contiguous_checkpoint_prefix(root, DATES, FINGERPRINT)

    middle = tmp_path / "middle"
    middle.mkdir()
    _write_sdc(middle, 1, first, None)
    _write_sdc(middle, 3, second, first)
    with pytest.raises(SDCVGRV20Error, match="contiguous"):
        load_sdc_contiguous_checkpoint_prefix(middle, DATES, FINGERPRINT)

    chain = tmp_path / "chain"
    chain.mkdir()
    _write_sdc(chain, 1, first, None)
    _write_sdc(chain, 2, second, None)
    with pytest.raises(SDCVGRV20Error, match="warm-start"):
        load_sdc_contiguous_checkpoint_prefix(chain, DATES, FINGERPRINT)

    reordered = tmp_path / "reordered"
    reordered.mkdir()
    target = _write_sdc(reordered, 1, first, None)
    manifest_path = target / "checkpoint_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["test_date"] = DATES[1].date().isoformat()
    manifest_path.write_bytes(canonical_json_bytes(manifest))
    with pytest.raises(SDCVGRV20Error, match="identity mismatch"):
        load_sdc_contiguous_checkpoint_prefix(reordered, DATES, FINGERPRINT)


def test_run_manifest_strictness_and_atomic_finalisation(tmp_path: Path) -> None:
    identity = {"code": "a" * 64, "protocol": {"terms": 16384}}
    root = tmp_path / "checkpoints"
    manifest = initialise_sdc_checkpoint_run(root, identity)
    assert verify_sdc_checkpoint_run(root, identity) == manifest
    with pytest.raises(SDCVGRV20Error, match="does not match"):
        verify_sdc_checkpoint_run(
            root, {"code": "b" * 64, "protocol": {"terms": 16384}}
        )
    parameters = SDCVGParameters(0.1, 0.0, 0.1, 0.2)
    payloads = _payloads()
    payloads["pricing.csv"] = b"model_price\n1\n"
    write_sdc_checkpoint_atomic(
        root,
        order=1,
        test_date=DATES[0],
        fingerprint=manifest["run_fingerprint"],
        parameters=parameters,
        previous_parameters=None,
        payloads=payloads,
        metadata={},
    )
    checkpoints = load_sdc_contiguous_checkpoint_prefix(
        root, DATES[:1], manifest["run_fingerprint"]
    )
    final = tmp_path / "final"
    finalise_sdc_results_atomic(
        root,
        final,
        checkpoints,
        run_manifest=manifest,
        expected_dates=1,
        expected_contracts=1,
    )
    assert (final / "sdc_vg_rv20_full_manifest.json").is_file()
    assert root.is_dir()
    with pytest.raises(SDCVGRV20Error, match="overwrite"):
        finalise_sdc_results_atomic(
            root,
            final,
            checkpoints,
            run_manifest=manifest,
            expected_dates=1,
            expected_contracts=1,
        )


def _standard_payloads(
    order: int, date: pd.Timestamp, parameters: VGParameters
) -> dict[str, bytes]:
    payloads = {
        name: f"value\n{order}\n".encode()
        for name in CHECKPOINT_PAYLOAD_NAMES
    }
    payloads["parameters.csv"] = pd.DataFrame(
        [{"test_date": date, **parameters.to_dict()}]
    ).to_csv(index=False).encode()
    return payloads


def test_standard_dependency_verification_rejects_payload_changes(
    tmp_path: Path,
) -> None:
    dates = DATES[:2]
    plan = tuple(
        FullRunPlanEntry(
            test_date_order=index,
            test_date=date,
            training_start_date=date - pd.Timedelta(days=2),
            training_end_date=date - pd.Timedelta(days=1),
            training_unique_dates=2,
            training_observations=2,
            test_observations=1,
            calibration_sample_identity_sha256=str(index) * 64,
        )
        for index, date in enumerate(dates, start=1)
    )
    fingerprint = "1" * 64
    checkpoint_root = tmp_path / "standard-checkpoints"
    checkpoint_root.mkdir()
    (checkpoint_root / "run_manifest.json").write_bytes(
        canonical_json_bytes(
            {
                "run_fingerprint": fingerprint,
                "run_identity": {
                    "expected_test_dates": [entry.to_dict() for entry in plan]
                },
            }
        )
    )
    prior: VGParameters | None = None
    checkpoints = []
    for index, date in enumerate(dates, start=1):
        parameters = VGParameters(0.1 + index / 100, 0.0, 0.1)
        directory = write_checkpoint_atomic(
            checkpoint_root,
            order=index,
            test_date=date,
            fingerprint=fingerprint,
            previous_parameters=prior,
            payloads=_standard_payloads(index, date, parameters),
            metadata={},
        )
        checkpoints.append(directory)
        prior = parameters

    final = tmp_path / "standard-final"
    final.mkdir()
    identity = "validated_v3_panel_row_number"
    numeric = {
        "market_price": [1.0, 2.0],
        "raw_liquidity_weight": [1.0, 1.0],
        "within_date_liquidity_weight": [0.5, 0.5],
        "date_balanced_weight": [0.25, 0.25],
        "pooled_liquidity_weight": [0.25, 0.25],
    }
    calibration_rows: list[dict[str, Any]] = []
    pricing_rows: list[dict[str, Any]] = []
    training_rows: list[dict[str, Any]] = []
    designs: dict[pd.Timestamp, Any] = {}
    for date_index, date in enumerate(dates):
        ids = [date_index * 2, date_index * 2 + 1]
        sample = pd.DataFrame({identity: ids, **numeric})
        test = pd.DataFrame(
            {identity: [100 + date_index], **{k: [v[0]] for k, v in numeric.items()}}
        )
        training_dates = (date - pd.Timedelta(days=2), date - pd.Timedelta(days=1))
        designs[date] = SimpleNamespace(
            training_dates=training_dates,
            calibration_sample=sample,
            test_contracts=test,
        )
        calibration_rows.extend(
            [{"test_date": date, **row} for row in sample.to_dict("records")]
        )
        pricing_rows.extend(
            [{"test_date": date, **row} for row in test.to_dict("records")]
        )
        training_rows.extend(
            {"test_date": date, "training_date": training_date}
            for training_date in training_dates
        )
    artifacts = {
        "standard_vg_v3_full_parameters.csv": pd.DataFrame(
            [{"test_date": date} for date in dates]
        ).to_csv(index=False).encode(),
        "standard_vg_v3_full_pricing.csv": pd.DataFrame(pricing_rows)
        .to_csv(index=False)
        .encode(),
        "standard_vg_v3_full_training_dates.csv": pd.DataFrame(training_rows)
        .to_csv(index=False)
        .encode(),
        "standard_vg_v3_full_calibration_samples.csv": pd.DataFrame(
            calibration_rows
        )
        .to_csv(index=False)
        .encode(),
    }
    for name, payload in artifacts.items():
        (final / name).write_bytes(payload)
    final_manifest = {
        "schema_version": FINAL_SCHEMA_VERSION,
        "run_fingerprint": fingerprint,
        "output_hashes_sha256": {
            name: sha256_bytes(payload) for name, payload in artifacts.items()
        },
        "checkpoint_manifest_hashes_sha256": {
            directory.name: sha256_file(directory / "checkpoint_manifest.json")
            for directory in checkpoints
        },
    }
    manifest_path = final / "standard_vg_v3_full_manifest.json"
    manifest_path.write_bytes(canonical_json_bytes(final_manifest))

    dependency = verify_standard_full_dependency(
        final_directory=final,
        checkpoint_root=checkpoint_root,
        panel=pd.DataFrame(),
        plan=plan,
        design_builder=lambda panel, date: designs[date],
        expected_date_count=2,
        expected_test_contracts=2,
        training_dates_per_date=2,
        calibration_contracts_per_date=2,
    )
    assert dependency.test_contracts == 2
    (final / "standard_vg_v3_full_pricing.csv").write_bytes(b"corrupt\n")
    with pytest.raises(Exception, match="hash mismatch"):
        verify_standard_full_dependency(
            final_directory=final,
            checkpoint_root=checkpoint_root,
            panel=pd.DataFrame(),
            plan=plan,
            design_builder=lambda panel, date: designs[date],
            expected_date_count=2,
            expected_test_contracts=2,
            training_dates_per_date=2,
            calibration_contracts_per_date=2,
        )


def test_dry_run_is_non_mutating(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runner = _load_runner()
    final = tmp_path / "final"
    checkpoints = tmp_path / "checkpoints"
    monkeypatch.setattr(runner, "FINAL_OUTPUT_DIRECTORY", final)
    monkeypatch.setattr(runner, "CHECKPOINT_ROOT", checkpoints)
    monkeypatch.setattr(
        runner, "VALIDATION_OUTPUT_DIRECTORY", tmp_path / "validation"
    )
    plan = (
        FullRunPlanEntry(
            test_date_order=1,
            test_date=DATES[0],
            training_start_date=DATES[0] - pd.Timedelta(days=60),
            training_end_date=DATES[0] - pd.Timedelta(days=1),
            training_unique_dates=60,
            training_observations=600,
            test_observations=1,
            calibration_sample_identity_sha256="a" * 64,
        ),
    )
    dependency = VerifiedStandardDependency(
        run_fingerprint="a" * 64,
        final_manifest_sha256="b" * 64,
        complete_results_sha256="c" * 64,
        checkpoint_manifest_hashes_sha256={},
        dates=DATES,
        test_contracts=13_544,
        calibration_contracts=145_800,
        training_date_records=14_580,
    )
    assert runner.perform_dry_run(
        plan=plan,
        dependency=dependency,
        run_identity={"implementation_files": {}, "identity": True},
        emit=False,
    ) == 0
    assert not final.exists()
    assert not checkpoints.exists()
