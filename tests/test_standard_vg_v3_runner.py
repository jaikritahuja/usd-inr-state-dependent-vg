"""Tests for the resumable Standard VG v3 runner."""

from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pandas as pd
import pytest

from options_study.models.experiment_design_v3 import (
    build_rolling_design,
    load_primary_v3_panel,
)
from options_study.models.standard_vg_v3 import VGParameters
from options_study.models.standard_vg_v3_run import (
    CHECKPOINT_PAYLOAD_NAMES,
    EXPECTED_FULL_DATE_COUNT,
    EXPECTED_FULL_TEST_CONTRACTS,
    FullRunPlanEntry,
    FullRunV3Error,
    build_full_history_plan,
    calibration_sample_identity_sha256,
    canonical_json_bytes,
    canonical_json_value,
    checkpoint_directory_name,
    concatenate_checkpoint_csvs,
    initialise_checkpoint_run,
    load_contiguous_checkpoint_prefix,
    recover_previous_warm_start,
    run_fingerprint,
    verify_checkpoint_run,
    write_checkpoint_atomic,
)
from options_study.models.vg_forward_pricing import COSConfig

from options_study.paths import PROJECT_ROOT  # noqa: E402
PANEL_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "validated_v3"
    / "usdinr_option_primary_liquid_otm_v3.csv"
)
DAILY_STATE_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "validated_v3"
    / "daily_market_state_v3.csv"
)
FINGERPRINT = "f" * 64
DATES = tuple(pd.date_range("2022-09-01", periods=4, freq="B"))


def _load_runner() -> ModuleType:
    path = PROJECT_ROOT / "scripts" / "run_standard_vg_v3.py"
    spec = importlib.util.spec_from_file_location(
        "_standard_vg_v3_full_runner_for_tests", path
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not load runner from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _payloads(
    order: int,
    date: pd.Timestamp,
    parameters: VGParameters,
) -> dict[str, bytes]:
    parameter_frame = pd.DataFrame.from_records(
        [
            {
                "test_date_order": order,
                "test_date": date.date().isoformat(),
                **parameters.to_dict(),
            }
        ]
    )
    payloads = {
        name: f"value\n{order}\n".encode()
        for name in CHECKPOINT_PAYLOAD_NAMES
    }
    payloads["parameters.csv"] = parameter_frame.to_csv(
        index=False, lineterminator="\n", float_format="%.17g"
    ).encode()
    return payloads


def _validation() -> SimpleNamespace:
    return SimpleNamespace(
        validation_grid=pd.DataFrame({"case": ["one"]}),
        convergence=pd.DataFrame({"check": ["two"]}),
        configuration_summary=pd.DataFrame(
            {"terms": [8192], "truncation_l": [10.0]}
        ),
    )


def _run_identity() -> dict[str, Any]:
    return {
        "git_revision": "abc123",
        "implementation_files": {"runner.py": "a" * 64},
        "configuration": {
            "terms": 8192,
            "truncation_l": 10.0,
            "bounds": {"sigma": (0.001, 2.0)},
        },
        "input_files": {
            "panel.csv": {"sha256": "b" * 64, "bytes": 123}
        },
        "protocol": {"schema_version": "protocol-1"},
    }


def _write(
    root: Path,
    order: int,
    *,
    parameters: VGParameters,
    previous: VGParameters | None,
    fingerprint: str = FINGERPRINT,
) -> Path:
    return write_checkpoint_atomic(
        root,
        order=order,
        test_date=DATES[order - 1],
        fingerprint=fingerprint,
        previous_parameters=previous,
        payloads=_payloads(order, DATES[order - 1], parameters),
        metadata={"test_date_order": order},
    )


def test_atomic_checkpoint_write_and_existing_checkpoint_rejection(
    tmp_path: Path,
) -> None:
    root = tmp_path / "checkpoints"
    root.mkdir()
    parameters = VGParameters(0.10, -0.05, 0.20)
    target = _write(
        root, 1, parameters=parameters, previous=None
    )
    assert target.name == checkpoint_directory_name(1, DATES[0])
    assert (target / "checkpoint_manifest.json").is_file()
    assert not list(root.glob(f".{target.name}.tmp-*"))
    with pytest.raises(FullRunV3Error, match="refusing to overwrite"):
        _write(root, 1, parameters=parameters, previous=None)
    verified = load_contiguous_checkpoint_prefix(
        root, DATES, FINGERPRINT
    )
    assert len(verified) == 1
    assert verified[0].parameters == parameters


def test_checkpoint_payload_corruption_and_hash_mismatch_are_rejected(
    tmp_path: Path,
) -> None:
    root = tmp_path / "checkpoints"
    root.mkdir()
    target = _write(
        root,
        1,
        parameters=VGParameters(0.10, -0.05, 0.20),
        previous=None,
    )
    (target / "pricing.csv").write_bytes(b"value\nx\n")
    with pytest.raises(FullRunV3Error, match="hash mismatch"):
        load_contiguous_checkpoint_prefix(root, DATES, FINGERPRINT)

    root_two = tmp_path / "manifest-corruption"
    root_two.mkdir()
    target_two = _write(
        root_two,
        1,
        parameters=VGParameters(0.10, -0.05, 0.20),
        previous=None,
    )
    (target_two / "checkpoint_manifest.json").write_text(
        "{not-json", encoding="utf-8"
    )
    with pytest.raises(FullRunV3Error, match="manifest is corrupt"):
        load_contiguous_checkpoint_prefix(
            root_two, DATES, FINGERPRINT
        )


def test_contiguous_prefix_missing_middle_and_identity_mismatch(
    tmp_path: Path,
) -> None:
    root = tmp_path / "missing-middle"
    root.mkdir()
    first = VGParameters(0.10, -0.05, 0.20)
    _write(root, 1, parameters=first, previous=None)
    _write(
        root,
        3,
        parameters=VGParameters(0.11, -0.04, 0.21),
        previous=first,
    )
    with pytest.raises(FullRunV3Error, match="contiguous prefix"):
        load_contiguous_checkpoint_prefix(root, DATES, FINGERPRINT)

    identity_root = tmp_path / "identity"
    identity_root.mkdir()
    _write(
        identity_root,
        1,
        parameters=first,
        previous=None,
        fingerprint="a" * 64,
    )
    with pytest.raises(FullRunV3Error, match="identity mismatch"):
        load_contiguous_checkpoint_prefix(
            identity_root, DATES, FINGERPRINT
        )


def test_warm_start_chain_and_reconstruction(
    tmp_path: Path,
) -> None:
    root = tmp_path / "valid"
    root.mkdir()
    first = VGParameters(0.10, -0.05, 0.20)
    second = VGParameters(0.11, -0.04, 0.21)
    _write(root, 1, parameters=first, previous=None)
    _write(root, 2, parameters=second, previous=first)
    verified = load_contiguous_checkpoint_prefix(
        root, DATES, FINGERPRINT
    )
    assert recover_previous_warm_start(verified) == second

    invalid = tmp_path / "invalid-warm-start"
    invalid.mkdir()
    _write(invalid, 1, parameters=first, previous=None)
    _write(
        invalid,
        2,
        parameters=second,
        previous=VGParameters(0.50, -0.50, 1.0),
    )
    with pytest.raises(FullRunV3Error, match="warm-start chain"):
        load_contiguous_checkpoint_prefix(
            invalid, DATES, FINGERPRINT
        )


def test_resume_aggregation_is_deterministic(
    tmp_path: Path,
) -> None:
    root = tmp_path / "checkpoints"
    root.mkdir()
    first = VGParameters(0.10, -0.05, 0.20)
    second = VGParameters(0.11, -0.04, 0.21)
    _write(root, 1, parameters=first, previous=None)
    prefix_one = load_contiguous_checkpoint_prefix(
        root, DATES, FINGERPRINT
    )
    assert recover_previous_warm_start(prefix_one) == first
    _write(root, 2, parameters=second, previous=first)
    resumed = load_contiguous_checkpoint_prefix(
        root, DATES, FINGERPRINT
    )
    uninterrupted = load_contiguous_checkpoint_prefix(
        root, DATES, FINGERPRINT
    )
    for name in CHECKPOINT_PAYLOAD_NAMES:
        assert concatenate_checkpoint_csvs(
            resumed, name
        ) == concatenate_checkpoint_csvs(uninterrupted, name)


def test_new_run_manifest_verifies_after_json_canonicalisation(
    tmp_path: Path,
) -> None:
    root = tmp_path / "checkpoint-run"
    identity = _run_identity()
    initialise_checkpoint_run(
        root, run_identity=identity, validation=_validation()
    )
    manifest = verify_checkpoint_run(root, identity)
    assert manifest["run_identity"] == canonical_json_value(identity)
    assert manifest["run_identity"]["configuration"]["bounds"][
        "sigma"
    ] == [0.001, 2.0]


def test_json_round_trip_preserves_canonical_identity() -> None:
    identity = _run_identity()
    canonical = canonical_json_value(identity)
    decoded = json.loads(canonical_json_bytes(identity))
    assert decoded == canonical
    assert type(canonical["configuration"]["terms"]) is int
    assert type(canonical["configuration"]["truncation_l"]) is float
    assert type(canonical["configuration"]["bounds"]["sigma"]) is list


def test_valid_contiguous_resume_verifies_run_identity(tmp_path: Path) -> None:
    root = tmp_path / "resume"
    identity = _run_identity()
    initialise_checkpoint_run(
        root, run_identity=identity, validation=_validation()
    )
    fingerprint = run_fingerprint(identity)
    parameters = VGParameters(0.10, -0.05, 0.20)
    _write(
        root,
        1,
        parameters=parameters,
        previous=None,
        fingerprint=fingerprint,
    )
    verify_checkpoint_run(root, identity)
    checkpoints = load_contiguous_checkpoint_prefix(
        root, DATES, fingerprint
    )
    assert len(checkpoints) == 1
    assert recover_previous_warm_start(checkpoints) == parameters


@pytest.mark.parametrize(
    "changed_category",
    ("code", "configuration", "inputs", "protocol"),
)
def test_run_manifest_rejects_changed_identity_fields(
    tmp_path: Path,
    changed_category: str,
) -> None:
    root = tmp_path / changed_category
    identity = _run_identity()
    initialise_checkpoint_run(
        root, run_identity=identity, validation=_validation()
    )
    changed = copy.deepcopy(identity)
    if changed_category == "code":
        changed["implementation_files"]["runner.py"] = "c" * 64
    elif changed_category == "configuration":
        changed["configuration"]["terms"] = 16384
    elif changed_category == "inputs":
        changed["input_files"]["panel.csv"]["sha256"] = "d" * 64
    else:
        changed["protocol"]["schema_version"] = "protocol-2"
    with pytest.raises(FullRunV3Error, match="does not match"):
        verify_checkpoint_run(root, changed)


def test_run_manifest_rejects_validation_payload_hash_change(
    tmp_path: Path,
) -> None:
    root = tmp_path / "payload-hash"
    identity = _run_identity()
    initialise_checkpoint_run(
        root, run_identity=identity, validation=_validation()
    )
    manifest_path = root / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    name = "vg_forward_pricer_validation_grid.csv"
    manifest["validation_payload_hashes_sha256"][name] = "0" * 64
    manifest_path.write_bytes(canonical_json_bytes(manifest))
    with pytest.raises(FullRunV3Error, match="hash mismatch"):
        verify_checkpoint_run(root, identity)


def test_genuinely_stale_run_manifest_remains_rejected(
    tmp_path: Path,
) -> None:
    root = tmp_path / "stale"
    current = _run_identity()
    stale = copy.deepcopy(current)
    stale["git_revision"] = "obsolete"
    initialise_checkpoint_run(
        root, run_identity=stale, validation=_validation()
    )
    verify_checkpoint_run(root, stale)
    with pytest.raises(FullRunV3Error, match="does not match"):
        verify_checkpoint_run(root, current)


def test_run_manifest_rejects_validation_payload_corruption(
    tmp_path: Path,
) -> None:
    root = tmp_path / "payload-corruption"
    identity = _run_identity()
    initialise_checkpoint_run(
        root, run_identity=identity, validation=_validation()
    )
    (root / "vg_forward_pricer_validation_grid.csv").write_bytes(
        b"case\ncorrupt\n"
    )
    with pytest.raises(FullRunV3Error, match="hash mismatch"):
        verify_checkpoint_run(root, identity)


def test_runner_builds_json_canonical_run_identity() -> None:
    runner = _load_runner()
    bounds = runner.ParameterBounds()
    starts = runner.deterministic_multistarts()
    validation = SimpleNamespace(
        summary={"clock_speed_grid": (0.5, 1.0, 2.0)},
        selected_config=COSConfig(terms=8192, truncation_l=10.0),
        higher_n_config=COSConfig(terms=16384, truncation_l=10.0),
        wider_l_config=COSConfig(terms=8192, truncation_l=12.0),
    )
    calibration = runner.CalibrationConfigV3(
        cos_config=validation.selected_config,
        parameter_bounds=bounds,
        multistarts=starts,
        pricing_configuration_validated=True,
    )
    identity = runner._build_run_identity(
        branch="research/sdc-vg-v2",
        revision="a" * 40,
        protected_hashes={"protected": "b" * 64},
        plan=(),
        validation=validation,
        calibration_config=calibration,
        oracle_config=runner.OracleConfig(),
        bounds=bounds,
        starts=starts,
    )
    assert identity == canonical_json_value(identity)
    assert identity["calibration"]["bounds"]["sigma"] == [0.001, 2.0]
    assert identity["numerical_validation_summary"][
        "clock_speed_grid"
    ] == [0.5, 1.0, 2.0]


def test_actual_full_history_plan_is_exact() -> None:
    panel = load_primary_v3_panel(PANEL_PATH, DAILY_STATE_PATH)
    plan = build_full_history_plan(panel)
    assert len(plan) == EXPECTED_FULL_DATE_COUNT
    assert plan[0].test_date == pd.Timestamp("2022-09-01")
    assert plan[-1].test_date == pd.Timestamp("2024-03-28")
    assert sum(entry.test_observations for entry in plan) == (
        EXPECTED_FULL_TEST_CONTRACTS
    )
    assert all(entry.training_unique_dates == 60 for entry in plan)
    assert all(entry.training_observations == 600 for entry in plan)
    for index in (0, 1, 59, 120, 180, 242):
        direct = build_rolling_design(panel, plan[index].test_date)
        assert calibration_sample_identity_sha256(
            direct.calibration_sample
        ) == plan[index].calibration_sample_identity_sha256


def test_dry_run_creates_nothing_and_existing_output_is_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = _load_runner()
    output = tmp_path / "final"
    checkpoints = tmp_path / "checkpoints"
    monkeypatch.setattr(runner, "FINAL_OUTPUT_DIRECTORY", output)
    monkeypatch.setattr(runner, "CHECKPOINT_ROOT", checkpoints)
    plan = (
        FullRunPlanEntry(
            test_date_order=1,
            test_date=pd.Timestamp("2022-09-01"),
            training_start_date=pd.Timestamp("2022-06-03"),
            training_end_date=pd.Timestamp("2022-08-30"),
            training_unique_dates=60,
            training_observations=600,
            test_observations=42,
            calibration_sample_identity_sha256="a" * 64,
        ),
    )
    count = runner.perform_dry_run(
        panel=pd.DataFrame(),
        plan=plan,
        run_identity={"review": True},
        calibration_config=SimpleNamespace(
            cos_config=COSConfig(),
        ),
        emit=False,
    )
    assert count == 0
    assert not output.exists()
    assert not checkpoints.exists()
    output.mkdir()
    with pytest.raises(FullRunV3Error, match="final output"):
        runner.perform_dry_run(
            panel=pd.DataFrame(),
            plan=plan,
            run_identity={"review": True},
            calibration_config=SimpleNamespace(
                cos_config=COSConfig(),
            ),
            emit=False,
        )


def test_review_worktree_escape_is_dry_run_only() -> None:
    runner = _load_runner()
    with pytest.raises(SystemExit):
        runner.parse_arguments(["--allow-review-worktree"])
    parsed = runner.parse_arguments(
        ["--dry-run", "--allow-review-worktree"]
    )
    assert parsed.dry_run is True
    assert parsed.allow_review_worktree is True


def test_checkpoint_manifest_is_valid_json(tmp_path: Path) -> None:
    root = tmp_path / "checkpoints"
    root.mkdir()
    target = _write(
        root,
        1,
        parameters=VGParameters(0.10, -0.05, 0.20),
        previous=None,
    )
    manifest = json.loads(
        (target / "checkpoint_manifest.json").read_text()
    )
    assert manifest["test_date_order"] == 1
    assert set(manifest["payload_hashes_sha256"]) == set(
        CHECKPOINT_PAYLOAD_NAMES
    )
