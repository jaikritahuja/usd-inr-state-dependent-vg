#!/usr/bin/env python3
"""Run or resume the 243-date Standard VG v3 experiment.

The default mode starts a new checkpointed run. ``--resume`` continues from
a verified contiguous prefix of checkpoints. ``--dry-run`` checks the
configuration, inputs, paths, dates and samples without calibrating or
writing outputs.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import subprocess
from dataclasses import asdict
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

from options_study.paths import PROJECT_ROOT  # noqa: E402

from options_study.models.experiment_design_v3 import (  # noqa: E402
    SIGNED_ERROR_CONVENTION,
    load_primary_v3_panel,
)
from options_study.models.standard_vg_v3 import (  # noqa: E402
    CalibrationConfigV3,
    ParameterBounds,
    VGParameters,
    deterministic_multistarts,
)
from options_study.models.standard_vg_v3_run import (  # noqa: E402
    CHECKPOINT_SCHEMA_VERSION,
    EXPECTED_FULL_DATE_COUNT,
    EXPECTED_FULL_TEST_CONTRACTS,
    FullRunPlanEntry,
    FullRunV3Error,
    build_full_history_plan,
    canonical_json_value,
    exclusive_run_lock,
    execute_full_run_date,
    finalise_full_results_atomic,
    initialise_checkpoint_run,
    load_contiguous_checkpoint_prefix,
    recover_previous_warm_start,
    run_fingerprint,
    sha256_file,
    validate_final_output_manifest,
    verify_checkpoint_run,
    verify_checkpoint_semantics,
    verify_protected_hashes,
    verify_single_checkpoint,
    write_checkpoint_atomic,
)
from options_study.models.vg_forward_pricing import (  # noqa: E402
    OracleConfig,
)
from options_study.models.vg_forward_validation import (  # noqa: E402
    run_forward_vg_validation,
)

EXPECTED_BRANCH = "research/sdc-vg-v2"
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
VALIDATED_V3_MANIFEST_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "validated_v3"
    / "build_manifest_v3.json"
)
CHECKPOINT_ROOT = (
    PROJECT_ROOT
    / "results"
    / "checkpoints"
    / "standard_vg_v3_full"
)
LOCK_PATH = (
    PROJECT_ROOT
    / "results"
    / "checkpoints"
    / "standard_vg_v3_full.lock"
)
FINAL_OUTPUT_DIRECTORY = (
    PROJECT_ROOT / "results" / "standard_vg_v3_full"
)

# Hashes of the input data, code and earlier results, recorded at commit
# f068ad8 before this runner was written. The full run checks that none of
# these paths has changed.
PROTECTED_TREE_HASHES = {
    "src/options_study/models/standard_vg.py": (
        "0bcc07fbb9fada68b4f398d0eae8fd3fb919f8d5b93833771cb3b65436a4bdb2"
    ),
    "src/options_study/models/vg_pricing.py": (
        "bbf6b590c53253ae6c00d46a088f003707468bdbe35d999f5762e6d4bbbf3ac0"
    ),
    "src/options_study/models/vg_validation.py": (
        "a65f63db5c80c2ccf5a43a2a7df63bbad75685e67d8d8df32e1b3240f9ee3b83"
    ),
    "src/options_study/models/standard_vg_v2.py": (
        "568f63956a74b2e8e80edd64c4c8588926079b113c6f2166803c04648e7182ce"
    ),
    "scripts/run_standard_vg_v2.py": (
        "3557aab90cdd8045d317d9fd2889cb60b4261a8640aab98e7149b3ff5abb19b9"
    ),
    "tests/test_vg_pricing.py": (
        "1b269d8cb8aefdd95ded9bee63a15236b47c6819954b0befa56458172cdce782"
    ),
    "tests/test_standard_vg_v2.py": (
        "7b4f1bc668b19ca967808098a63fdf1c8d465dd02e672a964a5049f5762a1e6b"
    ),
    "src/options_study/data/validated_panel_v3.py": (
        "da41ac76ec8fbfbce8c8c3dfb7f3ef64364d8235645dba5967e63d7a7be1d86c"
    ),
    "scripts/build_validated_panel_v3.py": (
        "c8307c365de0f8027f6c32acb1b15ebe1c460bb3769667c8b0c10c246a50de06"
    ),
    "tests/test_validated_panel_v3.py": (
        "bcc97c59c6fc55c013310f827bb57c1f97e2af2cf19d8e45ff81d6b5f5137fb3"
    ),
    "data/processed/validated_v3": (
        "aa74dc6b016458e79b13d02ac5117e7368ea11515337978c8fa20555406ba618"
    ),
    "results/data_validation_v3": (
        "ee784b742561ea591ab8ca91a76b55ad406453cdb99e12fa360b3a88f12df728"
    ),
    "src/options_study/models/vg_forward_pricing.py": (
        "21f0ba51f3f41469414c44dc35b031e1997bc60df539e2fe0986e5a38042b50f"
    ),
    "src/options_study/models/vg_forward_validation.py": (
        "ca028232b0f7ee1254848f9c8dfc4417a4a139ae4b4e88fa1d54f9eb33796f7b"
    ),
    "src/options_study/models/experiment_design_v3.py": (
        "0b83d8c06da03bcf3172d04d4afdc46904e99ec534605e15ea3a7b5d2f4c38ca"
    ),
    "src/options_study/models/standard_vg_v3.py": (
        "b07e1b526cce8a61f3091aaeff8423b05b9bb30a7590c59742c3865af8107282"
    ),
    "scripts/run_standard_vg_v3_pilot.py": (
        "aa16fbcc1665cd8888a58336ba826a9395084db195752e573a064dfed106f737"
    ),
    "tests/test_vg_forward_pricing.py": (
        "abeeedf7008f18b1868881bf1dda6f93e5df6c99f65d3721c3ae682c5546020c"
    ),
    "tests/test_standard_vg_v3.py": (
        "035fd7f296f220c9686c200de502cfd8afbea3aa9c8f9cc70a9c3aabc233bc77"
    ),
    "results/standard_vg_v3_pilot": (
        "cec9291f848d567f84e597b41ced22c43ade3f94e2f7b95a34e900ebd9c456b3"
    ),
    "data/processed/independent_complete": (
        "c66df08a8a41a5c3d7b3f9d221df8cb15bdcd44808a8142dbb401461a05137bc"
    ),
    "data/processed/daily_market_state.csv": (
        "9455eb3167d35288b5028d81386d688a063454417eaa5e81689a00cec37ca165"
    ),
    "data/processed/validated_v2": (
        "e37f29ac8db10e10049dbeaa07ccd8c3de0226ba903a05398c3ce78848aac89f"
    ),
    "data/raw/validated_v2": (
        "bec8f5a0b11e835a194f7f736773e96b9e11fc22091ee7930d940aa420d2f1f0"
    ),
    "data/raw/independent_complete/nse_currency_bhavcopy": (
        "d223c107f92c7fc2f64ffe58a506ef59f5dc50216c40eec110a054b860bb44fe"
    ),
    "results/data_validation_v2": (
        "38403584a22ab47970df130432935d5702a461d1dc29066353305e144c6c5526"
    ),
    "results/market_coherence_audit_v2": (
        "adcb8e05a12c061c204aa2a680f8f934e861ca8c22f784e61a5b074ced9e8f71"
    ),
    "results/standard_vg_v2_pilot": (
        "4ed616a73d785a002e233e8cac1ee5ea583808c4cbff7e51ef3dd70d8947d5c6"
    ),
    "results/standard_vg_v2_full": (
        "973f7278c4320524fb535ba8774a587074471ff367dc3c3c2abb776bf68c6e32"
    ),
    "results/standard_vg_final": (
        "5bc1991a16c1c29de82e992d80f31452e6a027f1e1c71dce08ca7ed093783138"
    ),
    "results/state_variable_analysis": (
        "728afdfae6bc9e52f41eddbc53468f84cba33e94f52602b0728398d852703945"
    ),
}

IMPLEMENTATION_PATHS = (
    PROJECT_ROOT / "pyproject.toml",
    PROJECT_ROOT / "src/options_study/models/vg_pricing.py",
    PROJECT_ROOT / "src/options_study/models/standard_vg_v2.py",
    PROJECT_ROOT / "src/options_study/models/vg_forward_pricing.py",
    PROJECT_ROOT / "src/options_study/models/vg_forward_validation.py",
    PROJECT_ROOT / "src/options_study/models/experiment_design_v3.py",
    PROJECT_ROOT / "src/options_study/models/standard_vg_v3.py",
    PROJECT_ROOT / "src/options_study/models/standard_vg_v3_run.py",
    Path(__file__).resolve(),
)
REVIEW_WORKTREE_PATHS = {
    "scripts/run_standard_vg_v3.py",
    "src/options_study/models/standard_vg_v3_run.py",
    "tests/test_standard_vg_v3_runner.py",
}


def parse_arguments(
    arguments: Sequence[str] | None = None,
) -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(
        description=(
            "Start, resume, or dry-validate the complete 243-date "
            "Standard VG v3 history."
        )
    )
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--resume",
        action="store_true",
        help="resume an exact verified checkpoint prefix",
    )
    modes.add_argument(
        "--dry-run",
        action="store_true",
        help="validate and print the complete plan without calibration",
    )
    parser.add_argument(
        "--allow-review-worktree",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    parsed = parser.parse_args(arguments)
    if parsed.allow_review_worktree and not parsed.dry_run:
        parser.error("--allow-review-worktree is limited to dry-run review")
    return parsed


def _git_output(*arguments: str) -> str:
    result = subprocess.run(
        ["git", *arguments],
        cwd=PROJECT_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _worktree_status() -> tuple[str, ...]:
    output = _git_output(
        "status", "--porcelain=v1", "--untracked-files=all"
    )
    return tuple(line for line in output.splitlines() if line)


def require_safe_worktree(*, allow_review_worktree: bool) -> tuple[str, ...]:
    """Require a clean Git working tree for a run, apart from this runner's own files."""

    status = _worktree_status()
    if not status:
        return status
    if not allow_review_worktree:
        raise FullRunV3Error(
            "actual and resume modes require a clean worktree"
        )
    parsed_paths: set[str] = set()
    for line in status:
        if not line.startswith("?? "):
            raise FullRunV3Error(
                "review dry-run permits only untracked runner-review files"
            )
        parsed_paths.add(line[3:])
    if not parsed_paths.issubset(REVIEW_WORKTREE_PATHS):
        raise FullRunV3Error(
            "review dry-run found unrelated untracked files"
        )
    return status


def _installed_versions() -> dict[str, str]:
    names = ("numpy", "pandas", "scipy", "pytest", "ruff", "options-study")
    versions: dict[str, str] = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "not-installed"
    return versions


def _relative(path: Path) -> str:
    return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()


def _build_run_identity(
    *,
    branch: str,
    revision: str,
    protected_hashes: dict[str, str],
    plan: Sequence[FullRunPlanEntry],
    validation: Any,
    calibration_config: CalibrationConfigV3,
    oracle_config: OracleConfig,
    bounds: ParameterBounds,
    starts: tuple[VGParameters, ...],
) -> dict[str, Any]:
    input_paths = (
        PANEL_PATH,
        DAILY_STATE_PATH,
        VALIDATED_V3_MANIFEST_PATH,
    )
    identity = {
        "schema_version": "standard-vg-v3-full-identity-1",
        "branch": branch,
        "git_revision": revision,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "dependency_versions": _installed_versions(),
        "input_files": {
            _relative(path): {
                "sha256": sha256_file(path),
                "bytes": path.stat().st_size,
            }
            for path in input_paths
        },
        "implementation_files": {
            _relative(path): sha256_file(path)
            for path in IMPLEMENTATION_PATHS
        },
        "protected_tree_hashes": protected_hashes,
        "model_convention": {
            "terminal_exchange_rate": "S_T = F * exp(omega*T + X_T)",
            "pricing_forward": (
                "exact same-date/same-expiry NSE USDINR futures close"
            ),
            "discount_factor": "exp(-india_rate_continuous*T)",
            "put_call_parity": "C - P = D_d * (F - K)",
            "market_price": "close_price",
            "non_pricing_fields": [
                "state_spot_fbil",
                "us_rate_continuous",
                "diagnostic_forward_rate_implied",
            ],
        },
        "experiment_design": {
            "description": "rolling out-of-sample conditional pricing",
            "training_dates": "exactly preceding 60 eligible unique dates",
            "contracts_per_training_date": 10,
            "call_contracts_per_training_date": 5,
            "put_contracts_per_training_date": 5,
            "training_observations_per_window": 600,
            "selection_rule": (
                "fixed maturity/log-forward-moneyness percentile targets "
                "within option type; same-day liquidity is only a "
                "coverage-distance tie-breaker"
            ),
            "sample_filter_interpretation": (
                "same-day volume/open interest define a conditional pricing "
                "sample, not a fully ex-ante trading forecast"
            ),
            "all_primary_test_contracts_evaluated": True,
            "test_date_excluded_from_calibration": True,
            "future_dates_excluded": True,
            "contemporaneous_test_valuation_inputs": [
                "pricing_forward_futures_close",
                "india_rate_continuous",
            ],
            "randomness_used": False,
            "random_seed": None,
        },
        "objective": {
            "primary": "date-balanced liquidity-weighted RMSE",
            "raw_liquidity_weight": (
                "log1p(volume) + log1p(open_interest)"
            ),
            "within_date_weights_sum": 1.0,
            "each_training_date_total_weight": 1.0 / 60.0,
            "signed_error": SIGNED_ERROR_CONVENTION,
        },
        "numerical_validation_summary": validation.summary,
        "pricing": {
            "method": "forward-input VG COS",
            "cos": asdict(validation.selected_config),
            "candidate_terms": [1024, 2048, 4096, 8192],
            "candidate_truncation_l": [8.0, 10.0, 12.0],
            "higher_terms": validation.higher_n_config.terms,
            "wider_truncation_l": (
                validation.wider_l_config.truncation_l
            ),
            "oracle_method": "adaptive Carr-Madan",
            "oracle": asdict(oracle_config),
            "oracle_contracts_per_test_date": 3,
        },
        "calibration": {
            "parameters": ["sigma", "theta", "nu"],
            "bounds": asdict(bounds),
            "admissibility": (
                "1 - theta*nu - 0.5*sigma^2*nu > "
                f"{bounds.admissibility_buffer}"
            ),
            "optimizer": calibration_config.optimizer_method,
            "maximum_iterations": calibration_config.maximum_iterations,
            "function_tolerance": calibration_config.function_tolerance,
            "objective_failure_value": (
                calibration_config.objective_failure_value
            ),
            "parity_tolerance": calibration_config.parity_tolerance,
            "deterministic_multistarts": [
                start.to_dict() for start in starts
            ],
            "previous_date_warm_start": (
                "last verified immediately preceding checkpoint only"
            ),
        },
        "expected_test_dates": [
            entry.to_dict() for entry in plan
        ],
        "expected_counts": {
            "test_dates": EXPECTED_FULL_DATE_COUNT,
            "test_contracts": EXPECTED_FULL_TEST_CONTRACTS,
            "calibration_rows_across_windows": (
                EXPECTED_FULL_DATE_COUNT * 600
            ),
            "training_date_records": (
                EXPECTED_FULL_DATE_COUNT * 60
            ),
        },
        "checkpointing": {
            "schema_version": CHECKPOINT_SCHEMA_VERSION,
            "root": _relative(CHECKPOINT_ROOT),
            "atomic_per_date_directory_rename": True,
            "exact_contiguous_prefix_required": True,
            "checkpoint_retention_after_finalisation": True,
        },
    }
    canonical_identity = canonical_json_value(identity)
    if not isinstance(canonical_identity, dict):
        raise FullRunV3Error("run identity must be a JSON object")
    return canonical_identity


def perform_dry_run(
    *,
    panel: pd.DataFrame,
    plan: Sequence[FullRunPlanEntry],
    run_identity: dict[str, Any],
    calibration_config: CalibrationConfigV3,
    emit: bool,
) -> int:
    """Check paths and any existing checkpoints without writing or calibrating."""

    if FINAL_OUTPUT_DIRECTORY.exists():
        raise FullRunV3Error(
            f"final output already exists: {FINAL_OUTPUT_DIRECTORY}"
        )
    verified_count = 0
    if CHECKPOINT_ROOT.exists():
        verify_checkpoint_run(CHECKPOINT_ROOT, run_identity)
        dates = tuple(entry.test_date for entry in plan)
        checkpoints = load_contiguous_checkpoint_prefix(
            CHECKPOINT_ROOT,
            dates,
            run_fingerprint(run_identity),
        )
        for checkpoint in checkpoints:
            verify_checkpoint_semantics(
                checkpoint, panel, calibration_config
            )
        verified_count = len(checkpoints)
    if emit:
        print(
            "Standard VG v3 full-history dry run: "
            f"{len(plan)} dates, "
            f"{sum(item.test_observations for item in plan)} test contracts, "
            f"{verified_count} verified checkpoints."
        )
        for entry in plan:
            print(
                f"{entry.test_date_order:03d} "
                f"{entry.test_date.date()} "
                f"train={entry.training_start_date.date()}.."
                f"{entry.training_end_date.date()} "
                f"training_rows={entry.training_observations} "
                f"test_rows={entry.test_observations} "
                f"sample_sha256="
                f"{entry.calibration_sample_identity_sha256}"
            )
        print("DRY RUN PASSED; no calibration or output creation occurred.")
    return verified_count


def _run_full_history(
    *,
    resume: bool,
    panel: pd.DataFrame,
    plan: Sequence[FullRunPlanEntry],
    run_identity: dict[str, Any],
    validation: Any,
    calibration_config: CalibrationConfigV3,
    oracle_config: OracleConfig,
) -> None:
    if FINAL_OUTPUT_DIRECTORY.exists():
        raise FullRunV3Error(
            f"refusing to overwrite {FINAL_OUTPUT_DIRECTORY}"
        )
    dates = tuple(entry.test_date for entry in plan)
    fingerprint = run_fingerprint(run_identity)
    with exclusive_run_lock(LOCK_PATH):
        if resume:
            if not CHECKPOINT_ROOT.exists():
                raise FullRunV3Error(
                    "resume requested but checkpoint root is absent"
                )
        else:
            if CHECKPOINT_ROOT.exists():
                raise FullRunV3Error(
                    "checkpoint root exists; use --resume"
                )
            initialise_checkpoint_run(
                CHECKPOINT_ROOT,
                run_identity=run_identity,
                validation=validation,
            )
        run_manifest = verify_checkpoint_run(
            CHECKPOINT_ROOT, run_identity
        )
        checkpoints = list(
            load_contiguous_checkpoint_prefix(
                CHECKPOINT_ROOT, dates, fingerprint
            )
        )
        for checkpoint in checkpoints:
            verify_checkpoint_semantics(
                checkpoint, panel, calibration_config
            )
        previous = recover_previous_warm_start(checkpoints)
        print(
            f"Verified {len(checkpoints)}/{len(plan)} checkpoints; "
            f"starting at date {len(checkpoints) + 1}.",
            flush=True,
        )

        for entry in plan[len(checkpoints) :]:
            result = execute_full_run_date(
                panel,
                test_date_order=entry.test_date_order,
                test_date=entry.test_date,
                calibration_config=calibration_config,
                oracle_config=oracle_config,
                previous_parameters=previous,
            )
            if (
                result.metadata[
                    "calibration_sample_identity_sha256"
                ]
                != entry.calibration_sample_identity_sha256
                or result.metadata["test_observations"]
                != entry.test_observations
            ):
                raise FullRunV3Error(
                    "completed date differs from prevalidated plan"
                )
            directory = write_checkpoint_atomic(
                CHECKPOINT_ROOT,
                order=entry.test_date_order,
                test_date=entry.test_date,
                fingerprint=fingerprint,
                previous_parameters=previous,
                payloads=result.payloads,
                metadata=result.metadata,
            )
            checkpoint = verify_single_checkpoint(
                directory,
                order=entry.test_date_order,
                expected_date=entry.test_date,
                fingerprint=fingerprint,
                previous_parameters=previous,
            )
            verify_checkpoint_semantics(
                checkpoint, panel, calibration_config
            )
            checkpoints.append(checkpoint)
            previous = checkpoint.parameters
            print(
                f"Checkpointed {entry.test_date_order:03d}/"
                f"{len(plan)} {entry.test_date.date()} "
                f"sigma={previous.sigma:.12g} "
                f"theta={previous.theta:.12g} "
                f"nu={previous.nu:.12g} "
                f"runtime="
                f"{result.metadata['runtime_seconds']['total_date']:.3f}s",
                flush=True,
            )

        checkpoints = list(
            load_contiguous_checkpoint_prefix(
                CHECKPOINT_ROOT, dates, fingerprint
            )
        )
        if len(checkpoints) != EXPECTED_FULL_DATE_COUNT:
            raise FullRunV3Error(
                "all 243 verified checkpoints are required to finalise"
            )
        for checkpoint in checkpoints:
            verify_checkpoint_semantics(
                checkpoint, panel, calibration_config
            )
        finalise_full_results_atomic(
            CHECKPOINT_ROOT,
            FINAL_OUTPUT_DIRECTORY,
            checkpoints,
            run_manifest=run_manifest,
        )
        validate_final_output_manifest(FINAL_OUTPUT_DIRECTORY)
        print(
            "Finalised 243-date Standard VG v3 results; checkpoints retained.",
            flush=True,
        )


def main(arguments: Sequence[str] | None = None) -> None:
    args = parse_arguments(arguments)
    branch = _git_output("branch", "--show-current")
    revision = _git_output("rev-parse", "HEAD")
    if branch != EXPECTED_BRANCH:
        raise FullRunV3Error(
            f"expected branch {EXPECTED_BRANCH}, observed {branch}"
        )
    require_safe_worktree(
        allow_review_worktree=bool(args.allow_review_worktree)
    )
    if FINAL_OUTPUT_DIRECTORY.exists():
        raise FullRunV3Error(
            f"refusing to overwrite {FINAL_OUTPUT_DIRECTORY}"
        )
    protected = verify_protected_hashes(
        PROJECT_ROOT, PROTECTED_TREE_HASHES
    )
    panel = load_primary_v3_panel(PANEL_PATH, DAILY_STATE_PATH)
    plan = build_full_history_plan(panel)
    validation = run_forward_vg_validation(panel)
    if not validation.summary["overall_validation_pass"]:
        raise FullRunV3Error("forward numerical validation did not pass")
    bounds = ParameterBounds()
    starts = deterministic_multistarts()
    calibration_config = CalibrationConfigV3(
        cos_config=validation.selected_config,
        parameter_bounds=bounds,
        multistarts=starts,
        pricing_configuration_validated=True,
    )
    calibration_config.validate()
    oracle_config = OracleConfig()
    oracle_config.validate()
    run_identity = _build_run_identity(
        branch=branch,
        revision=revision,
        protected_hashes=protected,
        plan=plan,
        validation=validation,
        calibration_config=calibration_config,
        oracle_config=oracle_config,
        bounds=bounds,
        starts=starts,
    )
    # A JSON round trip also checks that every value is finite.
    json.dumps(run_identity, sort_keys=True, allow_nan=False)
    if args.dry_run:
        perform_dry_run(
            panel=panel,
            plan=plan,
            run_identity=run_identity,
            calibration_config=calibration_config,
            emit=True,
        )
    else:
        _run_full_history(
            resume=bool(args.resume),
            panel=panel,
            plan=plan,
            run_identity=run_identity,
            validation=validation,
            calibration_config=calibration_config,
            oracle_config=oracle_config,
        )
    if verify_protected_hashes(
        PROJECT_ROOT, PROTECTED_TREE_HASHES
    ) != protected:
        raise FullRunV3Error("protected trees changed during runner execution")


if __name__ == "__main__":
    main()
