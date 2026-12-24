"""Skip tests that need local data or saved results when those files are absent.

The repository does not include ``data/`` or ``results/``. Tests that read
them are marked ``requires_data`` here and skipped when any required path is
missing, so the test files themselves stay unchanged. Several test files are
hash-pinned by the experiment runners, which is why the marking lives here.
"""

from __future__ import annotations

import pytest

from options_study.paths import PROJECT_ROOT

V3_PANEL = "data/processed/validated_v3/usdinr_option_primary_liquid_otm_v3.csv"
V3_DAILY_STATE = "data/processed/validated_v3/daily_market_state_v3.csv"

# Tests that use these fixtures load the validated-v3 panel.
FIXTURE_REQUIREMENTS = {
    ("test_sdc_vg_rv20.py", "panel"): (V3_PANEL, V3_DAILY_STATE),
    ("test_standard_vg_v3.py", "validated_panel"): (V3_PANEL, V3_DAILY_STATE),
}

# Tests that read data or saved results directly or through a runner module.
TEST_REQUIREMENTS = {
    "test_market_coherence.py::test_saved_audit_manifest_and_boundary_date_are_consistent": (
        "results/market_coherence_audit_v2",
    ),
    "test_sdc_vg_rv20.py::test_saved_standard_samples_and_beta_zero_nesting": (
        "results/standard_vg_v3_pilot",
    ),
    "test_sdc_vg_rv20_runner.py::test_dry_run_is_non_mutating": (
        V3_PANEL,
        V3_DAILY_STATE,
        "results/sdc_vg_rv20_pilot",
    ),
    "test_standard_vg_v2.py::test_pilot_manifest_documents_review_gates_and_matches_artifacts": (
        "results/standard_vg_v2_pilot",
    ),
    "test_standard_vg_v3_runner.py::test_runner_builds_json_canonical_run_identity": (
        V3_PANEL,
        V3_DAILY_STATE,
    ),
    "test_standard_vg_v3_runner.py::test_actual_full_history_plan_is_exact": (
        V3_PANEL,
        V3_DAILY_STATE,
    ),
    "test_vg_forward_pricing.py::test_forward_cos_matches_adaptive_oracle_and_convergence_gate": (
        V3_PANEL,
    ),
}


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "requires_data: needs files under data/ or results/; skipped when absent",
    )


def _required_paths(item: pytest.Item) -> list[str]:
    file_name = item.path.name
    test_name = item.originalname if isinstance(item, pytest.Function) else item.name
    required: list[str] = list(TEST_REQUIREMENTS.get(f"{file_name}::{test_name}", ()))
    for (fixture_file, fixture), paths in FIXTURE_REQUIREMENTS.items():
        if file_name == fixture_file and fixture in getattr(item, "fixturenames", ()):
            required.extend(paths)
    return required


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    for item in items:
        required = _required_paths(item)
        if not required:
            continue
        item.add_marker(pytest.mark.requires_data)
        missing = sorted({path for path in required if not (PROJECT_ROOT / path).exists()})
        if missing:
            item.add_marker(
                pytest.mark.skip(reason=f"missing local data: {', '.join(missing)}")
            )
