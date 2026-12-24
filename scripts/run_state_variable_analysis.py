#!/usr/bin/env python3
"""Run the USD/INR state-variable analysis workflow."""

from __future__ import annotations

import sys
from pathlib import Path


def _bootstrap_src_path() -> Path:
    script_path = Path(__file__).resolve()
    for candidate in [script_path.parent, *script_path.parents]:
        src_path = candidate / "src"
        if (src_path / "options_study").exists():
            sys.path.insert(0, str(src_path))
            return candidate
    raise FileNotFoundError("Could not locate project root containing src/options_study.")


def main() -> int:
    """Run all steps and print a summary."""

    try:
        project_root = _bootstrap_src_path()
        from options_study.analysis.state_variable_analysis import run_full_analysis

        outputs = run_full_analysis(project_root=project_root, show_progress=True)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print("")
    print("State-variable analysis completed successfully.")
    print(f"Daily observations: {outputs['daily_observations']}")
    date_start, date_end = outputs["date_range"]
    print(f"Date range: {date_start} to {date_end}")
    print(f"Results directory: {outputs['results_directory']}")
    print(f"Daily market-state file: {outputs['daily_market_state_path']}")
    print(f"Summary Markdown: {outputs['summary_markdown_path']}")
    print(f"Candidate comparison CSV: {outputs['comparison_csv_path']}")
    print("Validation checks:")
    for check_name, passed in outputs["validation"].items():
        status = "PASS" if passed else "FAIL"
        print(f"  {status}: {check_name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
