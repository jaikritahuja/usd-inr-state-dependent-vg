"""Project directory locations.

``PROJECT_ROOT`` is the repository root. It is derived from this file's
location, so the package must be installed in editable mode
(``pip install -e .``) for scripts to read and write under the repository.
"""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
