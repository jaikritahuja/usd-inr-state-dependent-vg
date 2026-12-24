#!/usr/bin/env python3
"""Plot daily liquidity-weighted RMSE for Standard VG and SDC-VG-RV20.

Reads the per-date metrics written by ``run_sdc_vg_rv20_full.py`` and saves
``docs/figures/rmse_by_date.png``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from options_study.paths import PROJECT_ROOT, RESULTS_DIR  # noqa: E402

DEFAULT_INPUT = RESULTS_DIR / "sdc_vg_rv20_full" / "sdc_vg_rv20_full_daily_metrics.csv"
DEFAULT_OUTPUT = PROJECT_ROOT / "docs" / "figures" / "rmse_by_date.png"

STANDARD_COLUMN = "standard_date_balanced_lwrmse"
SDC_COLUMN = "sdc_date_balanced_lwrmse"
STANDARD_COLOUR = "#6b7280"
SDC_COLOUR = "#2563eb"
GAP_COLOUR = "#f3f4f6"
# Consecutive test dates further apart than this are not joined by a line.
MAX_JOIN_GAP_DAYS = 7


def parse_arguments() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def load_daily_metrics(path: Path) -> pd.DataFrame:
    """Load the per-date metrics and check the columns used in the plot."""

    frame = pd.read_csv(path, parse_dates=["test_date"])
    missing = {"test_date", STANDARD_COLUMN, SDC_COLUMN} - set(frame.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    if frame["test_date"].duplicated().any():
        raise ValueError(f"{path} has duplicate test dates")
    return frame.sort_values("test_date").reset_index(drop=True)


def plot_rmse_by_date(frame: pd.DataFrame, output: Path) -> None:
    """Draw both models' daily RMSE and save the figure as PNG."""

    standard_mean = frame[STANDARD_COLUMN].mean()
    sdc_mean = frame[SDC_COLUMN].mean()

    gap_days = frame["test_date"].diff().dt.days
    segment = (gap_days > MAX_JOIN_GAP_DAYS).cumsum()

    figure, axis = plt.subplots(figsize=(10, 4.2), dpi=150)
    gap_label = "No test dates"
    for position in frame.index[gap_days > MAX_JOIN_GAP_DAYS]:
        axis.axvspan(
            frame.loc[position - 1, "test_date"],
            frame.loc[position, "test_date"],
            color=GAP_COLOUR,
            linewidth=0,
            label=gap_label,
        )
        gap_label = None
    for column, colour, name, mean in (
        (STANDARD_COLUMN, STANDARD_COLOUR, "Standard VG", standard_mean),
        (SDC_COLUMN, SDC_COLOUR, "SDC-VG-RV20", sdc_mean),
    ):
        label = f"{name} (mean {mean:.4f})"
        for _, part in frame.groupby(segment):
            axis.plot(
                part["test_date"],
                part[column],
                color=colour,
                linewidth=1.1,
                marker="o" if len(part) == 1 else None,
                markersize=2.5,
                label=label,
            )
            label = None
    axis.set_title(
        f"Daily out-of-sample pricing error, {len(frame)} test dates",
        loc="left",
        fontsize=11,
    )
    axis.set_ylabel("Liquidity-weighted RMSE\n(rupees per dollar)")
    axis.set_ylim(bottom=0)
    axis.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 4, 7, 10)))
    axis.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    axis.grid(axis="y", color="#e5e7eb", linewidth=0.8)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    axis.legend(frameon=False, loc="upper left")
    figure.tight_layout()

    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, format="png", metadata={"Software": None})
    plt.close(figure)


def main() -> int:
    """Load the metrics, draw the figure and report the output path."""

    arguments = parse_arguments()
    frame = load_daily_metrics(arguments.input)
    plot_rmse_by_date(frame, arguments.output)
    print(f"Dates: {len(frame)}")
    print(f"Saved: {arguments.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
