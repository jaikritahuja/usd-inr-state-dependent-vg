"""Numerical validation of the forward-input VG pricer."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from options_study.models.vg_forward_pricing import (
    COSConfig,
    OracleConfig,
    VGPricingError,
    black_forward_prices,
    carr_madan_forward_vg_price,
    cos_forward_vg_prices,
    forward_option_bounds,
    vg_admissibility_margin,
    vg_omega,
)

MARKET_TICK_INR = 0.0025
COS_ORACLE_TOLERANCE = 2.5e-5
CONVERGENCE_TOLERANCE = 2.5e-5
PARITY_TOLERANCE = 1.0e-9
BOUND_TOLERANCE = 1.0e-9
RELATIVE_ERROR_FLOOR = 1.0e-12

CANDIDATE_TERMS = (1024, 2048, 4096, 8192)
CANDIDATE_TRUNCATION_LEVELS = (8.0, 10.0, 12.0)
HIGHER_TERMS = 16384
WIDER_TRUNCATION_LEVEL = 14.0
BROWNIAN_NU_VALUES = (1.0e-3, 1.0e-4, 1.0e-5, 1.0e-6)


@dataclass(frozen=True)
class ForwardVGValidationRun:
    """Validation tables and the selected COS configuration."""

    validation_grid: pd.DataFrame
    convergence: pd.DataFrame
    configuration_summary: pd.DataFrame
    selected_config: COSConfig
    higher_n_config: COSConfig
    wider_l_config: COSConfig
    summary: dict[str, Any]


@dataclass(frozen=True)
class _ForwardCase:
    case_id: str
    coverage_note: str
    forward: float
    strike: float
    maturity_days: float
    domestic_rate: float
    sigma: float
    theta: float
    nu: float
    source: str = "synthetic"
    source_trade_date: str = ""
    source_contract_id: str = ""


def _synthetic_cases() -> tuple[_ForwardCase, ...]:
    near_zero_sigma = 0.02955107840166949
    near_zero_theta = 0.00709259652808913
    near_zero_nu = 0.11503143122625026
    near_zero_maturity = 27.0 / 365.0
    near_zero_forward = 83.3282 * math.exp(
        (0.068806441342 - 0.0536387476397) * near_zero_maturity
    )
    omega = vg_omega(
        near_zero_sigma,
        near_zero_theta,
        near_zero_nu,
    )
    zero_phase_strike = near_zero_forward * math.exp(
        omega * near_zero_maturity
    )
    return (
        _ForwardCase(
            "expiry_atm",
            "exact expiry analytic intrinsic-value identity",
            83.0,
            83.0,
            0.0,
            0.065,
            0.12,
            -0.05,
            0.20,
        ),
        _ForwardCase(
            "near_expiry_deep_low",
            "one-day near-expiry deep low strike",
            83.0,
            78.0,
            1.0,
            0.065,
            0.08,
            -0.12,
            0.03,
        ),
        _ForwardCase(
            "seven_day_atm",
            "seven-day ATM, low sigma and negative theta",
            82.94,
            82.94,
            7.0,
            0.065,
            0.12,
            -0.20,
            0.15,
        ),
        _ForwardCase(
            "seven_day_deep_high",
            "seven-day deep high strike and positive theta",
            82.80,
            87.00,
            7.0,
            0.065,
            0.15,
            0.18,
            0.25,
        ),
        _ForwardCase(
            "thirty_day_negative_theta",
            "30-day moderate sigma, negative theta and medium nu",
            83.10,
            81.00,
            30.0,
            0.066,
            0.20,
            -0.35,
            0.50,
        ),
        _ForwardCase(
            "thirty_day_positive_theta",
            "30-day moderate sigma, positive theta and medium nu",
            83.10,
            85.00,
            30.0,
            0.066,
            0.20,
            0.30,
            0.50,
        ),
        _ForwardCase(
            "ninety_day_large_nu",
            "longest available maturity and large nu",
            82.75,
            82.75,
            90.0,
            0.065,
            0.18,
            -0.10,
            2.00,
        ),
        _ForwardCase(
            "ninety_day_deep_low",
            "90-day deep low strike",
            83.50,
            77.00,
            90.0,
            0.068,
            0.25,
            0.15,
            0.80,
        ),
        _ForwardCase(
            "ninety_day_deep_high",
            "90-day deep high strike",
            83.50,
            90.00,
            90.0,
            0.068,
            0.25,
            -0.25,
            0.80,
        ),
        _ForwardCase(
            "near_admissibility_boundary",
            "inside but close to the martingale boundary",
            83.00,
            84.00,
            30.0,
            0.066,
            0.20,
            1.88,
            0.50,
        ),
        _ForwardCase(
            "small_nu_low_sigma",
            "small nu and low sigma stress case",
            83.10,
            83.00,
            14.0,
            0.064,
            0.06,
            0.00,
            0.01,
        ),
        _ForwardCase(
            "near_brownian",
            "near-Brownian limit",
            82.00,
            83.00,
            60.0,
            0.065,
            0.20,
            -0.05,
            1.0e-6,
        ),
        _ForwardCase(
            "legacy_worst_case_style",
            "previously difficult 7-day USD/INR scale and strike",
            82.955,
            82.25,
            7.0,
            0.065,
            0.14,
            -0.20,
            0.15,
        ),
        _ForwardCase(
            "near_zero_phase_exact",
            "previously discovered zero Fourier-phase limit",
            near_zero_forward,
            zero_phase_strike,
            27.0,
            0.068806441342,
            near_zero_sigma,
            near_zero_theta,
            near_zero_nu,
        ),
        _ForwardCase(
            "near_zero_phase_perturbed",
            "near-zero Fourier phase with deterministic perturbation",
            near_zero_forward,
            zero_phase_strike * math.exp(5.0e-7),
            27.0,
            0.068806441342,
            near_zero_sigma,
            near_zero_theta,
            near_zero_nu,
        ),
    )


def select_actual_validation_contracts(
    panel: pd.DataFrame,
    *,
    count: int = 6,
) -> pd.DataFrame:
    """Select pre-2024 validation contracts without using pricing errors."""

    required = {
        "trade_date",
        "source_contract_id",
        "pricing_forward_futures_close",
        "strike",
        "days_to_expiry",
        "years_to_expiry",
        "india_rate_continuous",
        "log_forward_moneyness_futures_close",
    }
    missing = sorted(required - set(panel.columns))
    if missing:
        raise ValueError(f"actual validation panel lacks columns: {missing}")
    if count < 1:
        raise ValueError("actual validation count must be positive")
    candidates = panel.copy()
    candidates["trade_date"] = pd.to_datetime(
        candidates["trade_date"], errors="coerce"
    ).dt.normalize()
    candidates = candidates.loc[
        candidates["trade_date"].lt(pd.Timestamp("2024-01-01"))
    ].copy()
    numeric = (
        "pricing_forward_futures_close",
        "strike",
        "days_to_expiry",
        "years_to_expiry",
        "india_rate_continuous",
        "log_forward_moneyness_futures_close",
    )
    for column in numeric:
        candidates[column] = pd.to_numeric(
            candidates[column], errors="coerce"
        )
    candidates = candidates.loc[
        np.isfinite(candidates[list(numeric)].to_numpy(dtype=float)).all(
            axis=1
        )
    ].copy()
    if len(candidates) < count:
        raise ValueError("not enough finite pre-2024 validation contracts")
    ordered = candidates.sort_values(
        [
            "days_to_expiry",
            "log_forward_moneyness_futures_close",
            "trade_date",
            "source_contract_id",
        ],
        kind="stable",
    )
    positions = np.linspace(0, len(ordered) - 1, count, dtype=int)
    selected = ordered.iloc[np.unique(positions)].copy()
    if len(selected) != count:
        raise ValueError("actual-contract quantile positions were not unique")
    return selected.reset_index(drop=True)


def build_forward_validation_grid(
    actual_contracts: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build calls and puts over synthetic and actual forward inputs."""

    cases = list(_synthetic_cases())
    if actual_contracts is not None:
        selected = select_actual_validation_contracts(actual_contracts)
        parameter_cycle = (
            (0.03, 0.01, 0.12),
            (0.08, -0.05, 0.35),
            (0.16, 0.12, 0.80),
        )
        for index, row in selected.iterrows():
            sigma, theta, nu = parameter_cycle[index % len(parameter_cycle)]
            cases.append(
                _ForwardCase(
                    case_id=f"actual_contract_{index + 1}",
                    coverage_note=(
                        "representative pre-2024 validated-v3 contract inputs"
                    ),
                    forward=float(row["pricing_forward_futures_close"]),
                    strike=float(row["strike"]),
                    maturity_days=float(row["days_to_expiry"]),
                    domestic_rate=float(row["india_rate_continuous"]),
                    sigma=sigma,
                    theta=theta,
                    nu=nu,
                    source="validated_v3",
                    source_trade_date=pd.Timestamp(
                        row["trade_date"]
                    ).date().isoformat(),
                    source_contract_id=str(row["source_contract_id"]),
                )
            )

    records: list[dict[str, Any]] = []
    for case_order, case in enumerate(cases):
        maturity = case.maturity_days / 365.0
        log_moneyness = math.log(case.strike / case.forward)
        for option_order, option_type in enumerate(("call", "put")):
            records.append(
                {
                    "validation_id": f"{case.case_id}_{option_type}",
                    "case_id": case.case_id,
                    "case_order": case_order,
                    "option_order": option_order,
                    "coverage_note": case.coverage_note,
                    "source": case.source,
                    "source_trade_date": case.source_trade_date,
                    "source_contract_id": case.source_contract_id,
                    "option_type": option_type,
                    "forward": case.forward,
                    "strike": case.strike,
                    "maturity_days": case.maturity_days,
                    "maturity": maturity,
                    "domestic_rate": case.domestic_rate,
                    "log_forward_moneyness": log_moneyness,
                    "sigma": case.sigma,
                    "theta": case.theta,
                    "nu": case.nu,
                    "admissibility_margin": vg_admissibility_margin(
                        case.sigma, case.theta, case.nu
                    ),
                }
            )
    return pd.DataFrame.from_records(records)


def _bound_violation(
    price: float,
    lower: float,
    upper: float,
) -> float:
    if not math.isfinite(price):
        return math.nan
    return max(lower - price, price - upper, 0.0)


def _price_cos(row: pd.Series, config: COSConfig) -> float:
    return float(
        cos_forward_vg_prices(
            float(row["forward"]),
            float(row["strike"]),
            float(row["maturity"]),
            float(row["domestic_rate"]),
            str(row["option_type"]),
            float(row["sigma"]),
            float(row["theta"]),
            float(row["nu"]),
            config=config,
        )
    )


def _price_oracle(
    row: pd.Series,
    config: OracleConfig,
) -> tuple[float, dict[str, Any]]:
    price, diagnostics = carr_madan_forward_vg_price(
        float(row["forward"]),
        float(row["strike"]),
        float(row["maturity"]),
        float(row["domestic_rate"]),
        str(row["option_type"]),
        float(row["sigma"]),
        float(row["theta"]),
        float(row["nu"]),
        config=config,
        return_diagnostics=True,
    )
    return float(price), diagnostics.to_dict()


def _add_parity(
    frame: pd.DataFrame,
    *,
    price_column: str,
    output_column: str,
    groups: list[str],
) -> None:
    frame[output_column] = np.nan
    group_key: str | list[str] = groups[0] if len(groups) == 1 else groups
    for _, indices in frame.groupby(group_key, sort=False).groups.items():
        group = frame.loc[indices]
        prices = group.set_index("option_type")[price_column]
        if (
            "call" not in prices.index
            or "put" not in prices.index
            or not np.isfinite(prices[["call", "put"]]).all()
        ):
            continue
        residual = abs(
            float(prices["call"])
            - float(prices["put"])
            - float(group["parity_value"].iloc[0])
        )
        frame.loc[indices, output_column] = residual


def _evaluate_oracles(
    base_grid: pd.DataFrame,
    oracle_config: OracleConfig,
) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    for _, row in base_grid.iterrows():
        lower, upper, parity = forward_option_bounds(
            float(row["forward"]),
            float(row["strike"]),
            float(row["maturity"]),
            float(row["domestic_rate"]),
            str(row["option_type"]),
        )
        record = {
            **row.to_dict(),
            "lower_bound": float(lower),
            "upper_bound": float(upper),
            "parity_value": float(parity),
            "oracle_success": False,
            "oracle_failure": "",
            "oracle_price": np.nan,
            "oracle_bound_violation": np.nan,
        }
        try:
            price, diagnostics = _price_oracle(row, oracle_config)
            record.update(
                {
                    "oracle_success": True,
                    "oracle_price": price,
                    "oracle_bound_violation": _bound_violation(
                        price, float(lower), float(upper)
                    ),
                    **{
                        f"oracle_{key}": value
                        for key, value in diagnostics.items()
                    },
                }
            )
        except (VGPricingError, ValueError) as exc:
            record["oracle_failure"] = str(exc)
        records.append(record)
    evaluated = pd.DataFrame.from_records(records)
    _add_parity(
        evaluated,
        price_column="oracle_price",
        output_column="oracle_parity_residual",
        groups=["case_id"],
    )
    return evaluated


def _configuration_price_cache(
    grid: pd.DataFrame,
    configurations: set[tuple[int, float]],
) -> dict[tuple[int, float, str], tuple[float, str]]:
    cache: dict[tuple[int, float, str], tuple[float, str]] = {}
    for terms, truncation_l in sorted(configurations):
        config = COSConfig(
            terms=terms,
            truncation_l=truncation_l,
            bound_tolerance=BOUND_TOLERANCE,
        )
        for _, row in grid.iterrows():
            key = (terms, truncation_l, str(row["validation_id"]))
            try:
                cache[key] = (_price_cos(row, config), "")
            except (VGPricingError, ValueError) as exc:
                cache[key] = (math.nan, str(exc))
    return cache


def _evaluate_candidates(
    oracle_grid: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    candidates = [
        (terms, truncation_l)
        for terms in CANDIDATE_TERMS
        for truncation_l in CANDIDATE_TRUNCATION_LEVELS
    ]
    configurations = set(candidates)
    configurations.update(
        (HIGHER_TERMS, truncation_l)
        for truncation_l in CANDIDATE_TRUNCATION_LEVELS
    )
    configurations.update(
        (terms, WIDER_TRUNCATION_LEVEL) for terms in CANDIDATE_TERMS
    )
    cache = _configuration_price_cache(oracle_grid, configurations)
    rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    for configuration_order, (terms, truncation_l) in enumerate(candidates):
        wider_truncation_l = (
            min(
                level
                for level in CANDIDATE_TRUNCATION_LEVELS
                if level > truncation_l
            )
            if truncation_l < max(CANDIDATE_TRUNCATION_LEVELS)
            else WIDER_TRUNCATION_LEVEL
        )
        configuration_rows: list[dict[str, Any]] = []
        for _, row in oracle_grid.iterrows():
            validation_id = str(row["validation_id"])
            price, failure = cache[(terms, truncation_l, validation_id)]
            higher, higher_failure = cache[
                (HIGHER_TERMS, truncation_l, validation_id)
            ]
            wider, wider_failure = cache[
                (terms, wider_truncation_l, validation_id)
            ]
            oracle_price = float(row["oracle_price"])
            record = {
                "check_type": "candidate_configuration",
                "configuration_order": configuration_order,
                "terms": terms,
                "truncation_l": truncation_l,
                "wider_truncation_l": wider_truncation_l,
                "validation_id": validation_id,
                "case_id": row["case_id"],
                "case_order": int(row["case_order"]),
                "option_order": int(row["option_order"]),
                "option_type": row["option_type"],
                "source": row["source"],
                "forward": float(row["forward"]),
                "strike": float(row["strike"]),
                "maturity": float(row["maturity"]),
                "domestic_rate": float(row["domestic_rate"]),
                "sigma": float(row["sigma"]),
                "theta": float(row["theta"]),
                "nu": float(row["nu"]),
                "parity_value": float(row["parity_value"]),
                "oracle_price": oracle_price,
                "cos_price": price,
                "success": (
                    failure == ""
                    and higher_failure == ""
                    and wider_failure == ""
                    and bool(row["oracle_success"])
                ),
                "failure": "; ".join(
                    value
                    for value in (failure, higher_failure, wider_failure)
                    if value
                ),
                "absolute_error_vs_oracle": abs(price - oracle_price),
                "relative_error_vs_oracle": (
                    abs(price - oracle_price)
                    / max(abs(oracle_price), RELATIVE_ERROR_FLOOR)
                ),
                "difference_vs_n16384_same_l": abs(price - higher),
                "difference_vs_same_n_wider_l": abs(price - wider),
                "bound_violation": _bound_violation(
                    price,
                    float(row["lower_bound"]),
                    float(row["upper_bound"]),
                ),
            }
            rows.append(record)
            configuration_rows.append(record)

        configuration_frame = pd.DataFrame(configuration_rows)
        _add_parity(
            configuration_frame,
            price_column="cos_price",
            output_column="parity_residual",
            groups=["case_id"],
        )
        row_indices = range(
            len(rows) - len(configuration_frame), len(rows)
        )
        for index, parity in zip(
            row_indices,
            configuration_frame["parity_residual"],
            strict=True,
        ):
            rows[index]["parity_residual"] = parity
        maximum_oracle = float(
            configuration_frame["absolute_error_vs_oracle"].max()
        )
        maximum_higher = float(
            configuration_frame["difference_vs_n16384_same_l"].max()
        )
        maximum_wider = float(
            configuration_frame["difference_vs_same_n_wider_l"].max()
        )
        maximum_parity = float(
            configuration_frame["parity_residual"].max()
        )
        maximum_bound = float(
            configuration_frame["bound_violation"].max()
        )
        success = bool(configuration_frame["success"].all())
        passes = bool(
            success
            and maximum_oracle <= COS_ORACLE_TOLERANCE
            and maximum_higher <= CONVERGENCE_TOLERANCE
            and maximum_wider <= CONVERGENCE_TOLERANCE
            and maximum_parity <= PARITY_TOLERANCE
            and maximum_bound <= BOUND_TOLERANCE
        )
        summary_rows.append(
            {
                "configuration_order": configuration_order,
                "terms": terms,
                "truncation_l": truncation_l,
                "wider_truncation_l": wider_truncation_l,
                "row_count": len(configuration_frame),
                "all_rows_successful": success,
                "maximum_absolute_error_vs_oracle": maximum_oracle,
                "maximum_difference_vs_n16384_same_l": maximum_higher,
                "maximum_difference_vs_same_n_wider_l": maximum_wider,
                "maximum_parity_residual": maximum_parity,
                "maximum_bound_violation": maximum_bound,
                "passes_all_gates": passes,
            }
        )
    return (
        pd.DataFrame.from_records(rows),
        pd.DataFrame.from_records(summary_rows),
    )


def _evaluate_selected_grid(
    oracle_grid: pd.DataFrame,
    selected: COSConfig,
) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    for _, row in oracle_grid.iterrows():
        record = row.to_dict()
        try:
            price = _price_cos(row, selected)
            record.update(
                {
                    "cos_success": True,
                    "cos_failure": "",
                    "cos_price": price,
                    "cos_terms": selected.terms,
                    "cos_truncation_l": selected.truncation_l,
                    "cos_oracle_signed_difference": (
                        price - float(row["oracle_price"])
                    ),
                    "cos_oracle_absolute_difference": abs(
                        price - float(row["oracle_price"])
                    ),
                    "cos_bound_violation": _bound_violation(
                        price,
                        float(row["lower_bound"]),
                        float(row["upper_bound"]),
                    ),
                }
            )
        except (VGPricingError, ValueError) as exc:
            record.update(
                {
                    "cos_success": False,
                    "cos_failure": str(exc),
                    "cos_price": np.nan,
                    "cos_terms": selected.terms,
                    "cos_truncation_l": selected.truncation_l,
                    "cos_oracle_signed_difference": np.nan,
                    "cos_oracle_absolute_difference": np.nan,
                    "cos_bound_violation": np.nan,
                }
            )
        records.append(record)
    frame = pd.DataFrame.from_records(records)
    _add_parity(
        frame,
        price_column="cos_price",
        output_column="cos_parity_residual",
        groups=["case_id"],
    )
    frame["validation_success"] = (
        frame["cos_success"]
        & frame["oracle_success"]
        & frame["cos_oracle_absolute_difference"].le(
            COS_ORACLE_TOLERANCE
        )
        & frame["cos_parity_residual"].le(PARITY_TOLERANCE)
        & frame["oracle_parity_residual"].le(PARITY_TOLERANCE)
        & frame["cos_bound_violation"].le(BOUND_TOLERANCE)
        & frame["oracle_bound_violation"].le(BOUND_TOLERANCE)
    )
    return frame.sort_values(
        ["case_order", "option_order"], kind="stable"
    ).reset_index(drop=True)


def _brownian_convergence(selected: COSConfig) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    forward = 82.80
    strike = 83.00
    maturity = 60.0 / 365.0
    domestic_rate = 0.065
    sigma = 0.20
    theta = -0.05
    for option_type in ("call", "put"):
        reference = float(
            black_forward_prices(
                forward,
                strike,
                maturity,
                domestic_rate,
                option_type,
                sigma,
            )
        )
        previous_error: float | None = None
        for order, nu in enumerate(BROWNIAN_NU_VALUES):
            price = float(
                cos_forward_vg_prices(
                    forward,
                    strike,
                    maturity,
                    domestic_rate,
                    option_type,
                    sigma,
                    theta,
                    nu,
                    config=selected,
                )
            )
            error = abs(price - reference)
            records.append(
                {
                    "check_type": "brownian_limit",
                    "configuration_order": order,
                    "terms": selected.terms,
                    "truncation_l": selected.truncation_l,
                    "validation_id": (
                        f"brownian_{option_type}_{nu:.0e}"
                    ),
                    "case_id": f"brownian_{nu:.0e}",
                    "option_type": option_type,
                    "forward": forward,
                    "strike": strike,
                    "maturity": maturity,
                    "domestic_rate": domestic_rate,
                    "sigma": sigma,
                    "theta": theta,
                    "nu": nu,
                    "oracle_price": reference,
                    "cos_price": price,
                    "absolute_error_vs_oracle": error,
                    "brownian_error_strictly_decreased": (
                        pd.NA
                        if previous_error is None
                        else error < previous_error
                    ),
                    "success": True,
                    "failure": "",
                }
            )
            previous_error = error
    return pd.DataFrame.from_records(records)


def run_forward_vg_validation(
    actual_contracts: pd.DataFrame | None = None,
    *,
    oracle_config: OracleConfig | None = None,
) -> ForwardVGValidationRun:
    """Run all numerical checks and select the smallest passing N and L."""

    oracle_config = oracle_config or OracleConfig()
    oracle_config.validate()
    base = build_forward_validation_grid(actual_contracts)
    oracle_grid = _evaluate_oracles(base, oracle_config)
    if not oracle_grid["oracle_success"].all():
        failures = oracle_grid.loc[
            ~oracle_grid["oracle_success"],
            ["validation_id", "oracle_failure"],
        ]
        raise VGPricingError(
            "forward oracle validation failed: "
            + failures.to_dict(orient="records").__repr__()
        )
    candidate_rows, configuration_summary = _evaluate_candidates(
        oracle_grid
    )
    passing = configuration_summary.loc[
        configuration_summary["passes_all_gates"]
    ].sort_values(["terms", "truncation_l"], kind="stable")
    if passing.empty:
        raise VGPricingError(
            "no requested forward COS configuration passed every gate"
        )
    chosen = passing.iloc[0]
    selected = COSConfig(
        terms=int(chosen["terms"]),
        truncation_l=float(chosen["truncation_l"]),
        bound_tolerance=BOUND_TOLERANCE,
    )
    selected_summary = configuration_summary.loc[
        (configuration_summary["terms"] == selected.terms)
        & (
            configuration_summary["truncation_l"]
            == selected.truncation_l
        )
    ].iloc[0]
    higher = COSConfig(
        terms=HIGHER_TERMS,
        truncation_l=selected.truncation_l,
        bound_tolerance=BOUND_TOLERANCE,
    )
    wider = COSConfig(
        terms=selected.terms,
        truncation_l=float(selected_summary["wider_truncation_l"]),
        bound_tolerance=BOUND_TOLERANCE,
    )
    validation_grid = _evaluate_selected_grid(oracle_grid, selected)
    brownian = _brownian_convergence(selected)
    convergence = pd.concat(
        [candidate_rows, brownian],
        ignore_index=True,
        sort=False,
    )
    smallest_nu = brownian.loc[
        brownian["nu"].eq(min(BROWNIAN_NU_VALUES))
    ]
    brownian_monotone = bool(
        brownian["brownian_error_strictly_decreased"]
        .dropna()
        .astype(bool)
        .all()
    )
    maximum_oracle = float(
        validation_grid["cos_oracle_absolute_difference"].max()
    )
    maximum_parity = float(
        max(
            validation_grid["cos_parity_residual"].max(),
            validation_grid["oracle_parity_residual"].max(),
        )
    )
    maximum_bound = float(
        max(
            validation_grid["cos_bound_violation"].max(),
            validation_grid["oracle_bound_violation"].max(),
        )
    )
    summary: dict[str, Any] = {
        "overall_validation_pass": bool(
            validation_grid["validation_success"].all()
            and bool(selected_summary["passes_all_gates"])
            and brownian_monotone
            and float(smallest_nu["absolute_error_vs_oracle"].max())
            <= 2.5e-6
        ),
        "validation_grid_rows": int(len(validation_grid)),
        "synthetic_grid_rows": int(
            validation_grid["source"].eq("synthetic").sum()
        ),
        "actual_contract_grid_rows": int(
            validation_grid["source"].eq("validated_v3").sum()
        ),
        "candidate_configurations_evaluated": int(
            len(configuration_summary)
        ),
        "candidate_configurations_passing_all_gates": int(
            configuration_summary["passes_all_gates"].sum()
        ),
        "selected_terms": selected.terms,
        "selected_truncation_l": selected.truncation_l,
        "selection_rule": (
            "smallest N then smallest L among requested configurations "
            "passing oracle, N=16384, next-wider-L, parity and bounds gates"
        ),
        "maximum_cos_oracle_absolute_error": maximum_oracle,
        "maximum_difference_vs_n16384_same_l": float(
            selected_summary[
                "maximum_difference_vs_n16384_same_l"
            ]
        ),
        "maximum_difference_vs_same_n_wider_l": float(
            selected_summary["maximum_difference_vs_same_n_wider_l"]
        ),
        "maximum_parity_residual": maximum_parity,
        "maximum_bound_violation": maximum_bound,
        "brownian_errors_strictly_decrease": brownian_monotone,
        "brownian_smallest_nu_maximum_absolute_error": float(
            smallest_nu["absolute_error_vs_oracle"].max()
        ),
        "near_zero_phase_maximum_absolute_error": float(
            validation_grid.loc[
                validation_grid["case_id"].str.startswith(
                    "near_zero_phase"
                ),
                "cos_oracle_absolute_difference",
            ].max()
        ),
        "actual_contract_maximum_absolute_error": (
            float(
                validation_grid.loc[
                    validation_grid["source"].eq("validated_v3"),
                    "cos_oracle_absolute_difference",
                ].max()
            )
            if validation_grid["source"].eq("validated_v3").any()
            else math.nan
        ),
        "cos_oracle_tolerance": COS_ORACLE_TOLERANCE,
        "convergence_tolerance": CONVERGENCE_TOLERANCE,
        "parity_tolerance": PARITY_TOLERANCE,
        "bound_tolerance": BOUND_TOLERANCE,
    }
    if not summary["overall_validation_pass"]:
        raise VGPricingError(
            f"forward VG validation did not pass: {summary}"
        )
    return ForwardVGValidationRun(
        validation_grid=validation_grid,
        convergence=convergence,
        configuration_summary=configuration_summary,
        selected_config=selected,
        higher_n_config=higher,
        wider_l_config=wider,
        summary=summary,
    )
