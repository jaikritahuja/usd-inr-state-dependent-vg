"""Numerical validation of the Normalised SDC-VG-RV20 pricer."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

from options_study.models.experiment_design_v3 import ValidatedV3Columns
from options_study.models.sdc_vg_rv20 import (
    RV20ClockWindow,
    SDCVGRV20Error,
    SDCVGParameters,
    black_sdc_forward_prices,
    carr_madan_sdc_vg_price,
    cos_normalised_sdc_vg_prices,
    cos_sdc_vg_prices,
    forward_sdc_vg_log_characteristic,
    verify_nested_standard_vg,
)
from options_study.models.standard_vg_v2 import VGParameters
from options_study.models.vg_forward_pricing import (
    COSConfig,
    OracleConfig,
    forward_option_bounds,
    vg_omega,
)

COS_ORACLE_TOLERANCE = 2.5e-5
CONVERGENCE_TOLERANCE = 2.5e-5
PARITY_TOLERANCE = 1.0e-9
BOUND_TOLERANCE = 1.0e-9
BROWNIAN_TOLERANCE = 2.5e-6
CLOCK_SPEED_GRID = (0.25, 0.5, 1.0, 2.0, 4.0)
PRIMARY_CONFIG = COSConfig(
    terms=8192,
    truncation_l=10.0,
    bound_tolerance=BOUND_TOLERANCE,
)
HIGHER_CONFIG = COSConfig(
    terms=16384,
    truncation_l=10.0,
    bound_tolerance=BOUND_TOLERANCE,
)
WIDER_CONFIG = COSConfig(
    terms=8192,
    truncation_l=12.0,
    bound_tolerance=BOUND_TOLERANCE,
)
ESCALATED_CONFIG = COSConfig(
    terms=16384,
    truncation_l=10.0,
    bound_tolerance=BOUND_TOLERANCE,
)
ESCALATED_HIGHER_CONFIG = COSConfig(
    terms=32768,
    truncation_l=10.0,
    bound_tolerance=BOUND_TOLERANCE,
)
ESCALATED_WIDER_CONFIG = COSConfig(
    terms=16384,
    truncation_l=12.0,
    bound_tolerance=BOUND_TOLERANCE,
)


@dataclass(frozen=True)
class SDCValidationRun:
    """Validation tables, selected COS configuration, and summary."""

    validation_grid: pd.DataFrame
    convergence: pd.DataFrame
    configuration_summary: pd.DataFrame
    selected_config: COSConfig
    summary: dict[str, Any]


@dataclass(frozen=True)
class _Case:
    case_id: str
    forward: float
    strike: float
    maturity: float
    domestic_rate: float
    option_type: str
    sigma: float
    theta: float
    nu: float
    source: str


def _synthetic_cases() -> tuple[_Case, ...]:
    near_sigma = 0.02955107840166949
    near_theta = 0.00709259652808913
    near_nu = 0.11503143122625026
    near_maturity = 27.0 / 365.0
    near_forward = 83.3282 * math.exp(
        (0.068806441342 - 0.0536387476397) * near_maturity
    )
    phase_strike = near_forward * math.exp(
        vg_omega(near_sigma, near_theta, near_nu) * near_maturity
    )
    return (
        _Case(
            "short_otm_call",
            82.94,
            84.0,
            7.0 / 365.0,
            0.065,
            "call",
            0.12,
            -0.20,
            0.15,
            "synthetic",
        ),
        _Case(
            "short_otm_put",
            82.94,
            82.0,
            7.0 / 365.0,
            0.065,
            "put",
            0.12,
            0.18,
            0.25,
            "synthetic",
        ),
        _Case(
            "deep_itm_call",
            83.1,
            78.0,
            30.0 / 365.0,
            0.066,
            "call",
            0.20,
            -0.35,
            0.50,
            "synthetic",
        ),
        _Case(
            "deep_itm_put",
            83.1,
            89.0,
            90.0 / 365.0,
            0.066,
            "put",
            0.25,
            0.30,
            0.80,
            "synthetic",
        ),
        _Case(
            "near_admissibility",
            83.0,
            84.0,
            30.0 / 365.0,
            0.066,
            "call",
            0.20,
            1.88,
            0.50,
            "synthetic",
        ),
        _Case(
            "near_zero_phase",
            near_forward,
            phase_strike,
            near_maturity,
            0.068806441342,
            "put",
            near_sigma,
            near_theta,
            near_nu,
            "synthetic",
        ),
    )


def _actual_cases(
    frame: pd.DataFrame,
    parameters: VGParameters,
    columns: ValidatedV3Columns,
) -> tuple[_Case, ...]:
    ordered = frame.sort_values(
        [
            columns.log_forward_moneyness,
            columns.expiry_date,
            columns.option_type,
            columns.strike,
            columns.source_contract_id,
        ],
        kind="stable",
    )
    positions = np.unique(
        np.linspace(0, len(ordered) - 1, 3, dtype=int)
    )
    cases: list[_Case] = []
    for rank, position in enumerate(positions, start=1):
        row = ordered.iloc[int(position)]
        cases.append(
            _Case(
                f"actual_contract_{rank}",
                float(row[columns.forward]),
                float(row[columns.strike]),
                float(row[columns.maturity]),
                float(row[columns.domestic_rate]),
                str(row[columns.option_type]),
                parameters.sigma,
                parameters.theta,
                parameters.nu,
                "validated_v3",
            )
        )
    return tuple(cases)


def _price(
    case: _Case,
    speed: float,
    config: COSConfig,
    *,
    anchor_config: COSConfig | None = None,
) -> float:
    if anchor_config is not None:
        return float(
            cos_normalised_sdc_vg_prices(
                case.forward,
                case.strike,
                case.maturity,
                case.domestic_rate,
                case.option_type,
                speed,
                case.sigma,
                case.theta,
                case.nu,
                increment_config=config,
                standard_anchor_config=anchor_config,
            )
        )
    return float(
        cos_sdc_vg_prices(
            case.forward,
            case.strike,
            case.maturity,
            case.domestic_rate,
            case.option_type,
            speed,
            case.sigma,
            case.theta,
            case.nu,
            config=config,
        )
    )


def _oracle(
    case: _Case,
    speed: float,
    config: OracleConfig,
) -> tuple[float, dict[str, Any]]:
    price, diagnostics = carr_madan_sdc_vg_price(
        case.forward,
        case.strike,
        case.maturity,
        case.domestic_rate,
        case.option_type,
        speed,
        case.sigma,
        case.theta,
        case.nu,
        config=config,
        return_diagnostics=True,
    )
    return float(price), diagnostics.to_dict()


def _configuration_rows(
    cases: tuple[_Case, ...],
    *,
    candidate: COSConfig,
    higher: COSConfig,
    wider: COSConfig,
    oracle_config: OracleConfig,
    anchor_config: COSConfig | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for case in cases:
        for speed in CLOCK_SPEED_GRID:
            cos_price = _price(
                case, speed, candidate, anchor_config=anchor_config
            )
            oracle_price, oracle_diagnostics = _oracle(
                case, speed, oracle_config
            )
            higher_price = _price(
                case, speed, higher, anchor_config=anchor_config
            )
            wider_price = _price(
                case, speed, wider, anchor_config=anchor_config
            )
            pricing_function = (
                cos_sdc_vg_prices
                if anchor_config is None
                else cos_normalised_sdc_vg_prices
            )
            pricing_keywords = (
                {"config": candidate}
                if anchor_config is None
                else {
                    "increment_config": candidate,
                    "standard_anchor_config": anchor_config,
                }
            )
            call = float(
                pricing_function(
                    case.forward,
                    case.strike,
                    case.maturity,
                    case.domestic_rate,
                    "call",
                    speed,
                    case.sigma,
                    case.theta,
                    case.nu,
                    **pricing_keywords,
                )
            )
            put = float(
                pricing_function(
                    case.forward,
                    case.strike,
                    case.maturity,
                    case.domestic_rate,
                    "put",
                    speed,
                    case.sigma,
                    case.theta,
                    case.nu,
                    **pricing_keywords,
                )
            )
            lower, upper, parity = forward_option_bounds(
                case.forward,
                case.strike,
                case.maturity,
                case.domestic_rate,
                case.option_type,
            )
            phi_zero = forward_sdc_vg_log_characteristic(
                0.0,
                case.forward,
                case.maturity,
                speed,
                case.sigma,
                case.theta,
                case.nu,
            )
            phi_minus_i = forward_sdc_vg_log_characteristic(
                -1j,
                case.forward,
                case.maturity,
                speed,
                case.sigma,
                case.theta,
                case.nu,
            )
            bound_violation = max(
                float(lower) - cos_price,
                cos_price - float(upper),
                0.0,
            )
            row = {
                "case_id": case.case_id,
                "source": case.source,
                "clock_speed": speed,
                "effective_vg_time": speed * case.maturity,
                "forward": case.forward,
                "strike": case.strike,
                "calendar_maturity": case.maturity,
                "domestic_rate": case.domestic_rate,
                "option_type": case.option_type,
                "sigma": case.sigma,
                "theta": case.theta,
                "nu": case.nu,
                "terms": candidate.terms,
                "truncation_l": candidate.truncation_l,
                "numerical_method": (
                    "raw_cos"
                    if anchor_config is None
                    else "standard_anchor_plus_high_order_clock_increment"
                ),
                "anchor_terms": (
                    np.nan if anchor_config is None else anchor_config.terms
                ),
                "anchor_truncation_l": (
                    np.nan
                    if anchor_config is None
                    else anchor_config.truncation_l
                ),
                "cos_price": cos_price,
                "oracle_price": oracle_price,
                "cos_oracle_absolute_difference": abs(
                    cos_price - oracle_price
                ),
                "difference_vs_higher_n": abs(
                    cos_price - higher_price
                ),
                "difference_vs_wider_l": abs(
                    cos_price - wider_price
                ),
                "parity_residual": abs(call - put - float(parity)),
                "bound_violation": bound_violation,
                "phi_zero_error": abs(complex(phi_zero) - 1.0),
                "martingale_error": abs(
                    complex(phi_minus_i) - case.forward
                ),
                **{
                    f"oracle_{name}": value
                    for name, value in oracle_diagnostics.items()
                },
            }
            row["validation_success"] = bool(
                np.isfinite(
                    np.asarray(
                        [
                            cos_price,
                            oracle_price,
                            higher_price,
                            wider_price,
                        ]
                    )
                ).all()
                and row["cos_oracle_absolute_difference"]
                <= COS_ORACLE_TOLERANCE
                and row["difference_vs_higher_n"]
                <= CONVERGENCE_TOLERANCE
                and row["difference_vs_wider_l"]
                <= CONVERGENCE_TOLERANCE
                and row["parity_residual"] <= PARITY_TOLERANCE
                and row["bound_violation"] <= BOUND_TOLERANCE
                and row["phi_zero_error"] <= 1.0e-12
                and row["martingale_error"] <= 1.0e-10
            )
            rows.append(row)
    grid = pd.DataFrame.from_records(rows)
    summary = {
        "terms": candidate.terms,
        "truncation_l": candidate.truncation_l,
        "numerical_method": (
            "raw_cos"
            if anchor_config is None
            else "standard_anchor_plus_high_order_clock_increment"
        ),
        "anchor_terms": (
            np.nan if anchor_config is None else anchor_config.terms
        ),
        "anchor_truncation_l": (
            np.nan
            if anchor_config is None
            else anchor_config.truncation_l
        ),
        "higher_terms": higher.terms,
        "wider_truncation_l": wider.truncation_l,
        "validation_rows": len(grid),
        "maximum_cos_oracle_absolute_difference": float(
            grid["cos_oracle_absolute_difference"].max()
        ),
        "maximum_difference_vs_higher_n": float(
            grid["difference_vs_higher_n"].max()
        ),
        "maximum_difference_vs_wider_l": float(
            grid["difference_vs_wider_l"].max()
        ),
        "maximum_parity_residual": float(
            grid["parity_residual"].max()
        ),
        "maximum_bound_violation": float(
            grid["bound_violation"].max()
        ),
        "maximum_phi_zero_error": float(grid["phi_zero_error"].max()),
        "maximum_martingale_error": float(
            grid["martingale_error"].max()
        ),
        "passes_all_gates": bool(grid["validation_success"].all()),
    }
    return grid, summary


def _brownian_rows(
    config: COSConfig,
    anchor_config: COSConfig,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for speed in CLOCK_SPEED_GRID:
        for option_type in ("call", "put"):
            vg_price = float(
                cos_normalised_sdc_vg_prices(
                    83.0,
                    83.25,
                    30.0 / 365.0,
                    0.065,
                    option_type,
                    speed,
                    0.15,
                    -0.05,
                    3.0e-7,
                    increment_config=config,
                    standard_anchor_config=anchor_config,
                )
            )
            black_price = float(
                black_sdc_forward_prices(
                    83.0,
                    83.25,
                    30.0 / 365.0,
                    0.065,
                    option_type,
                    speed,
                    0.15,
                )
            )
            rows.append(
                {
                    "check_type": "brownian_limit",
                    "clock_speed": speed,
                    "option_type": option_type,
                    "vg_price": vg_price,
                    "black_price": black_price,
                    "absolute_difference": abs(vg_price - black_price),
                    "tolerance": BROWNIAN_TOLERANCE,
                    "validation_success": (
                        abs(vg_price - black_price)
                        <= BROWNIAN_TOLERANCE
                    ),
                }
            )
    return pd.DataFrame.from_records(rows)


def _continuity_rows(
    frame: pd.DataFrame,
    parameters: VGParameters,
    window: RV20ClockWindow,
    config: COSConfig,
    anchor_config: COSConfig,
    columns: ValidatedV3Columns,
) -> pd.DataFrame:
    ordered = frame.sort_values(
        [
            columns.log_forward_moneyness,
            columns.option_type,
            columns.expiry_date,
            columns.strike,
        ],
        kind="stable",
    ).iloc[:8]
    records: list[dict[str, Any]] = []
    base_parameters = SDCVGParameters.from_standard(parameters, 0.0)
    base_speeds = window.clock_speed(
        ordered[columns.lagged_rv20].to_numpy(dtype=float), 0.0
    )
    base = np.asarray(
        cos_normalised_sdc_vg_prices(
            ordered[columns.forward].to_numpy(dtype=float),
            ordered[columns.strike].to_numpy(dtype=float),
            ordered[columns.maturity].to_numpy(dtype=float),
            ordered[columns.domestic_rate].to_numpy(dtype=float),
            ordered[columns.option_type].to_numpy(),
            base_speeds,
            base_parameters.sigma,
            base_parameters.theta,
            base_parameters.nu,
            increment_config=config,
            standard_anchor_config=anchor_config,
        ),
        dtype=float,
    )
    epsilon = 1.0e-7
    prices: dict[float, np.ndarray] = {}
    for beta in (-epsilon, epsilon):
        speeds = window.clock_speed(
            ordered[columns.lagged_rv20].to_numpy(dtype=float), beta
        )
        prices[beta] = np.asarray(
            cos_normalised_sdc_vg_prices(
                ordered[columns.forward].to_numpy(dtype=float),
                ordered[columns.strike].to_numpy(dtype=float),
                ordered[columns.maturity].to_numpy(dtype=float),
                ordered[columns.domestic_rate].to_numpy(dtype=float),
                ordered[columns.option_type].to_numpy(),
                speeds,
                parameters.sigma,
                parameters.theta,
                parameters.nu,
                increment_config=config,
                standard_anchor_config=anchor_config,
            ),
            dtype=float,
        )
    for position, (_, row) in enumerate(ordered.iterrows()):
        records.append(
            {
                "check_type": "beta_zero_continuity",
                "source_contract_id": row[columns.source_contract_id],
                "negative_beta": -epsilon,
                "positive_beta": epsilon,
                "negative_price": prices[-epsilon][position],
                "beta_zero_price": base[position],
                "positive_price": prices[epsilon][position],
                "maximum_one_sided_difference": max(
                    abs(prices[-epsilon][position] - base[position]),
                    abs(prices[epsilon][position] - base[position]),
                ),
                "symmetric_second_difference": abs(
                    prices[-epsilon][position]
                    - 2.0 * base[position]
                    + prices[epsilon][position]
                ),
            }
        )
    result = pd.DataFrame.from_records(records)
    result["validation_success"] = (
        result["maximum_one_sided_difference"].le(1.0e-6)
        & result["symmetric_second_difference"].le(1.0e-8)
    )
    return result


def run_sdc_vg_rv20_validation(
    reference_frame: pd.DataFrame,
    saved_standard: VGParameters,
    clock_window: RV20ClockWindow,
    *,
    oracle_config: OracleConfig | None = None,
    columns: ValidatedV3Columns | None = None,
) -> SDCValidationRun:
    """Validate state-clock process times before SDC calibration."""

    columns = columns or ValidatedV3Columns()
    oracle_config = oracle_config or OracleConfig()
    cases = (*_synthetic_cases(), *_actual_cases(
        reference_frame, saved_standard, columns
    ))
    primary_grid, primary_summary = _configuration_rows(
        cases,
        candidate=PRIMARY_CONFIG,
        higher=HIGHER_CONFIG,
        wider=WIDER_CONFIG,
        oracle_config=oracle_config,
    )
    escalated_grid, escalated_summary = _configuration_rows(
        cases,
        candidate=ESCALATED_CONFIG,
        higher=ESCALATED_HIGHER_CONFIG,
        wider=ESCALATED_WIDER_CONFIG,
        oracle_config=oracle_config,
    )
    anchored_grid, anchored_summary = _configuration_rows(
        cases,
        candidate=ESCALATED_CONFIG,
        higher=ESCALATED_HIGHER_CONFIG,
        wider=ESCALATED_WIDER_CONFIG,
        oracle_config=oracle_config,
        anchor_config=PRIMARY_CONFIG,
    )
    summaries = [
        primary_summary,
        escalated_summary,
        anchored_summary,
    ]
    grids = [primary_grid, escalated_grid, anchored_grid]
    if not escalated_summary["passes_all_gates"]:
        raise SDCVGRV20Error(
            "escalated raw SDC COS configuration failed a required gate"
        )
    if not anchored_summary["passes_all_gates"]:
        raise SDCVGRV20Error(
            "exactly nested anchored SDC COS configuration failed a gate"
        )
    selected = ESCALATED_CONFIG
    selected_grid = anchored_grid
    nesting = verify_nested_standard_vg(
        reference_frame,
        saved_standard,
        clock_window,
        cos_config=selected,
        standard_anchor_cos_config=PRIMARY_CONFIG,
        columns=columns,
    )
    brownian = _brownian_rows(selected, PRIMARY_CONFIG)
    continuity = _continuity_rows(
        reference_frame,
        saved_standard,
        clock_window,
        selected,
        PRIMARY_CONFIG,
        columns,
    )
    configuration_summary = pd.DataFrame.from_records(summaries)
    convergence = pd.concat(
        [
            *[
                grid.assign(check_type="state_clock_configuration")
                for grid in grids
            ],
            brownian,
            continuity,
        ],
        ignore_index=True,
        sort=False,
    )
    chosen_summary = anchored_summary
    summary = {
        "overall_validation_pass": bool(
            chosen_summary["passes_all_gates"]
            and brownian["validation_success"].all()
            and continuity["validation_success"].all()
            and nesting["maximum_absolute_price_difference"]
            <= 5.0e-12
            and nesting["maximum_absolute_metric_difference"]
            <= 1.0e-12
        ),
        "clock_speed_grid": list(CLOCK_SPEED_GRID),
        "validation_cases": len(cases),
        "validation_grid_rows": len(selected_grid),
        "selected_cos": asdict(selected),
        "standard_anchor_cos": asdict(PRIMARY_CONFIG),
        "numerical_method": (
            "N=8192,L=10 Standard anchor plus N=16384,L=10 "
            "state-clock increment"
        ),
        "raw_production_configuration_passed": bool(
            primary_summary["passes_all_gates"]
        ),
        "raw_escalated_configuration_passed": bool(
            escalated_summary["passes_all_gates"]
        ),
        "production_configuration_escalated": True,
        "maximum_cos_oracle_absolute_difference": (
            chosen_summary[
                "maximum_cos_oracle_absolute_difference"
            ]
        ),
        "maximum_difference_vs_higher_n": (
            chosen_summary["maximum_difference_vs_higher_n"]
        ),
        "maximum_difference_vs_wider_l": (
            chosen_summary["maximum_difference_vs_wider_l"]
        ),
        "maximum_parity_residual": (
            chosen_summary["maximum_parity_residual"]
        ),
        "maximum_bound_violation": (
            chosen_summary["maximum_bound_violation"]
        ),
        "maximum_phi_zero_error": (
            chosen_summary["maximum_phi_zero_error"]
        ),
        "maximum_martingale_error": (
            chosen_summary["maximum_martingale_error"]
        ),
        "maximum_brownian_limit_difference": float(
            brownian["absolute_difference"].max()
        ),
        "maximum_beta_zero_price_difference": (
            nesting["maximum_absolute_price_difference"]
        ),
        "maximum_beta_zero_metric_difference": (
            nesting["maximum_absolute_metric_difference"]
        ),
        "maximum_beta_zero_continuity_one_sided_difference": float(
            continuity["maximum_one_sided_difference"].max()
        ),
        "maximum_beta_zero_symmetric_second_difference": float(
            continuity["symmetric_second_difference"].max()
        ),
        "tolerances": {
            "cos_oracle": COS_ORACLE_TOLERANCE,
            "higher_n": CONVERGENCE_TOLERANCE,
            "wider_l": CONVERGENCE_TOLERANCE,
            "parity": PARITY_TOLERANCE,
            "bounds": BOUND_TOLERANCE,
            "brownian": BROWNIAN_TOLERANCE,
        },
    }
    if not summary["overall_validation_pass"]:
        raise SDCVGRV20Error(
            "SDC state-clock numerical validation did not pass"
        )
    return SDCValidationRun(
        validation_grid=selected_grid,
        convergence=convergence,
        configuration_summary=configuration_summary,
        selected_config=selected,
        summary=summary,
    )


def validate_fitted_clock_oracle(
    frame: pd.DataFrame,
    parameters: SDCVGParameters,
    clock_window: RV20ClockWindow,
    *,
    cos_config: COSConfig,
    oracle_config: OracleConfig | None = None,
    columns: ValidatedV3Columns | None = None,
    contracts: int = 3,
) -> pd.DataFrame:
    """Validate deterministic contracts at the final fitted clock speed."""

    columns = columns or ValidatedV3Columns()
    oracle_config = oracle_config or OracleConfig()
    ordered = frame.sort_values(
        [
            columns.log_forward_moneyness,
            columns.option_type,
            columns.expiry_date,
            columns.strike,
            columns.source_contract_id,
        ],
        kind="stable",
    )
    positions = np.unique(
        np.linspace(0, len(ordered) - 1, min(contracts, len(ordered)), dtype=int)
    )
    records: list[dict[str, Any]] = []
    for rank, position in enumerate(positions, start=1):
        row = ordered.iloc[int(position)]
        speed = float(
            clock_window.clock_speed(
                [float(row[columns.lagged_rv20])], parameters.beta
            )[0]
        )
        cos_price = float(
            cos_normalised_sdc_vg_prices(
                float(row[columns.forward]),
                float(row[columns.strike]),
                float(row[columns.maturity]),
                float(row[columns.domestic_rate]),
                row[columns.option_type],
                speed,
                parameters.sigma,
                parameters.theta,
                parameters.nu,
                increment_config=cos_config,
                standard_anchor_config=PRIMARY_CONFIG,
            )
        )
        oracle_price, diagnostics = carr_madan_sdc_vg_price(
            float(row[columns.forward]),
            float(row[columns.strike]),
            float(row[columns.maturity]),
            float(row[columns.domestic_rate]),
            row[columns.option_type],
            speed,
            parameters.sigma,
            parameters.theta,
            parameters.nu,
            config=oracle_config,
            return_diagnostics=True,
        )
        difference = abs(cos_price - float(oracle_price))
        if difference > COS_ORACLE_TOLERANCE:
            raise SDCVGRV20Error(
                "fitted-clock COS/oracle difference exceeds tolerance"
            )
        records.append(
            {
                "oracle_selection_rank": rank,
                "source_contract_id": row[columns.source_contract_id],
                "clock_speed": speed,
                "effective_vg_time": (
                    speed * float(row[columns.maturity])
                ),
                "cos_price": cos_price,
                "oracle_price": float(oracle_price),
                "cos_oracle_absolute_difference": difference,
                "validation_success": True,
                **{
                    f"oracle_{name}": value
                    for name, value in diagnostics.to_dict().items()
                },
            }
        )
    return pd.DataFrame.from_records(records)


__all__ = [
    "BOUND_TOLERANCE",
    "BROWNIAN_TOLERANCE",
    "CLOCK_SPEED_GRID",
    "CONVERGENCE_TOLERANCE",
    "COS_ORACLE_TOLERANCE",
    "PARITY_TOLERANCE",
    "SDCValidationRun",
    "run_sdc_vg_rv20_validation",
    "validate_fitted_clock_oracle",
]
