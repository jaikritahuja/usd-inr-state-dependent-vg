"""Numerical validation of the VG v2 pricer.

The module produces two tables used to choose the production COS
configuration:

* an option grid priced by COS and by the adaptive Carr--Madan reference
  pricer; and
* a convergence table with the ``N``/``L`` sweep, two tighter COS
  comparisons, and a Brownian-limit sequence.

No market data or model results are used.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np
import pandas as pd

from options_study.models.vg_pricing import (
    COSConfig,
    OracleConfig,
    VGPricingError,
    carr_madan_vg_price,
    cos_vg_prices,
    garman_kohlhagen_prices,
    vg_admissibility_margin,
)


MARKET_TICK = 0.0025
COS_ORACLE_ABSOLUTE_TOLERANCE = 2.5e-5
PRODUCTION_CHANGE_TOLERANCE = 2.5e-5
PARITY_TOLERANCE = 1.0e-9
BOUND_TOLERANCE = 1.0e-9
RELATIVE_ERROR_FLOOR = 1.0e-12

PRODUCTION_COS_CONFIG = COSConfig(terms=8192, truncation_l=10.0)
HIGHER_ORDER_COS_CONFIG = COSConfig(terms=16384, truncation_l=10.0)
WIDER_INTERVAL_COS_CONFIG = COSConfig(terms=8192, truncation_l=12.0)

CANDIDATE_TERM_COUNTS = (128, 256, 512, 1024)
CANDIDATE_TRUNCATION_LEVELS = (8.0, 10.0, 12.0, 14.0)
BROWNIAN_LIMIT_NU_VALUES = (1.0e-3, 1.0e-4, 1.0e-5, 1.0e-6)


@dataclass(frozen=True)
class VGValidationRun:
    """Numerical validation tables and their summary."""

    validation_grid: pd.DataFrame
    convergence: pd.DataFrame
    summary: dict[str, float | int | bool]


@dataclass(frozen=True)
class _EconomicCase:
    """One market and parameter configuration before call/put expansion."""

    case_id: str
    coverage_note: str
    spot: float
    strike: float
    maturity_days: int
    domestic_rate: float
    foreign_rate: float
    sigma: float
    theta: float
    nu: float


_ECONOMIC_CASES = (
    _EconomicCase(
        "seven_day_low_strike",
        "7-day, deep low strike, low sigma, negative theta, small nu",
        82.80,
        78.50,
        7,
        0.065,
        0.052,
        0.08,
        -0.12,
        0.03,
    ),
    _EconomicCase(
        "seven_day_atm_negative_theta",
        "7-day, ATM, low sigma, negative theta",
        82.80,
        82.80,
        7,
        0.065,
        0.052,
        0.12,
        -0.20,
        0.15,
    ),
    _EconomicCase(
        "seven_day_high_strike_positive_theta",
        "7-day, deep high strike, positive theta",
        82.80,
        87.00,
        7,
        0.065,
        0.052,
        0.15,
        0.18,
        0.25,
    ),
    _EconomicCase(
        "fourteen_day_small_nu",
        "14-day, near ATM, very low sigma and small nu",
        83.10,
        83.00,
        14,
        0.064,
        0.051,
        0.06,
        0.00,
        0.01,
    ),
    _EconomicCase(
        "thirty_day_negative_theta",
        "30-day, low strike, moderate sigma, negative theta and medium nu",
        83.00,
        81.00,
        30,
        0.066,
        0.053,
        0.20,
        -0.35,
        0.50,
    ),
    _EconomicCase(
        "thirty_day_positive_theta",
        "30-day, high strike, moderate sigma, positive theta and medium nu",
        83.00,
        85.00,
        30,
        0.066,
        0.053,
        0.20,
        0.30,
        0.50,
    ),
    _EconomicCase(
        "forty_five_day_atm",
        "45-day, ATM, moderate sigma and nu",
        83.25,
        83.25,
        45,
        0.067,
        0.052,
        0.20,
        -0.10,
        0.50,
    ),
    _EconomicCase(
        "ninety_day_large_nu",
        "90-day, ATM, moderate sigma and large nu",
        82.50,
        82.76487635585001,
        90,
        0.065,
        0.052,
        0.18,
        -0.10,
        2.00,
    ),
    _EconomicCase(
        "ninety_day_low_strike",
        "90-day, deep low strike, moderate sigma and positive theta",
        83.50,
        77.00,
        90,
        0.068,
        0.051,
        0.25,
        0.15,
        0.80,
    ),
    _EconomicCase(
        "ninety_day_high_strike",
        "90-day, deep high strike, moderate sigma and negative theta",
        83.50,
        90.00,
        90,
        0.068,
        0.051,
        0.25,
        -0.25,
        0.80,
    ),
    _EconomicCase(
        "near_admissibility_boundary",
        "30-day, positive theta, close to but inside martingale boundary",
        83.00,
        84.00,
        30,
        0.066,
        0.052,
        0.20,
        1.88,
        0.50,
    ),
    _EconomicCase(
        "near_brownian",
        "60-day near-Brownian limit",
        82.00,
        83.00,
        60,
        0.065,
        0.050,
        0.20,
        -0.05,
        1.0e-6,
    ),
    _EconomicCase(
        "legacy_style_seven_day",
        "legacy worst-case style spot, strike and 7-day maturity",
        82.94,
        82.25,
        7,
        0.065,
        0.052,
        0.14,
        -0.20,
        0.15,
    ),
)


def build_vg_validation_grid() -> pd.DataFrame:
    """Return the validation grid, including calls and puts."""

    records: list[dict[str, Any]] = []
    for case_order, case in enumerate(_ECONOMIC_CASES):
        maturity = case.maturity_days / 365.0
        forward = case.spot * math.exp(
            (case.domestic_rate - case.foreign_rate) * maturity
        )
        log_forward_moneyness = math.log(case.strike / forward)
        margin = vg_admissibility_margin(case.sigma, case.theta, case.nu)
        for option_order, option_type in enumerate(("call", "put")):
            if abs(log_forward_moneyness) <= 2.5e-3:
                moneyness = "ATM"
            elif option_type == "call":
                moneyness = "ITM" if case.strike < forward else "OTM"
            else:
                moneyness = "ITM" if case.strike > forward else "OTM"
            if (
                moneyness != "ATM"
                and abs(log_forward_moneyness) >= 4.0e-2
            ):
                moneyness = f"deep_{moneyness}"
            records.append(
                {
                    "validation_id": f"{case.case_id}_{option_type}",
                    "case_id": case.case_id,
                    "case_order": case_order,
                    "option_order": option_order,
                    "coverage_note": case.coverage_note,
                    "option_type": option_type,
                    "option_moneyness": moneyness,
                    "spot": case.spot,
                    "strike": case.strike,
                    "maturity_days": case.maturity_days,
                    "maturity": maturity,
                    "day_count_convention": "ACT/365",
                    "domestic_rate": case.domestic_rate,
                    "foreign_rate": case.foreign_rate,
                    "forward": forward,
                    "log_forward_moneyness": log_forward_moneyness,
                    "sigma": case.sigma,
                    "theta": case.theta,
                    "nu": case.nu,
                    "admissibility_margin": margin,
                }
            )
    return pd.DataFrame.from_records(records)


def _option_bounds(row: pd.Series) -> tuple[float, float, float]:
    maturity = float(row["maturity"])
    discounted_spot = float(row["spot"]) * math.exp(
        -float(row["foreign_rate"]) * maturity
    )
    discounted_strike = float(row["strike"]) * math.exp(
        -float(row["domestic_rate"]) * maturity
    )
    parity = discounted_spot - discounted_strike
    if row["option_type"] == "call":
        return max(parity, 0.0), discounted_spot, parity
    return max(-parity, 0.0), discounted_strike, parity


def _bound_violation(price: float, lower: float, upper: float) -> float:
    if not math.isfinite(price):
        return float("nan")
    return max(lower - price, price - upper, 0.0)


def _price_cos_row(
    row: pd.Series,
    config: COSConfig,
) -> tuple[float, dict[str, Any]]:
    price, diagnostics = cos_vg_prices(
        float(row["spot"]),
        float(row["strike"]),
        float(row["maturity"]),
        float(row["domestic_rate"]),
        float(row["foreign_rate"]),
        str(row["option_type"]),
        float(row["sigma"]),
        float(row["theta"]),
        float(row["nu"]),
        config=config,
        return_diagnostics=True,
    )
    return float(price), diagnostics.to_dict()


def _price_oracle_row(
    row: pd.Series,
    config: OracleConfig,
) -> tuple[float, dict[str, Any]]:
    price, diagnostics = carr_madan_vg_price(
        float(row["spot"]),
        float(row["strike"]),
        float(row["maturity"]),
        float(row["domestic_rate"]),
        float(row["foreign_rate"]),
        str(row["option_type"]),
        float(row["sigma"]),
        float(row["theta"]),
        float(row["nu"]),
        config=config,
        return_diagnostics=True,
    )
    return float(price), diagnostics.to_dict()


def _add_pairwise_parity_residual(
    frame: pd.DataFrame,
    *,
    price_column: str,
    output_column: str,
    group_columns: list[str],
) -> None:
    frame[output_column] = np.nan
    grouping: str | list[str] = (
        group_columns[0] if len(group_columns) == 1 else group_columns
    )
    for _, indices in frame.groupby(grouping, sort=False).groups.items():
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


def evaluate_vg_validation_grid(
    *,
    cos_config: COSConfig | None = None,
    oracle_config: OracleConfig | None = None,
) -> pd.DataFrame:
    """Price the validation grid with COS and the reference pricer.

    Numerical failures are recorded in the returned frame so that one failed
    case does not stop the whole validation run.
    """

    cos_config = cos_config or PRODUCTION_COS_CONFIG
    oracle_config = oracle_config or OracleConfig()
    cos_config.validate()
    oracle_config.validate()
    frame = build_vg_validation_grid()
    records: list[dict[str, Any]] = []
    for _, row in frame.iterrows():
        record = row.to_dict()
        lower, upper, parity = _option_bounds(row)
        record.update(
            {
                "lower_bound": lower,
                "upper_bound": upper,
                "parity_value": parity,
                "market_tick": MARKET_TICK,
                "cos_terms": cos_config.terms,
                "cos_truncation_l": cos_config.truncation_l,
                "cos_success": False,
                "cos_failure": "",
                "cos_price": np.nan,
                "cos_bound_violation": np.nan,
                "oracle_success": False,
                "oracle_failure": "",
                "oracle_price": np.nan,
                "oracle_bound_violation": np.nan,
            }
        )
        try:
            cos_price, cos_diagnostics = _price_cos_row(row, cos_config)
            record.update(
                {
                    "cos_success": True,
                    "cos_price": cos_price,
                    "cos_bound_violation": _bound_violation(
                        cos_price, lower, upper
                    ),
                    **{
                        f"cos_{key}": value
                        for key, value in cos_diagnostics.items()
                        if key not in {"terms", "truncation_l"}
                    },
                }
            )
        except (VGPricingError, ValueError) as exc:
            record["cos_failure"] = str(exc)
        try:
            oracle_price, oracle_diagnostics = _price_oracle_row(
                row, oracle_config
            )
            record.update(
                {
                    "oracle_success": True,
                    "oracle_price": oracle_price,
                    "oracle_bound_violation": _bound_violation(
                        oracle_price, lower, upper
                    ),
                    **{
                        f"oracle_{key}": value
                        for key, value in oracle_diagnostics.items()
                    },
                }
            )
        except (VGPricingError, ValueError) as exc:
            record["oracle_failure"] = str(exc)
        records.append(record)

    evaluated = pd.DataFrame.from_records(records)
    difference = evaluated["cos_price"] - evaluated["oracle_price"]
    evaluated["cos_oracle_signed_error"] = difference
    evaluated["cos_oracle_absolute_error"] = difference.abs()
    denominator = evaluated["oracle_price"].abs().clip(
        lower=RELATIVE_ERROR_FLOOR
    )
    evaluated["cos_oracle_relative_error"] = (
        evaluated["cos_oracle_absolute_error"] / denominator
    )
    evaluated["cos_oracle_error_fraction_of_tick"] = (
        evaluated["cos_oracle_absolute_error"] / MARKET_TICK
    )
    _add_pairwise_parity_residual(
        evaluated,
        price_column="cos_price",
        output_column="cos_parity_residual",
        group_columns=["case_id"],
    )
    _add_pairwise_parity_residual(
        evaluated,
        price_column="oracle_price",
        output_column="oracle_parity_residual",
        group_columns=["case_id"],
    )
    evaluated["validation_success"] = (
        evaluated["cos_success"]
        & evaluated["oracle_success"]
        & (evaluated["cos_oracle_absolute_error"]
           <= COS_ORACLE_ABSOLUTE_TOLERANCE)
        & (evaluated["cos_parity_residual"] <= PARITY_TOLERANCE)
        & (evaluated["oracle_parity_residual"] <= PARITY_TOLERANCE)
        & (evaluated["cos_bound_violation"] <= BOUND_TOLERANCE)
        & (evaluated["oracle_bound_violation"] <= BOUND_TOLERANCE)
    )
    return evaluated.sort_values(
        ["case_order", "option_order"], kind="stable"
    ).reset_index(drop=True)


def cos_convergence_configurations() -> tuple[tuple[str, COSConfig], ...]:
    """Return the sequence of COS configurations to test."""

    candidate = tuple(
        (
            "candidate",
            COSConfig(terms=terms, truncation_l=truncation_l),
        )
        for terms in CANDIDATE_TERM_COUNTS
        for truncation_l in CANDIDATE_TRUNCATION_LEVELS
    )
    return (
        *candidate,
        ("production", PRODUCTION_COS_CONFIG),
        ("higher_n", HIGHER_ORDER_COS_CONFIG),
        ("wider_l", WIDER_INTERVAL_COS_CONFIG),
    )


def _evaluate_configuration_rows(
    validation_grid: pd.DataFrame,
    configurations: Iterable[tuple[str, COSConfig]],
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for configuration_order, (role, config) in enumerate(configurations):
        config.validate()
        for _, row in validation_grid.iterrows():
            lower = float(row["lower_bound"])
            upper = float(row["upper_bound"])
            record: dict[str, Any] = {
                "check_type": "cos_configuration",
                "configuration_order": configuration_order,
                "configuration_role": role,
                "terms": config.terms,
                "truncation_l": config.truncation_l,
                "validation_id": row["validation_id"],
                "case_id": row["case_id"],
                "case_order": int(row["case_order"]),
                "option_order": int(row["option_order"]),
                "coverage_note": row["coverage_note"],
                "option_type": row["option_type"],
                "spot": float(row["spot"]),
                "strike": float(row["strike"]),
                "maturity_days": int(row["maturity_days"]),
                "maturity": float(row["maturity"]),
                "domestic_rate": float(row["domestic_rate"]),
                "foreign_rate": float(row["foreign_rate"]),
                "sigma": float(row["sigma"]),
                "theta": float(row["theta"]),
                "nu": float(row["nu"]),
                "admissibility_margin": float(row["admissibility_margin"]),
                "parity_value": float(row["parity_value"]),
                "reference_method": "adaptive_carr_madan",
                "reference_price": float(row["oracle_price"]),
                "production_price": float(row["cos_price"]),
                "success": False,
                "failure": "",
                "cos_price": np.nan,
                "absolute_error": np.nan,
                "relative_error": np.nan,
                "error_fraction_of_tick": np.nan,
                "difference_from_production": np.nan,
                "bound_violation": np.nan,
                "brownian_error_ratio_to_previous": np.nan,
                "brownian_error_monotone": pd.NA,
            }
            if (
                not math.isfinite(float(row["oracle_price"]))
                or not math.isfinite(float(row["cos_price"]))
            ):
                record["failure"] = (
                    "production or adaptive-oracle reference is unavailable"
                )
                records.append(record)
                continue
            try:
                price, _ = _price_cos_row(row, config)
                absolute_error = abs(price - float(row["oracle_price"]))
                record.update(
                    {
                        "success": True,
                        "cos_price": price,
                        "absolute_error": absolute_error,
                        "relative_error": absolute_error
                        / max(
                            abs(float(row["oracle_price"])),
                            RELATIVE_ERROR_FLOOR,
                        ),
                        "error_fraction_of_tick": absolute_error / MARKET_TICK,
                        "difference_from_production": abs(
                            price - float(row["cos_price"])
                        ),
                        "bound_violation": _bound_violation(
                            price, lower, upper
                        ),
                    }
                )
            except (VGPricingError, ValueError) as exc:
                record["failure"] = str(exc)
            records.append(record)
    return records


def evaluate_brownian_limit(
    *,
    cos_config: COSConfig | None = None,
) -> pd.DataFrame:
    """Return a call/put sequence showing convergence to GK as ``nu -> 0``."""

    cos_config = cos_config or PRODUCTION_COS_CONFIG
    cos_config.validate()
    market = {
        "spot": 82.0,
        "strike": 83.0,
        "maturity_days": 60,
        "maturity": 60.0 / 365.0,
        "domestic_rate": 0.065,
        "foreign_rate": 0.050,
        "sigma": 0.20,
        "theta": -0.05,
    }
    records: list[dict[str, Any]] = []
    for option_order, option_type in enumerate(("call", "put")):
        reference = float(
            garman_kohlhagen_prices(
                market["spot"],
                market["strike"],
                market["maturity"],
                market["domestic_rate"],
                market["foreign_rate"],
                option_type,
                market["sigma"],
            )
        )
        previous_error: float | None = None
        for sequence_order, nu in enumerate(BROWNIAN_LIMIT_NU_VALUES):
            price = float(
                cos_vg_prices(
                    market["spot"],
                    market["strike"],
                    market["maturity"],
                    market["domestic_rate"],
                    market["foreign_rate"],
                    option_type,
                    market["sigma"],
                    market["theta"],
                    nu,
                    config=cos_config,
                )
            )
            absolute_error = abs(price - reference)
            lower, upper, parity = _option_bounds(
                pd.Series({**market, "option_type": option_type})
            )
            error_ratio = (
                absolute_error / previous_error
                if previous_error is not None and previous_error > 0
                else np.nan
            )
            monotone: Any
            monotone = (
                absolute_error < previous_error
                if previous_error is not None
                else pd.NA
            )
            records.append(
                {
                    "check_type": "brownian_limit",
                    "configuration_order": sequence_order,
                    "configuration_role": "brownian_limit",
                    "terms": cos_config.terms,
                    "truncation_l": cos_config.truncation_l,
                    "validation_id": (
                        f"brownian_nu_{nu:.0e}_{option_type}"
                    ),
                    "case_id": f"brownian_nu_{nu:.0e}",
                    "case_order": sequence_order,
                    "option_order": option_order,
                    "coverage_note": "VG convergence to Garman-Kohlhagen",
                    "option_type": option_type,
                    **market,
                    "nu": nu,
                    "admissibility_margin": vg_admissibility_margin(
                        market["sigma"], market["theta"], nu
                    ),
                    "parity_value": parity,
                    "reference_method": "garman_kohlhagen",
                    "reference_price": reference,
                    "production_price": price,
                    "success": True,
                    "failure": "",
                    "cos_price": price,
                    "absolute_error": absolute_error,
                    "relative_error": absolute_error
                    / max(abs(reference), RELATIVE_ERROR_FLOOR),
                    "error_fraction_of_tick": absolute_error / MARKET_TICK,
                    "difference_from_production": 0.0,
                    "bound_violation": _bound_violation(
                        price, lower, upper
                    ),
                    "brownian_error_ratio_to_previous": error_ratio,
                    "brownian_error_monotone": monotone,
                }
            )
            previous_error = absolute_error
    frame = pd.DataFrame.from_records(records)
    _add_pairwise_parity_residual(
        frame,
        price_column="cos_price",
        output_column="parity_residual",
        group_columns=["case_id", "terms", "truncation_l"],
    )
    return frame


def evaluate_cos_convergence(
    validation_grid: pd.DataFrame,
    *,
    configurations: Iterable[tuple[str, COSConfig]] | None = None,
    include_brownian_limit: bool = True,
    brownian_cos_config: COSConfig | None = None,
) -> pd.DataFrame:
    """Evaluate the COS configurations and the tighter comparisons.

    ``validation_grid`` should be the output of
    :func:`evaluate_vg_validation_grid`, so that each COS row can reuse the
    reference price without repeating the integration.
    """

    required = {
        "validation_id",
        "case_id",
        "option_type",
        "oracle_price",
        "cos_price",
        "lower_bound",
        "upper_bound",
        "parity_value",
    }
    missing = sorted(required.difference(validation_grid.columns))
    if missing:
        raise ValueError(
            "evaluated validation grid is missing columns: "
            + ", ".join(missing)
        )
    configuration_sequence = tuple(
        configurations or cos_convergence_configurations()
    )
    records = _evaluate_configuration_rows(
        validation_grid, configuration_sequence
    )
    convergence = pd.DataFrame.from_records(records)
    _add_pairwise_parity_residual(
        convergence,
        price_column="cos_price",
        output_column="parity_residual",
        group_columns=[
            "case_id",
            "configuration_role",
            "terms",
            "truncation_l",
        ],
    )
    if include_brownian_limit:
        convergence = pd.concat(
            [
                convergence,
                evaluate_brownian_limit(cos_config=brownian_cos_config),
            ],
            ignore_index=True,
            sort=False,
        )
    convergence["reference_tolerance_pass"] = (
        convergence["absolute_error"] <= COS_ORACLE_ABSOLUTE_TOLERANCE
    )
    convergence["parity_tolerance_pass"] = (
        convergence["parity_residual"] <= PARITY_TOLERANCE
    )
    convergence["bound_tolerance_pass"] = (
        convergence["bound_violation"] <= BOUND_TOLERANCE
    )
    compared_configuration = convergence["configuration_role"].isin(
        ["higher_n", "wider_l"]
    )
    convergence["production_change_tolerance_pass"] = pd.array(
        [pd.NA] * len(convergence), dtype="boolean"
    )
    convergence.loc[
        compared_configuration, "production_change_tolerance_pass"
    ] = (
        convergence.loc[
            compared_configuration, "difference_from_production"
        ]
        <= PRODUCTION_CHANGE_TOLERANCE
    )
    return convergence.sort_values(
        [
            "check_type",
            "configuration_order",
            "terms",
            "truncation_l",
            "case_order",
            "option_order",
        ],
        kind="stable",
    ).reset_index(drop=True)


def summarise_vg_validation(
    validation_grid: pd.DataFrame,
    convergence: pd.DataFrame,
) -> dict[str, float | int | bool]:
    """Return summary validation and convergence metrics."""

    validation_failures = int((~validation_grid["validation_success"]).sum())
    cos_rows = convergence.loc[
        convergence["check_type"] == "cos_configuration"
    ]
    candidate_rows = cos_rows.loc[
        cos_rows["configuration_role"] == "candidate"
    ]
    candidate_maximum_errors = candidate_rows.groupby(
        ["terms", "truncation_l"],
        sort=True,
    )["absolute_error"].max()
    higher_n = cos_rows.loc[
        cos_rows["configuration_role"] == "higher_n",
        "difference_from_production",
    ]
    wider_l = cos_rows.loc[
        cos_rows["configuration_role"] == "wider_l",
        "difference_from_production",
    ]
    brownian = convergence.loc[
        convergence["check_type"] == "brownian_limit"
    ]
    smallest_nu = brownian.loc[
        brownian["nu"] == min(BROWNIAN_LIMIT_NU_VALUES)
    ]

    maximum_cos_oracle = float(
        validation_grid["cos_oracle_absolute_error"].max()
    )
    maximum_cos_parity = float(validation_grid["cos_parity_residual"].max())
    maximum_oracle_parity = float(
        validation_grid["oracle_parity_residual"].max()
    )
    maximum_bound_violation = float(
        max(
            validation_grid["cos_bound_violation"].max(),
            validation_grid["oracle_bound_violation"].max(),
            convergence["bound_violation"].max(),
        )
    )
    maximum_higher_n_change = float(higher_n.max())
    maximum_wider_l_change = float(wider_l.max())
    maximum_production_change = max(
        maximum_higher_n_change, maximum_wider_l_change
    )
    brownian_monotone = bool(
        brownian["brownian_error_monotone"].dropna().astype(bool).all()
    )
    summary: dict[str, float | int | bool] = {
        "validation_grid_rows": int(len(validation_grid)),
        "validation_failure_count": validation_failures,
        "maximum_cos_oracle_absolute_error": maximum_cos_oracle,
        "maximum_cos_oracle_relative_error": float(
            validation_grid["cos_oracle_relative_error"].max()
        ),
        "maximum_cos_parity_residual": maximum_cos_parity,
        "maximum_oracle_parity_residual": maximum_oracle_parity,
        "maximum_parity_residual": max(
            maximum_cos_parity, maximum_oracle_parity
        ),
        "maximum_bound_violation": maximum_bound_violation,
        "maximum_higher_n_difference": maximum_higher_n_change,
        "maximum_wider_l_difference": maximum_wider_l_change,
        "maximum_production_configuration_change": (
            maximum_production_change
        ),
        "cos_configuration_rows": int(len(cos_rows)),
        "candidate_configuration_rows": int(len(candidate_rows)),
        "candidate_configurations_evaluated": int(
            len(candidate_maximum_errors)
        ),
        "candidate_configurations_meeting_tolerance": int(
            (candidate_maximum_errors <= COS_ORACLE_ABSOLUTE_TOLERANCE).sum()
        ),
        "best_candidate_maximum_absolute_error": float(
            candidate_maximum_errors.min()
        ),
        "candidate_configuration_failures": int(
            (~candidate_rows["success"]).sum()
        ),
        "brownian_limit_rows": int(len(brownian)),
        "brownian_errors_strictly_decrease": brownian_monotone,
        "brownian_smallest_nu_maximum_absolute_error": float(
            smallest_nu["absolute_error"].max()
        ),
        "cos_oracle_tolerance_pass": (
            maximum_cos_oracle <= COS_ORACLE_ABSOLUTE_TOLERANCE
        ),
        "production_convergence_tolerance_pass": (
            maximum_production_change <= PRODUCTION_CHANGE_TOLERANCE
        ),
        "parity_tolerance_pass": (
            max(maximum_cos_parity, maximum_oracle_parity)
            <= PARITY_TOLERANCE
        ),
        "bound_tolerance_pass": (
            maximum_bound_violation <= BOUND_TOLERANCE
        ),
    }
    summary["overall_validation_pass"] = bool(
        validation_failures == 0
        and summary["cos_oracle_tolerance_pass"]
        and summary["production_convergence_tolerance_pass"]
        and summary["parity_tolerance_pass"]
        and summary["bound_tolerance_pass"]
        and brownian_monotone
    )
    return summary


def run_vg_pricer_validation(
    *,
    cos_config: COSConfig | None = None,
    oracle_config: OracleConfig | None = None,
) -> VGValidationRun:
    """Run the full VG pricer validation in memory."""

    production_config = cos_config or PRODUCTION_COS_CONFIG
    validation_grid = evaluate_vg_validation_grid(
        cos_config=production_config,
        oracle_config=oracle_config,
    )
    configurations = list(cos_convergence_configurations())
    if production_config != PRODUCTION_COS_CONFIG:
        configurations = [
            item for item in configurations if item[0] != "production"
        ]
        configurations.append(("production", production_config))
    convergence = evaluate_cos_convergence(
        validation_grid,
        configurations=configurations,
        include_brownian_limit=True,
        brownian_cos_config=production_config,
    )
    summary = summarise_vg_validation(validation_grid, convergence)
    return VGValidationRun(validation_grid, convergence, summary)
