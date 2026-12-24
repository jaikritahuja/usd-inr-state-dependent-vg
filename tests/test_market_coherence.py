"""Tests for the USD/INR market-coherence diagnostics."""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import math
import zipfile
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from options_study.analysis.market_coherence import (
    MARKET_TICK_INR,
    MarketCoherenceError,
    build_date_expiry_summary,
    build_matched_option_pairs,
    build_segment_summary,
    evaluate_candidate_specifications,
    parse_usdinr_futures_archive,
    validate_test_option_rows,
)

from options_study.paths import PROJECT_ROOT  # noqa: E402


def _option_rows(
    *,
    residuals: tuple[float, ...] = (0.01, -0.005, 0.02),
) -> pd.DataFrame:
    trade_date = pd.Timestamp("2024-03-22")
    expiry_date = pd.Timestamp("2024-04-26")
    maturity = 35.0 / 365.0
    spot = 83.3546
    domestic = 0.068
    foreign = 0.053
    strikes = (83.0, 83.25, 83.5)
    rows: list[dict[str, object]] = []
    for strike, residual in zip(strikes, residuals, strict=True):
        parity_value = (
            spot * math.exp(-foreign * maturity)
            - strike * math.exp(-domestic * maturity)
        )
        put_close = 0.4 + abs(strike - spot)
        call_close = put_close + parity_value + residual
        put_settlement = put_close + 0.01
        settlement_residual = residual / 2.0
        call_settlement = (
            put_settlement + parity_value + settlement_residual
        )
        for option_type, close_price, settlement_price in (
            ("CE", call_close, call_settlement),
            ("PE", put_close, put_settlement),
        ):
            rows.append(
                {
                    "test_date": trade_date,
                    "trade_date": trade_date,
                    "expiry_date": expiry_date,
                    "days_to_expiry": 35,
                    "years_to_expiry": maturity,
                    "option_type": option_type,
                    "strike": strike,
                    "market_price": close_price,
                    "close_price": close_price,
                    "settlement_price": settlement_price,
                    "volume": (
                        2_000.0 if strike != 83.5 else 10.0
                    ),
                    "open_interest": (
                        3_000.0 if strike != 83.5 else 20.0
                    ),
                    "spot_usdinr": spot,
                    "india_rate_continuous": domestic,
                    "us_rate_continuous": foreign,
                    "source_contract_id": (
                        f"OPTCURUSDINR26-APR-2024{option_type}{strike}"
                    ),
                    "source_option_file": "synthetic.csv",
                    "is_primary_eligible": True,
                    "lag1_realised_volatility_20d": 0.08,
                }
            )
    return pd.DataFrame(rows)


def _futures() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "trade_date": [pd.Timestamp("2024-03-22")],
            "expiry_date": [pd.Timestamp("2024-04-26")],
            "futures_contract_id": ["FUTCURUSDINR26-APR-2024"],
            "futures_close_price": [83.72],
            "futures_settlement_price": [83.725],
            "futures_volume": [100_000.0],
            "futures_open_interest": [200_000.0],
            "source_futures_file": ["synthetic_futures.zip"],
        }
    )


def _load_runner() -> ModuleType:
    path = PROJECT_ROOT / "scripts" / "run_market_coherence_audit_v2.py"
    spec = importlib.util.spec_from_file_location(
        "_market_coherence_runner_for_tests",
        path,
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_nested_archive(
    path: Path,
    futures_rows: list[str],
) -> None:
    header = (
        "CONTRACT_D,CLOSE_PRIC,SETTLEMENT,TRD_NO_CON,OI_NO_CON\n"
    )
    inner_buffer = io.BytesIO()
    with zipfile.ZipFile(inner_buffer, "w") as inner:
        inner.writestr(
            "CD_NSE_FO220324.csv",
            header + "\n".join(futures_rows) + "\n",
        )
        inner.writestr(
            "CD_NSE_OP220324.csv",
            "CONTRACT_D,CLOSE_PRIC\nOPTCURUSDINR26-APR-2024CE83,1\n",
        )
    with zipfile.ZipFile(path, "w") as outer:
        outer.writestr("CD_Bhavcopy220324.zip", inner_buffer.getvalue())


def test_nested_bhavcopy_parser_extracts_exact_usdinr_futures(
    tmp_path: Path,
) -> None:
    archive = tmp_path / "cd_bhavcopy_20240322.zip"
    _write_nested_archive(
        archive,
        [
            "FUTCURUSDINR26-APR-2024,83.725,83.73,1000,2000",
            "FUTCUREURINR26-APR-2024,90.0,90.1,1,2",
        ],
    )

    futures = parse_usdinr_futures_archive(archive, "2024-03-22")

    assert len(futures) == 1
    row = futures.iloc[0]
    assert row["expiry_date"] == pd.Timestamp("2024-04-26")
    assert row["futures_close_price"] == pytest.approx(83.725)
    assert row["futures_settlement_price"] == pytest.approx(83.73)
    assert row["futures_volume"] == pytest.approx(1000.0)
    assert row["futures_open_interest"] == pytest.approx(2000.0)


def test_futures_parser_rejects_conflicting_date_expiry_duplicates(
    tmp_path: Path,
) -> None:
    archive = tmp_path / "cd_bhavcopy_20240322.zip"
    _write_nested_archive(
        archive,
        [
            "FUTCURUSDINR26-APR-2024,83.725,83.73,1000,2000",
            "FUTCURUSDINR26-APR-2024,99.000,83.73,1000,2000",
        ],
    )

    with pytest.raises(MarketCoherenceError, match="conflicting futures"):
        parse_usdinr_futures_archive(archive, "2024-03-22")


def test_pair_formulas_match_forward_and_discounted_parity_identities() -> None:
    residuals = (0.01, -0.005, 0.02)
    pairs = build_matched_option_pairs(
        _option_rows(residuals=residuals),
        _futures(),
    )
    maturity = pairs["years_to_expiry"].to_numpy()
    domestic = pairs["india_rate_continuous"].to_numpy()

    assert np.allclose(
        pairs["close_parity_residual_inr"],
        np.asarray(residuals),
        rtol=0.0,
        atol=1.0e-12,
    )
    assert np.allclose(
        pairs["close_parity_residual_ticks"],
        np.asarray(residuals) / MARKET_TICK_INR,
    )
    assert np.allclose(
        pairs["close_forward_residual_vs_rate"],
        np.exp(domestic * maturity) * np.asarray(residuals),
        rtol=0.0,
        atol=1.0e-12,
    )
    assert np.allclose(
        pairs["parity_implied_spot_close"],
        pairs["option_implied_forward_close"]
        * np.exp(
            -(
                pairs["india_rate_continuous"]
                - pairs["us_rate_continuous"]
            )
            * pairs["years_to_expiry"]
        ),
    )


def test_pair_build_is_deterministic_and_uses_both_legs_for_liquidity() -> None:
    options = _option_rows()
    first = build_matched_option_pairs(options, _futures())
    shuffled = options.sample(frac=1.0, random_state=1947).reset_index(drop=True)
    second = build_matched_option_pairs(shuffled, _futures())

    assert_frame_equal(first, second)
    assert first["liquid_pair_both_legs_100"].tolist() == [
        True,
        True,
        False,
    ]
    assert first["liquidity_group"].tolist() == [
        "high_1000_plus",
        "high_1000_plus",
        "thin_below_100",
    ]
    assert np.allclose(
        first["pair_minimum_volume"],
        np.minimum(first["call_volume"], first["put_volume"]),
    )
    assert np.allclose(
        first["pair_minimum_open_interest"],
        np.minimum(
            first["call_open_interest"],
            first["put_open_interest"],
        ),
    )


def test_close_target_mismatch_is_a_hard_failure() -> None:
    options = _option_rows()
    options.loc[0, "market_price"] += 0.0025

    with pytest.raises(MarketCoherenceError, match="market_price"):
        validate_test_option_rows(options)


def test_date_expiry_summary_has_exact_median_iqr_and_mad() -> None:
    pairs = build_matched_option_pairs(
        _option_rows(residuals=(-0.01, 0.0, 0.02)),
        _futures(),
    )
    summary = build_date_expiry_summary(pairs)
    values = pairs["option_implied_forward_close"].to_numpy()

    assert len(summary) == 1
    assert summary.loc[0, "option_forward_close_median"] == pytest.approx(
        np.median(values)
    )
    assert summary.loc[0, "option_forward_close_iqr"] == pytest.approx(
        np.quantile(values, 0.75) - np.quantile(values, 0.25)
    )
    assert summary.loc[0, "option_forward_close_mad"] == pytest.approx(
        np.median(np.abs(values - np.median(values)))
    )


def test_segment_and_candidate_specification_summaries_are_complete() -> None:
    pairs = build_matched_option_pairs(_option_rows(), _futures())
    segments = build_segment_summary(pairs)
    evaluation = evaluate_candidate_specifications(pairs)

    assert {"overall", "liquidity_group", "moneyness_group"}.issubset(
        set(segments["segment_dimension"])
    )
    assert (
        evaluation["futures_implied_forward_liquid_otm"][
            "exact_futures_coverage_fraction"
        ]
        == 1.0
    )
    assert (
        evaluation["fbil_rate_forward_market_parity_filter"][
            "parity_filter_retention_by_absolute_ticks"
        ]["4"]["pairs"]
        == 2
    )
    assert evaluation["settlement_price_robustness"]["date_count"] == 1


def test_runner_output_is_write_once_and_scoped_to_results(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = _load_runner()
    temporary_root = tmp_path / "project"
    (temporary_root / "results").mkdir(parents=True)
    monkeypatch.setattr(runner, "PROJECT_ROOT", temporary_root)
    output = temporary_root / "results" / "market_coherence_audit_v2"
    payloads = {"audit.csv": b"a,b\n1,2\n"}

    runner._write_once(output, payloads)
    assert (output / "audit.csv").read_bytes() == payloads["audit.csv"]
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        runner._write_once(output, payloads)


def test_saved_audit_manifest_and_boundary_date_are_consistent() -> None:
    result_directory = (
        PROJECT_ROOT / "results" / "market_coherence_audit_v2"
    )
    config_path = result_directory / "market_coherence_audit_v2_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))

    assert config["universe"]["test_date_count"] == 59
    assert config["universe"]["matched_pair_count"] == 1_639
    assert config["universe"]["futures_matched_pair_count"] == 1_639
    assert (
        config["assessment"][
            "validated_v2_must_be_superseded_before_standard_vg_rerun"
        ]
        is True
    )
    for relative_path, record in config["inputs"]["files"].items():
        assert (
            hashlib.sha256((PROJECT_ROOT / relative_path).read_bytes())
            .hexdigest()
            == record["sha256"]
        )
    for record in config["inputs"]["nse_futures_archives"]["files"]:
        assert (
            hashlib.sha256((PROJECT_ROOT / record["path"]).read_bytes())
            .hexdigest()
            == record["sha256"]
        )
    for relative_path, expected_hash in config[
        "implementation_files"
    ].items():
        assert (
            hashlib.sha256((PROJECT_ROOT / relative_path).read_bytes())
            .hexdigest()
            == expected_hash
        )
    for record in config["outputs"].values():
        assert (
            hashlib.sha256((PROJECT_ROOT / record["path"]).read_bytes())
            .hexdigest()
            == record["sha256"]
        )

    pairs = pd.read_csv(
        result_directory / "market_coherence_pairs_v2.csv",
        parse_dates=["trade_date", "expiry_date"],
    )
    assert not pairs[["trade_date", "expiry_date", "strike"]].duplicated().any()
    assert pairs["futures_close_available"].all()
    assert not pairs["source_futures_file"].str.startswith("/").any()
    required_numeric = (
        "rate_implied_forward",
        "option_implied_forward_close",
        "futures_close_price",
        "futures_settlement_price",
        "close_parity_residual_inr",
        "close_parity_residual_ticks",
        "close_parity_residual_spot_fraction",
    )
    assert np.isfinite(pairs[list(required_numeric)].to_numpy()).all()

    march = pairs.loc[pairs["trade_date"].eq(pd.Timestamp("2024-03-22"))]
    liquid = march.loc[march["liquid_pair_both_legs_100"]]
    assert len(march) == 23
    assert len(liquid) == 18
    assert liquid["parity_implied_spot_close"].mean() == pytest.approx(
        83.602543,
        abs=5.0e-7,
    )
    assert liquid["close_parity_residual_inr"].mean() == pytest.approx(
        0.246391,
        abs=5.0e-7,
    )
