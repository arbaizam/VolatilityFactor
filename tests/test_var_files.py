"""Shared VaR file workflows and single-factor thresholds."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import volatility_factor as vf
from volatility_factor import Factor, VarData, monitoring


@pytest.mark.parametrize(
    ("contents", "message"),
    [
        ("ID,VaR\nA,3\n", "missing required columns: NDays"),
        ("ID,NDays,VaR\nA,,3\n", "positive integer"),
        ("ID,NDays,VaR\nA,2.5,3\n", "positive integer"),
        ("ID,NDays,VaR\nA,10,nan\n", "finite, nonnegative"),
        ("ID,NDays,VaR\nA,10,-3\n", "finite, nonnegative"),
        ("ID,NDays,VaR\nA,10,3\n A,10,4\n", "Duplicate VaR CSV threshold"),
    ],
)
def test_csv_requires_valid_factor_horizon_thresholds(
    tmp_path: Path, contents: str, message: str, pricing: vf.PricingData,
) -> None:
    """Reject incomplete thresholds when opening a single-factor backtest."""
    var_file = tmp_path / "thresholds.csv"
    var_file.write_text(contents, encoding="utf-8")
    portfolio = VarData.from_id("A", factors={"A": Factor(("CMOS",), (10,))}, data=pricing)
    with pytest.raises(ValueError, match=message):
        portfolio.backtest(10, var_file=var_file)

@pytest.mark.parametrize("extension", ["csv", "parquet"])
def test_batch_and_monitoring_share_threshold_file(
    tmp_path: Path, extension: str,
) -> None:
    """The same file supplies all relevant reports without running a model."""
    factors = {"agency": Factor(("A",), (10,)), "other": Factor(("B",), (10,))}
    dates = pd.bdate_range("2024-12-02", "2025-02-14")
    prices = pd.DataFrame({
        "Date": dates, "Ticker": "A", "Source": "test", "Description": "Index A",
        "Price": np.where(dates < pd.Timestamp("2025-01-10"), 100.0, 80.0),
    })
    single_file = tmp_path / "single.csv"
    single_file.write_text("Volatility_Factor_ID,NDays,VaR\nagency,1,15\nagency,10,18\n", encoding="utf-8")
    window = ("2025-01-06", "2025-01-24")

    single = VarData.from_id("agency", factors=factors, data=prices).backtest(
        1, start_date=window[0], end_date=window[1], var_file=single_file,
    )
    assert single.var_pct == 0.15
    assert single.exceptions == 1
    with pytest.raises(ValueError, match="requires a factor ID"):
        VarData("A", data=prices).backtest(1, var_file=single_file)

    with pytest.raises(ValueError, match="missing required columns"):
        vf.run_backtests(single_file, data=prices)
    thresholds = pd.DataFrame({
        "Volatility_Factor_ID": ["agency", "agency", "agency"], "Tickers": "A", "Weights": "1",
        "NDays": [1, 10, 10], "VaR": [15.0, 18.0, 25.0], "VaRQ": ["95Q", "95Q", "99Q"], "Method": "Published",
        "ForecastStart": window[0], "ForecastEnd": window[1],
    })
    var_file = vf.save_results(thresholds, tmp_path / f"thresholds.{extension}")
    batch = vf.run_backtests(var_file, data=prices)
    assert batch.independence["NDays"].tolist() == [1, 10, 10]
    assert batch.detail.groupby("NDays")["VaR_Pct"].first().tolist() == [0.15, 0.18]
    assert batch.independence["Method"].tolist() == ["Published"] * 3
    assert batch.independence["converge_rate"].tolist() == [5.0, 5.0, 1.0]
    assert batch.independence["ForecastStart"].tolist() == [window[0]] * 3

    later = ("2025-02-03", "2025-02-07")
    exceptions = monitoring.exception_report([window, later], data=prices, var_file=var_file)
    assert exceptions["NDayVaR"].tolist() == [15, 15, 18, 18]
    assert exceptions["ForecastEnd"].tolist() == [window[1], later[1], window[1], later[1]]
    assert exceptions["TotalExceptions"].tolist() == [1, 0, 10, 0]
    assert exceptions["Volatility_Factor_ID"].unique().tolist() == ["agency"]

    drawdown = monitoring.drawdown_report(
        {1: window, 2: later}, data=prices, var_file=var_file,
    )
    assert drawdown["VaR"].tolist() == [18, 18]
    assert drawdown["VaR Exceeded"].tolist() == [True, False]
    assert drawdown.iloc[0]["Worst 10-Day Arithmetic Drawdown"] == pytest.approx(20)

    shortfalls = monitoring.shortfall_report(
        window, factor_id="agency", data=prices, var_file=var_file,
    )
    assert shortfalls["A"].min() == pytest.approx(-0.02)
    with pytest.raises(ValueError, match="has no threshold"):
        monitoring.shortfall_report(
            window, factor_id="agency", ndays=2, data=prices, var_file=var_file,
        )
    with pytest.raises(ValueError, match="requires a factor_id"):
        monitoring.shortfall_report(window, tickers="A", data=prices, var_file=var_file)

def test_batch_backtesting_accepts_saved_historical_var(
    pricing: vf.PricingData, tmp_path: Path,
) -> None:
    """Backtest the historical quantiles from the configured windows."""
    results = vf.run_historical_var(
        {"agy_cmo": Factor(("CMOS",), (10,))}, data=pricing,
        sample_window=("2016-01-01", "2024-12-31"), forecast_window=("2025-04-01", "2026-03-31"),
    )
    assert results["Method"].tolist() == ["Historical"]
    var_file = vf.save_results(vf.to_long(results), tmp_path / "historical.parquet")
    run = vf.run_backtests(var_file, data=pricing)
    assert run.independence["Method"].tolist() == ["Historical"] * 4
    assert sorted(run.detail["VaR_Pct"].unique()) == pytest.approx(
        sorted(results.iloc[0][["VaR_50", "VaR_75", "VaR_95", "VaR_99"]] / 100),
    )
