"""Tests for supplied VaR thresholds and caller-selected observation windows."""

from __future__ import annotations

from pathlib import Path
from typing import NoReturn

import numpy as np
import pandas as pd
import pytest
from yaml_parser import RunInputs

import volatility_factor as vf
from volatility_factor import Factor, VarData, monitoring, pipeline
from volatility_factor._var_inputs import read_var_file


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
def test_csv_requires_valid_factor_horizon_thresholds(tmp_path: Path, contents: str, message: str) -> None:
    """Reject incomplete or ambiguous thresholds before monitoring or backtesting."""
    var_file = tmp_path / "thresholds.csv"
    var_file.write_text(contents, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        read_var_file(var_file)


def test_csv_backtests_and_monitoring_use_explicit_windows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The same file supplies all relevant reports without running a model."""
    def reject_simulation(*args: object, **kwargs: object) -> NoReturn:
        """Fail if any CSV workflow calls the simulation."""
        raise AssertionError("CSV mode must use the supplied threshold")

    monkeypatch.setattr(pipeline, "run_garch_var", reject_simulation)
    monkeypatch.setattr(monitoring, "GarchSim", reject_simulation)
    factors = {"agency": Factor(("A",), (10,)), "other": Factor(("B",), (10,))}
    dates = pd.bdate_range("2024-12-02", "2025-02-14")
    prices = pd.DataFrame({
        "Date": dates, "Ticker": "A", "Source": "test", "Description": "Index A",
        "Price": np.where(dates < pd.Timestamp("2025-01-10"), 100.0, 80.0),
    })
    var_file = tmp_path / "thresholds.csv"
    var_file.write_text("Volatility_Factor_ID,NDays,VaR\nagency,1,15\nagency,10,18\n", encoding="utf-8")
    window = ("2025-01-06", "2025-01-24")

    single = VarData.from_id("agency", factors=factors, data=prices).backtest(
        1, start_date=window[0], end_date=window[1], var_file=var_file,
    )
    assert single.var_pct == 0.15
    assert single.exceptions == 1
    with pytest.raises(ValueError, match="requires a factor ID"):
        VarData("A", data=prices).backtest(1, var_file=var_file)

    with pytest.raises(ValueError, match="forecast_window is required"):
        vf.run_backtests(var_file=var_file, factors=factors, data=prices)
    batch = vf.run_backtests(var_file=var_file, factors=factors, data=prices, forecast_window=window)
    assert batch.independence["NDays"].tolist() == [1, 10]
    assert batch.detail.groupby("NDays")["VaR_Pct"].first().tolist() == [0.15, 0.18]
    assert batch.independence["Method"].tolist() == ["CSV", "CSV"]
    assert batch.independence["converge_rate"].tolist() == [5.0, 5.0]
    assert batch.independence["ForecastStart"].tolist() == [window[0], window[0]]

    later = ("2025-02-03", "2025-02-07")
    exceptions = monitoring.exception_report([window, later], factors=factors, data=prices, var_file=var_file)
    assert exceptions["NDayVaR"].tolist() == [15, 15, 18, 18]
    assert exceptions["ForecastEnd"].tolist() == [window[1], later[1], window[1], later[1]]
    assert exceptions["TotalExceptions"].tolist() == [1, 0, 10, 0]
    assert exceptions["Volatility_Factor_ID"].unique().tolist() == ["agency"]

    drawdown = monitoring.drawdown_report(
        {1: window, 2: later}, factors=factors, data=prices, var_file=var_file,
    )
    assert drawdown["VaR"].tolist() == [18, 18]
    assert drawdown["VaR Exceeded"].tolist() == [True, False]
    assert drawdown.iloc[0]["Worst 10-Day Arithmetic Drawdown"] == pytest.approx(20)

    shortfalls = monitoring.shortfall_report(
        window, factor_id="agency", factors=factors, data=prices, var_file=var_file,
    )
    assert shortfalls["A"].min() == pytest.approx(-0.02)
    with pytest.raises(ValueError, match="has no threshold"):
        monitoring.shortfall_report(
            window, factor_id="agency", ndays=2, factors=factors, data=prices, var_file=var_file,
        )
    with pytest.raises(ValueError, match="requires a configured factor_id"):
        monitoring.shortfall_report(window, tickers="A", factors=factors, data=prices, var_file=var_file)


def test_historical_var_uses_prices_inside_the_estimation_window() -> None:
    """Take the empirical tail of realized n-day returns without fitting GARCH."""
    factors = {"agency": Factor(("A",), (2,))}
    dates = pd.bdate_range("2024-12-30", periods=9)
    prices = pd.DataFrame({
        "Date": dates, "Ticker": "A", "Source": "test", "Description": "Index A",
        "Price": [1000, 100, 90, 90, 81, 81, 81, 81, 81],
    })
    sample = (dates[1].date().isoformat(), dates[5].date().isoformat())
    observed = (dates[6].date().isoformat(), dates[8].date().isoformat())
    model = vf.NonParametricVar.from_id(
        "agency", factors=factors, data=prices, sample_start=sample[0], sample_end=sample[1],
    )
    assert model.historical_var(2, 0.95) == pytest.approx(10)
    with pytest.raises(ValueError, match="No usable"):
        model.historical_var(10)

    report = monitoring.exception_report(
        [observed], sample_window=sample, ndays=2, factors=factors, data=prices, method="historical",
    )
    assert report["NDayVaR"].item() == pytest.approx(10)
    assert report["TotalExceptions"].item() == 0
    shortfalls = monitoring.shortfall_report(
        observed, factor_id="agency", sample_window=sample, ndays=2,
        factors=factors, data=prices, method="historical",
    )
    assert shortfalls["A"].iloc[-1] == pytest.approx(0.10)


def test_batch_backtesting_can_calculate_historical_var(
    run_inputs: RunInputs, pricing: vf.PricingData,
) -> None:
    """Backtest the historical quantiles from the configured windows."""
    results = vf.run_historical_var(
        {"agy_cmo": run_inputs.factors["agy_cmo"]}, data=pricing,
        sample_window=run_inputs.sample_window, forecast_window=run_inputs.forecast_window,
    )
    assert results["Method"].tolist() == ["Historical"]
    run = vf.run_backtests(results, data=pricing)
    assert run.independence["Method"].tolist() == ["Historical"] * 4
    assert sorted(run.detail["VaR_Pct"].unique()) == pytest.approx(
        sorted(results.iloc[0][["VaR_50", "VaR_75", "VaR_95", "VaR_99"]] / 100),
    )
