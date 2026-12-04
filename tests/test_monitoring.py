"""Observation windows and portfolio performance reports."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

import volatility_factor as vf
from volatility_factor import Factor, MonitoringPeriods
from volatility_factor.monitoring import f_monitor


def test_f_test_compares_observed_and_reference_variances() -> None:
    """The full, comparison, and peak-window sample variances give known ratios."""
    prices = pd.DataFrame({
        "Date": pd.date_range("2025-01-01", periods=7), "Ticker": "A",
        "Source": "test", "Description": "Index A",
        "Price": 100 * np.exp(np.cumsum([0, -0.01, 0.01, -0.01, 0.01, 0.02, -0.02])),
    })
    stats = f_monitor(
        "A", ("2025-01-02", "2025-01-05"), ("2025-01-04", "2025-01-05"),
        ("2025-01-06", "2025-01-07"), data=prices,
    )
    assert stats["Q-vs-Full"] == pytest.approx(6.0)
    assert stats["Q-vs-1Y"] == pytest.approx(4.0)
    assert stats["Q-vs-Max"] == pytest.approx(4.0)


def test_drawdown_report() -> None:
    """Check weighted losses, quarter boundaries, and factors without observations."""
    dates = pd.bdate_range("2024-12-17", "2025-01-03").difference(
        pd.DatetimeIndex(["2024-12-25", "2025-01-01"])
    )
    prices = pd.concat([
        pd.DataFrame({
            "Date": dates, "Ticker": ticker, "Source": "fixture", "Description": ticker,
            "Price": [100] * (len(dates) - 2) + final_prices,
        })
        for ticker, final_prices in {"A": [80, 90], "B": [90, 95], "C": [105, 110]}.items()
    ])
    factors = {
        "gain": Factor(("C",), (10,)),
        "portfolio": Factor(("A", "B"), (10, 252), (0.75, 0.25)),
        "annual": Factor(("B",), (252,)),
    }
    periods = MonitoringPeriods.from_sample_end("2024-12-31", n_quarters=2)
    windows = {quarter: periods.quarter(quarter) for quarter in [2, 1]}
    result = vf.monitoring.drawdown_report(windows, factors=factors, data=prices)
    assert list(result["Quarter"]) == [1, 1, 2, 2]
    assert set(result["Volatility_Factor_ID"]) == {"portfolio", "gain"}

    loss, gain = result.iloc[0], result.iloc[1]
    expected_log_return = 0.75 * math.log(0.8) + 0.25 * math.log(0.9)
    expected_drawdown = 100 * (1 - math.exp(expected_log_return))
    assert loss["Volatility_Factor_ID"] == "portfolio"
    assert loss["Tickers"] == "A; B" and loss["Weights"] == "0.75; 0.25"
    assert loss["Observations"] == 2 and loss["NDays"] == 10
    assert loss["Drawdown Start"] == "2024-12-17"
    assert loss["Drawdown End"] == "2025-01-02"
    assert loss["Worst 10-Day Log Return"] == pytest.approx(expected_log_return)
    assert loss["Realized 10-Day Log Loss"] == pytest.approx(-expected_log_return)
    assert loss["Worst 10-Day Arithmetic Drawdown"] == pytest.approx(expected_drawdown)
    assert gain["Worst 10-Day Log Return"] == pytest.approx(math.log(1.05))
    assert gain["Worst 10-Day Arithmetic Drawdown"] == gain["Realized 10-Day Log Loss"] == 0
    assert gain["Weights"] is None

    unavailable = result[result["Quarter"] == 2]
    assert (unavailable["Observations"] == 0).all()
    assert unavailable.loc[:, "Worst 10-Day Log Return":].isna().all().all()
    annual = {"annual": factors["annual"]}
    empty = vf.monitoring.drawdown_report({1: windows[1]}, factors=annual, data=prices)
    assert empty.empty and list(empty) == list(result)
    with pytest.raises(ValueError, match="start on or before"):
        vf.monitoring.drawdown_report({1: tuple(reversed(windows[1]))}, factors=factors, data=prices)
