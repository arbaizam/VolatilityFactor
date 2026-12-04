"""Individual and batch backtesting."""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
import pytest

import volatility_factor as vf
from volatility_factor import PricingData, VarBacktest, VarData, log_likelihood_test, run_backtests


def test_backtest_settings_reset_results(pricing: PricingData) -> None:
    """Exception counts and return dates follow the selected threshold and window."""
    bt = VarData("CMOS", data=pricing).backtest(10, var=2.0, start_date="2022-01-01", end_date="2022-12-31")
    breaks_2 = bt.exceptions
    bt.var = 0.5
    assert bt.exceptions > breaks_2
    bt.start_date = "2023-01-01"
    bt.end_date = "2023-12-31"
    assert bt.nday_price_return.index.min().year == 2023
    with pytest.raises(ValueError, match="var is required"):
        _ = VarBacktest("CMOS", 10, data=pricing).var_pct

def test_log_likelihood_transition_statistics() -> None:
    """Alternating outcomes have four transitions of each kind and no self-transitions."""
    result = log_likelihood_test([1, 0] * 4 + [1], converge_rate=0.25)
    fitted = 5 * math.log(5 / 9) + 4 * math.log(4 / 9)
    null = 5 * math.log(0.25) + 4 * math.log(0.75)
    assert result["Observations"] == 9
    assert result["Exceptions"] == 5
    assert result["LR_uc"] == round(2 * (fitted - null), 3)
    assert result["LR_ind"] == round(16 * math.log(2), 3)
    assert result["LR_cc"] == round(-8 * math.log(0.25 * 0.75), 3)
    assert result["Independence"] == "RejectNull"

@pytest.mark.parametrize("breaks", [[], [0] * 30, [1] * 30])
def test_log_likelihood_with_no_variation(breaks: list[int]) -> None:
    """Coverage can use constant outcomes; a transition test requires both states."""
    result = log_likelihood_test(breaks)
    assert result["Observations"] == len(breaks)
    assert result["Exceptions"] == sum(breaks)
    assert math.isfinite(result["LR_uc"]) == bool(breaks)
    assert math.isnan(result["LR_ind"])
    assert math.isnan(result["LR_cc"])
    assert result["Independence"] is None

def test_run_backtests_pads_incomplete_window(pricing: PricingData, tmp_path: Path) -> None:
    """Forecast windows past the last price are padded (or not)."""
    last = pricing.date_range("CMOS")[1]
    results = pd.DataFrame([{
        "Volatility_Factor_ID": "agy_cmo", "Tickers": "CMOS", "Weights": "1",
        "ForecastStart": "2025-04-01", "ForecastEnd": "2026-03-31", "Method": "m", "NDays": 10,
        "VaR_50": 1.0, "VaR_75": 1.5, "VaR_95": 2.0, "VaR_99": 3.0,
    }])
    var_file = vf.save_results(vf.to_long(results), tmp_path / "thresholds.parquet")
    run = run_backtests(var_file, data=pricing)
    detail = run.detail[run.detail["VaRQ"] == "99Q"]
    assert detail["Date"].max() == pd.Timestamp("2026-03-31")
    assert detail.loc[detail["Date"] > last, "Price"].isna().all()
    assert run.independence.set_index("VaRQ")["converge_rate"].to_dict() == {
        "50Q": 50.0, "75Q": 25.0, "95Q": 5.0, "99Q": 1.0,
    }
    assert (run.independence["Observations"] == detail["Breaks"].notna().sum()).all()
    no_pad = run_backtests(var_file, pad_incomplete=False, data=pricing).detail
    assert no_pad["Date"].max() == last

def test_run_backtests_with_no_observations(pricing: PricingData, tmp_path: Path) -> None:
    """A forecast after the available prices has no statistics or independence decision."""
    results = pd.DataFrame([{
        "Volatility_Factor_ID": "agy_cmo", "Tickers": "CMOS", "Weights": "1",
        "ForecastStart": "2030-01-01", "ForecastEnd": "2030-01-05", "Method": "m", "NDays": 10,
        "VaR_50": 1.0, "VaR_75": 1.5, "VaR_95": 2.0, "VaR_99": 3.0,
    }])
    var_file = vf.save_results(vf.to_long(results), tmp_path / "thresholds.parquet")
    run = run_backtests(var_file, converge_rate=0.1, data=pricing)
    assert (run.independence["Observations"] == 0).all()
    assert (run.independence["converge_rate"] == 10.0).all()
    assert run.independence[["LR_uc", "LR_ind", "LR_cc", "Independence"]].isna().all().all()
    assert len(run.detail) == 20
    assert run.detail["RejectNullIndependence"].isna().all()
    assert run_backtests(var_file, pad_incomplete=False, data=pricing).detail.empty
