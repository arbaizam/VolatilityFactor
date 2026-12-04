"""Historical and circular bootstrap VaR."""

from __future__ import annotations

import pandas as pd
import pytest

import volatility_factor as vf
from volatility_factor import Factor, NonParametricVar, monitoring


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


def test_bootstrap_wraps_blocks_and_uses_overlapping_horizon_returns() -> None:
    """A four-return sample with seed zero draws blocks starting at positions 0 and 3."""
    prices = pd.DataFrame({
        "Date": pd.date_range("2025-01-01", periods=5), "Ticker": "A",
        "Source": "test", "Description": "Index A", "Price": [100, 100, 110, 88, 44],
    })
    model = NonParametricVar("A", None, "2025-01-02", "2025-01-05", data=prices)
    actual = model.circular_block_bootstrap(2, nboot=1, var_p=0.99, random_seed=0)
    # Gross returns [1, 1.1, 0.5, 1] give two-day gross returns [1.1, 0.55, 0.5].
    assert actual["VaR"] == pytest.approx(45.0)
    with pytest.raises(ValueError, match="liquidation horizon"):
        model.circular_block_bootstrap(5)
