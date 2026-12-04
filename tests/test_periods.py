"""Calendar windows and stress-period selection."""

import numpy as np
import pandas as pd
import pytest

from volatility_factor.periods import create_periods, get_stress_range, get_stress_range_single


def test_sample_and_forecast_use_inclusive_month_boundaries() -> None:
    """A three-month lag after year end starts the next forecast on April 1."""
    samples, forecasts = create_periods("2024-12-31", 2, 12, 3, 9)
    assert samples == [["2016-01-01", "2024-12-31"], ["2015-01-01", "2023-12-31"]]
    assert forecasts == [["2025-04-01", "2026-03-31"], ["2024-04-01", "2025-03-31"]]


def test_stress_selection_stays_within_the_period_and_picks_earliest_tie() -> None:
    """Within the four-day sample, two of the two-return windows have equal volatility."""
    returns = pd.DataFrame({"A": [0, 0.125, 0, 0.5, 20]}, index=pd.date_range("2025-01-01", periods=5))
    dates = ("2025-01-01", "2025-01-04")
    assert get_stress_range_single(returns, *dates, 2, alpha=1) == ["2025-01-03", "2025-01-04"]
    assert get_stress_range_single(returns, *dates, 2, alpha=0.5) == ["2025-01-01", "2025-01-02"]
    assert get_stress_range_single(returns, *dates, 1) == ["2025-01-01", "2025-01-01"]
    with pytest.raises(ValueError, match="within the stress period"):
        get_stress_range_single(returns, *dates, 5)


def test_portfolio_stress_uses_constituent_volatility_and_weights() -> None:
    """Only the middle window has volatility in both of these uncorrelated constituents."""
    returns = pd.DataFrame(
        {"A": [-1, 1, -1, 1], "B": [-1, -1, 1, 1]}, index=pd.date_range("2025-01-01", periods=4),
    )
    dates = ("2025-01-01", "2025-01-04")
    assert get_stress_range(returns, *dates, 2) == ["2025-01-02", "2025-01-03"]
    assert get_stress_range(returns, *dates, 2, weights=np.array([1.0, 0.0])) == ["2025-01-01", "2025-01-02"]
