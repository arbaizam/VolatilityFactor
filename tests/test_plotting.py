"""Chart data and user-supplied presentation settings."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

from volatility_factor import Factor, GarchSim, PricingData, VarBacktest, VarData

SAMPLE = ("2016-01-01", "2024-12-31")


def test_plots_return_figures(pricing: PricingData, factors: dict[str, Factor]) -> None:
    """Every chart function returns a Plotly figure with the expected traces."""
    bt = VarData.from_id("G6P0[50];G9P0[50]", factors=factors, data=pricing).backtest(
        10, var=1.0, start_date="2022-01-01", end_date="2023-12-31", var_is_log=False
    )
    figs = [
        bt.backtest_plot(),
        bt.price_change_plot(),
        bt.price_change_plot(weighted=False),
        bt.price_plot(),
        bt.price_plot(weighted=True),
        VarData("CMOS", data=pricing).plot_rolling_volatility(
            averages={"2024 - Avg": ("2024-01-01", None), "Pre2022 Avg": (None, "2021-12-31")}
        ),
    ]
    garch = GarchSim("CMOS", None, *SAMPLE, data=pricing)
    figs.append(garch.plot_fit())
    result = garch.simulate(63, 261, 10, "normal", nsims=200)
    figs.append(result.plot_distribution())
    for fig in figs:
        assert isinstance(fig, go.Figure) and len(fig.data) >= 1
    backtest = figs[0]
    assert {t.name.split(" (")[0] for t in backtest.data} >= {"Non-negative return", "Break", "VaR"}
    assert "Backtesting Results" in backtest.layout.title.text
    assert "10-Day Percentage Change" in figs[1].layout.title.text
    assert "Price" in figs[3].layout.title.text

    index = VarData("CMOS", data=pricing)
    for plot in (
        bt.backtest_plot, bt.price_change_plot, bt.price_plot, index.plot_price,
        index.plot_rolling_volatility, garch.plot_fit, result.plot_distribution,
    ):
        fig = plot(title="Review chart", width=925, height=425)
        assert (fig.layout.title.text, fig.layout.width, fig.layout.height) == ("Review chart", 925, 425)

def test_backtest_plot_loss_colors() -> None:
    """Highlight breaks in red and keep an exact-threshold loss in the negative series."""
    prices = pd.DataFrame({
        "Date": pd.bdate_range("2025-01-06", periods=4),
        "Ticker": "A", "Source": "fixture", "Description": "Index A", "Price": [100, 75, 90, 45],
    })
    bt = VarBacktest("A", 1, var=25.0, var_is_log=False, data=prices, volatility_factor_id="A")
    positive, negative, breaks, _ = bt.backtest_plot().data
    assert [t.marker.color for t in (positive, negative, breaks)] == ["#93B1CC", "#DA9694", "#D62728"]
    assert list(negative.y) == [-0.25]
    assert list(breaks.y) == [-0.5]
    assert breaks.marker.symbol == "x"
