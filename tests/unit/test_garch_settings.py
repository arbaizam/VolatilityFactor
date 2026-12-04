"""Configurable GARCH shocks, starting states and exported audit values."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from volatility_factor import Config, GarchShockSettings, GarchSim, monitoring, run_garch_var, to_long

SAMPLE = ("2016-01-01", "2024-12-31")
TICKERS = ("G6P0", "G9P0")
WEIGHTS = (0.5, 0.5)
FACTOR = "G6P0[50];G9P0[50]"


def test_shock_uplift_covers_only_the_configured_days_after_lag() -> None:
    """Use the same random draws and scale exactly the intended shock rows."""
    model = GarchSim("CMOS", None, *SAMPLE, random_seed=17)
    normal = model.get_normal_shocks(9, 8)
    adjusted = model.get_custom_normal_shocks(3, 6, 8, shock_uplift_days=2, shock_uplift_multiplier=2)
    expected = normal.copy()
    expected[:, 3:5] *= 2
    np.testing.assert_array_equal(adjusted, expected)
    np.testing.assert_array_equal(model.get_custom_normal_shocks(3, 6, 8, shock_uplift_days=0), normal)


def test_batch_and_exports_record_the_exact_initial_state(config: Config, tmp_path: Path) -> None:
    """Check selected date, per-ticker initialization and metadata round-trips."""
    date = "2024-11-15"
    cfg = Config.from_dict({
        **config.raw,
        "garch_settings": {
            **config.raw["garch_settings"], "number_of_periods": 1, "nsims": 25,
            "start_point_window": [date, date], "start_point_quantiles": [0.50],
            "shocks": {"random_seed": 17, "uplift_days": 2, "uplift_multiplier": 1.75},
        },
        "var_settings": {FACTOR: config.raw["var_settings"][FACTOR]},
    })
    run = run_garch_var(cfg, verbose=False)
    row = run.results.iloc[0]
    assert row["RandomSeed"] == 17
    assert row["ShockUpliftDays"] == 2
    assert row["ShockUpliftMultiplier"] == 1.75
    assert row["StartingValueDate"] == row["StartingValueEnd"] == row["StartingValueSelectedDate"] == date
    assert row["StartingValueQ"] == "50Q"
    fitted = GarchSim(TICKERS, WEIGHTS, *SAMPLE)
    values = json.loads(row["StartingValues"])
    assert list(values) == list(TICKERS)
    for i, ticker in enumerate(TICKERS):
        assert values[ticker] == {
            "residual": fitted.residuals.at[date, ticker],
            "volatility": fitted.conditional_vol.at[date, ticker],
            "return_scale": fitted.yscale[i],
        }

    run.save(tmp_path / "review")
    excel = pd.read_excel(tmp_path / "review.xlsx")
    parquet = pd.read_parquet(tmp_path / "review.parquet")
    assert excel.columns.tolist() == [
        "Volatility_Factor_ID", "Tickers", "Description", "SampleStart", "SampleEnd", "ForecastStart",
        "ForecastEnd", "BootstrapStart", "BootstrapEnd", "StartingValueStart", "StartingValueEnd",
        "StartingValueSelectedDate", "StartingValueQ", "StartingValues", "Weights", "ShockType", "Method",
        "VaRp", "MeanModel", "VolatilityModel", "Horizon1", "Horizon2", "NDays", "Simulations",
        "ConvergencyCode", "VaR_50", "VaR_75", "VaR_95", "VaR_99",
    ]
    assert excel["Description"].tolist() == [cfg.factor(FACTOR).description]
    assert excel.loc[0, ["StartingValueStart", "StartingValueEnd", "StartingValueSelectedDate"]].tolist() == [
        date, date, date,
    ]
    assert excel["StartingValues"].tolist() == [row["StartingValues"]]
    assert excel.loc[0, ["VaR_50", "VaR_75", "VaR_95", "VaR_99"]].tolist() == [
        row["VaR_50"], row["VaR_75"], row["VaR_95"], row["VaR_99"],
    ]
    pd.testing.assert_frame_equal(parquet, run.long)
    assert parquet["StartingValues"].tolist() == [row["StartingValues"]] * 4
    assert parquet["StartingValueSelectedDate"].tolist() == [pd.Timestamp(date)] * 4

    latest = fitted.simulate(5, 12, 10, "normal", 20)
    assert latest["StartingValueSelectedDate"] == "2024-12-31"
    assert pd.isna(to_long(latest.to_frame()).iloc[0]["StartingValueDate"])


def test_ranked_bootstrap_uses_the_realized_portfolio_window(config: Config) -> None:
    """Rank complete weighted-return windows and preserve joint shock rows."""
    search = ("2024-01-01", "2024-12-31")
    days, quantile = 30, 0.95
    shocks = {
        "type": "bootstrap", "bootstrap_window_days": days, "bootstrap_volatility_quantile": quantile,
        "bootstrap_search_window": search, "random_seed": 17,
    }
    settings = GarchShockSettings.from_dict(shocks)
    model = GarchSim(TICKERS, WEIGHTS, *SAMPLE, random_seed=17)
    returns = model.training_data.loc[search[0]:search[1]].dot(model.weights)
    vols = returns.rolling(days).std(ddof=0).dropna()
    end = vols[vols == vols.quantile(quantile, interpolation="higher")].index[0]
    start = returns.index[returns.index.get_loc(end) - days + 1]
    options = model.shock_parameters(settings)
    assert options["bootstrap_start"] == start.strftime("%Y-%m-%d")
    assert options["bootstrap_end"] == end.strftime("%Y-%m-%d")
    draws = model.get_bootstrap_shocks(6, 12, options["bootstrap_start"], options["bootstrap_end"])
    pool = set(map(tuple, model.std_returns.loc[start:end].to_numpy()))
    assert set(map(tuple, draws.reshape(-1, len(TICKERS)))) <= pool

    cfg = Config.from_dict({
        "garch_settings": {"horizon1": 3, "horizon2": 20, "nsims": 40, "shocks": shocks},
        "var_settings": {FACTOR: config.raw["var_settings"][FACTOR]},
    })
    selection = (*search, 0.50)
    expected = model.simulate(3, 29, 10, nsims=40, start_vals=selection, **options)
    report = monitoring.exception_report(
        [("2025-01-01", "2025-03-31")], sample_window=SAMPLE, start_vals=selection, ndays=10, config=cfg,
    )
    assert report.iloc[0]["NDayVaR"] == expected.var(0.95)
    assert expected["ShockUpliftDays"] == 0


def test_bootstrap_rejects_ambiguous_or_out_of_sample_windows() -> None:
    """Require one selection rule and keep its dates inside the estimation sample."""
    settings = {"type": "bootstrap", "bootstrap_window": ["2024-10-01", "2025-01-02"]}
    with pytest.raises(ValueError, match="fixed bootstrap_window"):
        GarchShockSettings.from_dict({**settings, "bootstrap_window_days": 30})
    model = GarchSim("CMOS", None, *SAMPLE)
    with pytest.raises(ValueError, match="within the estimation sample"):
        model.shock_parameters(GarchShockSettings.from_dict(settings))
