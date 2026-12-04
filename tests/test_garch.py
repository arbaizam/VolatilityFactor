"""GARCH estimation, shock selection, simulation, and exports."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from arch import arch_model

import volatility_factor as vf
from volatility_factor import (
    Factor,
    GarchFit,
    GarchShockSettings,
    GarchSim,
    PricingData,
    VarData,
    run_garch_var,
    save_results,
    to_long,
)
from volatility_factor._kernels import nday_price_sim

SAMPLE = ("2016-01-01", "2024-12-31")
TICKERS = ("G6P0", "G9P0")
WEIGHTS = (0.5, 0.5)
FACTOR = "G6P0[50];G9P0[50]"


def test_portfolio_starting_state_uses_forecasts_in_the_same_units(pricing: PricingData) -> None:
    """Compare a mixed-scale portfolio's selected state with its return-unit volatility ranking."""
    weights = (0.35, 0.65)
    scales = (1000, 10000)
    start, end, quantile = "2024-01-02", "2024-12-31", 0.95
    model = GarchSim(TICKERS, weights, *SAMPLE, data=pricing)
    fits = {}
    for ticker, scale in zip(TICKERS, scales, strict=True):
        fit = arch_model(model.training_data[ticker] * scale, mean="Zero", rescale=False).fit(
            disp="off", show_warning=False,
        )
        fits[ticker] = GarchFit(ticker, fit, scale, ((scale, fit.convergence_flag),))
    model.fits = fits
    first, second = fits.values()
    first_forecast, second_forecast = (
        np.sqrt(fit.result.forecast(horizon=1, start=start).variance.iloc[:, 0].loc[:end]) / fit.yscale
        for fit in (first, second)
    )
    left, right = weights[0] * first_forecast, weights[1] * second_forecast
    correlation = first.result.std_resid.corr(second.result.std_resid)
    vol = np.sqrt(left**2 + right**2 + 2 * correlation * left * right)
    rank = math.ceil(quantile * (len(vol) - 1))
    date = vol.index[np.flatnonzero(vol.to_numpy() == sorted(vol)[rank])[0]]

    result = model.simulate(3, 12, 10, "normal", nsims=20, start_vals=(start, end, quantile))
    assert result["StartingValueSelectedDate"] == date.strftime("%Y-%m-%d")
    audit = json.loads(result["StartingValues"])
    for ticker, fit in fits.items():
        assert audit[ticker]["residual_log_return"] == pytest.approx(fit.result.resid.loc[date] / fit.yscale)
        assert audit[ticker]["volatility_log_return"] == pytest.approx(
            fit.result.conditional_volatility.loc[date] / fit.yscale,
        )


def test_garch_updates_variance_and_residual_on_each_day() -> None:
    """Two independent paths follow the hand-calculated GARCH recurrence."""
    shocks = np.array([[1.0, -2.0], [0.0, 1.0]])
    actual = nday_price_sim(shocks, np.array([0.04, 0.3, 0.5]), 0.015, 0.2, 0.4)
    expected = [
        [0.015 + math.sqrt(0.132), 0.015 - 2 * math.sqrt(0.1456)],
        [0.015, 0.015 + math.sqrt(0.106)],
    ]
    np.testing.assert_allclose(actual, expected)


def test_garch_fits_scaled_returns_with_a_constant_mean(pricing: PricingData) -> None:
    """Compare the model's estimates with an independent ARCH fit on the requested dates."""
    model = GarchSim("CMOS", None, *SAMPLE, mean_model="Constant", data=pricing)
    fit = model.fits["CMOS"]
    prices = pricing.rows(["CMOS"]).set_index("Date")["Price"].sort_index()
    training = np.log(prices).diff().loc[SAMPLE[0]:SAMPLE[1]].dropna() * fit.yscale
    reference = arch_model(training, mean="Constant", rescale=False).fit(disp="off", show_warning=False)
    np.testing.assert_allclose(fit.params, reference.params, rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(fit.conditional_volatility, reference.conditional_volatility, rtol=1e-6)


def test_simulation_uses_the_forecast_tail_of_rolling_returns(pricing: PricingData) -> None:
    """Compute path and reporting quantiles independently from the simulated daily returns."""
    model = GarchSim("CMOS", None, *SAMPLE, data=pricing)
    result = model.simulate(3, 8, 3, "normal", nsims=20, var_p=0.75)

    def higher(values: list[float], q: float) -> float:
        """Return the observation at or immediately above the fractional rank."""
        return sorted(values)[math.ceil(q * (len(values) - 1))]

    losses = [
        higher([float(sum(path[day:day + 3])) for day in range(3, 9)], 0.25)
        for path in result.sim_paths
    ]
    np.testing.assert_allclose(result.var_by_path, np.array(losses) * 100)
    expected_var = round(100 * -math.expm1(higher(losses, 1 - 0.95)), 4)
    assert result.var(0.95) == pytest.approx(expected_var, abs=0.00005)


def test_garch_factory_preserves_portfolio(pricing: PricingData, factors: dict[str, Factor]) -> None:
    """The model factory passes through the portfolio, data and factor ID."""
    base = VarData.from_id("G6P0[50];G9P0[50]", factors=factors, data=pricing)
    _ = base.price_matrix
    garch = base.garch(*SAMPLE)
    assert isinstance(garch, GarchSim)
    pd.testing.assert_frame_equal(garch.price_matrix, base.price_matrix)
    assert garch.volatility_factor_id == "G6P0[50];G9P0[50]"

def test_changing_sample_refits(pricing: PricingData) -> None:
    """Changing the sample window refits the models and refreshes starting-state rankings."""
    garch = GarchSim("CMOS", None, *SAMPLE, data=pricing)
    start_values = ("2023-10-01", "2023-12-31", 0.5)
    garch.get_single_index_startvals(start_values)
    garch.sample_start = "2015-01-01"
    garch.sample_end = "2023-12-31"
    assert garch.conditional_vol.index.max() <= pd.Timestamp("2023-12-31")
    assert garch.training_data.index.min() >= pd.Timestamp("2015-01-01")
    fresh = GarchSim("CMOS", None, garch.sample_start, garch.sample_end, data=pricing)
    assert garch.get_single_index_startvals(start_values) == fresh.get_single_index_startvals(start_values)

def test_simulate_validation(pricing: PricingData) -> None:
    """Bad shock types, missing bootstrap windows and bad dates raise."""
    garch = GarchSim("CMOS", None, *SAMPLE, data=pricing)
    with pytest.raises(ValueError, match="shock_type"):
        garch.simulate(63, 261, 10, "bogus", nsims=10)
    with pytest.raises(ValueError, match="bootstrap_start"):
        garch.simulate(63, 261, 10, "bootstrap", nsims=10)
    for date in ("2016/01/01", "2016-02-30"):
        with pytest.raises(ValueError, match="YYYY-MM-DD"):
            GarchSim("CMOS", None, date, SAMPLE[1], data=pricing)

def test_garch_qa_without_results(pricing: PricingData, tmp_path: Path) -> None:
    """Coverage failure yields a QA row and an empty result with no implicit writes."""
    recent = pricing.filter(tickers=["CMOS"], start="2024-12-26", end="2024-12-31")
    run = vf.run_garch_var(
        {"agy_cmo": Factor(("CMOS",), (10,))}, data=recent, sample_window=SAMPLE,
        forecast_window=("2025-04-01", "2026-03-31"), horizon1=10, horizon2=30, nsims=25,
        start_point_window=("2024-01-01", "2024-12-31"), start_point_quantile=0.50, verbose=False,
    )
    assert run.results.empty and run.long.empty
    assert len(run.qa) == 1
    assert run.qa.loc[0, "Volatility_Factor_ID"] == "agy_cmo"
    path = vf.save_results(run.qa, tmp_path / "qa.xlsx")
    pd.testing.assert_frame_equal(pd.read_excel(path), run.qa)
    var_file = vf.save_results(run.long, tmp_path / "var.parquet")
    backtest = vf.run_backtests(var_file, data=pricing)
    assert backtest.detail.empty and backtest.independence.empty

def test_shock_uplift_covers_only_the_configured_days_after_lag(pricing: PricingData) -> None:
    """Use the same random draws and scale exactly the intended shock rows."""
    model = GarchSim("CMOS", None, *SAMPLE, random_seed=17, data=pricing)
    normal = model.get_normal_shocks(9, 8)
    adjusted = model.get_custom_normal_shocks(3, 6, 8, shock_uplift_days=2, shock_uplift_multiplier=2)
    expected = normal.copy()
    expected[:, 3:5] *= 2
    np.testing.assert_array_equal(adjusted, expected)
    np.testing.assert_array_equal(model.get_custom_normal_shocks(3, 6, 8, shock_uplift_days=0), normal)

def test_batch_and_exports_record_the_exact_initial_state(
    factors: dict[str, Factor], pricing: PricingData, tmp_path: Path,
) -> None:
    """Check selected date, per-ticker initialization and metadata round-trips."""
    date = "2024-11-15"
    args = {
        "horizon1": 10, "horizon2": 30, "nsims": 25, "start_point_window": (date, date),
        "start_point_quantile": 0.50,
        "shocks": GarchShockSettings(random_seed=17, uplift_days=2, uplift_multiplier=1.75),
    }
    run = run_garch_var(
        {FACTOR: factors[FACTOR]}, data=pricing, sample_window=SAMPLE,
        forecast_window=("2025-04-01", "2026-03-31"), **args, verbose=False,
    )
    row = run.results.iloc[0]
    assert row["RandomSeed"] == 17
    assert row["ShockUpliftDays"] == 2
    assert row["ShockUpliftMultiplier"] == 1.75
    assert row["StartingValueDate"] == row["StartingValueEnd"] == row["StartingValueSelectedDate"] == date
    assert row["StartingValueQ"] == "50Q"
    fitted = GarchSim(TICKERS, WEIGHTS, *SAMPLE, data=pricing)
    values = json.loads(row["StartingValues"])
    assert list(values) == list(TICKERS)
    for i, ticker in enumerate(TICKERS):
        assert values[ticker] == {
            "residual_log_return": fitted.residuals.at[date, ticker] / fitted.yscale[i],
            "volatility_log_return": fitted.conditional_vol.at[date, ticker] / fitted.yscale[i],
            "return_scale": fitted.yscale[i],
        }

    save_results(run.excel, tmp_path / "review.xlsx")
    save_results(run.long, tmp_path / "review.parquet")
    save_results(run.long, tmp_path / "review.csv")
    excel = pd.read_excel(tmp_path / "review.xlsx")
    parquet = pd.read_parquet(tmp_path / "review.parquet")
    csv = pd.read_csv(tmp_path / "review.csv")
    assert excel["Description"].tolist() == [factors[FACTOR].description]
    assert excel.loc[0, ["StartingValueStart", "StartingValueEnd", "StartingValueSelectedDate"]].tolist() == [
        date, date, date,
    ]
    assert excel["StartingValues"].tolist() == [row["StartingValues"]]
    assert excel.loc[0, ["VaR_50", "VaR_75", "VaR_95", "VaR_99"]].tolist() == [
        row["VaR_50"], row["VaR_75"], row["VaR_95"], row["VaR_99"],
    ]
    long_exports = (parquet.set_index("VaRQ"), csv.set_index("VaRQ"))
    for quantile in (50, 75, 95, 99):
        log_var = row[f"LogVaR_{quantile}"]
        assert excel.at[0, f"LogVaR_{quantile}"] == pytest.approx(log_var)
        for exported in long_exports:
            saved = exported.loc[f"{quantile}Q"]
            assert saved["VaR"] == pytest.approx(row[f"VaR_{quantile}"])
            assert saved["LogVaR"] == pytest.approx(log_var)
    assert parquet["StartingValues"].tolist() == [row["StartingValues"]] * 4
    assert parquet["StartingValueSelectedDate"].tolist() == [pd.Timestamp(date)] * 4

    latest = fitted.simulate(5, 12, 10, "normal", 20)
    assert latest["StartingValueSelectedDate"] == "2024-12-31"
    assert pd.isna(to_long(latest.to_frame()).iloc[0]["StartingValueDate"])

def test_ranked_bootstrap_uses_the_realized_portfolio_window(
    pricing: PricingData,
) -> None:
    """Rank complete weighted-return windows and preserve joint shock rows."""
    search = ("2024-01-01", "2024-12-31")
    days, quantile = 30, 0.95
    settings = GarchShockSettings(
        shock_type="bootstrap", bootstrap_window_days=days, bootstrap_volatility_quantile=quantile,
        bootstrap_search_window=search, random_seed=17,
    )
    model = GarchSim(TICKERS, WEIGHTS, *SAMPLE, random_seed=17, data=pricing)
    returns = model.training_data.loc[search[0]:search[1]].dot(model.weights)
    vols = [float(np.std(returns.iloc[i:i + days])) for i in range(len(returns) - days + 1)]
    rank = math.ceil(quantile * (len(vols) - 1))
    first = vols.index(sorted(vols)[rank])
    start, end = returns.index[first], returns.index[first + days - 1]
    options = model.shock_parameters(settings)
    assert options["bootstrap_start"] == start.strftime("%Y-%m-%d")
    assert options["bootstrap_end"] == end.strftime("%Y-%m-%d")
    draws = model.get_bootstrap_shocks(6, 12, options["bootstrap_start"], options["bootstrap_end"])
    pool = set(map(tuple, model.std_returns.loc[start:end].to_numpy()))
    assert set(map(tuple, draws.reshape(-1, len(TICKERS)))) <= pool

def test_bootstrap_rejects_ambiguous_or_out_of_sample_windows(pricing: PricingData) -> None:
    """Require one selection rule and keep its dates inside the estimation sample."""
    settings = {"shock_type": "bootstrap", "bootstrap_window": ("2024-10-01", "2025-01-02")}
    with pytest.raises(ValueError, match="fixed bootstrap_window"):
        GarchShockSettings(**settings, bootstrap_window_days=30)
    model = GarchSim("CMOS", None, *SAMPLE, data=pricing)
    with pytest.raises(ValueError, match="within the estimation sample"):
        model.shock_parameters(GarchShockSettings(**settings))
