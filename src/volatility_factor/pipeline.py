"""Run VaR models with explicit data, portfolios, dates and simulation inputs."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from volatility_factor._utils import date_window
from volatility_factor.data import DataLike, Factor, get_data
from volatility_factor.garch import DEFAULT_GARCH_SHOCKS, GarchShockSettings, GarchSim
from volatility_factor.nonparametric import NonParametricVar
from volatility_factor.results import BATCH_VAR_COLUMNS, CONFIDENCE_LEVELS, VAR_COLUMNS, to_long

_GARCH_EXCEL_COLUMNS = [
    "Volatility_Factor_ID", "Tickers", "Description", "SampleStart", "SampleEnd",
    "ForecastStart", "ForecastEnd", "BootstrapStart", "BootstrapEnd", "StartingValueStart",
    "StartingValueEnd", "StartingValueSelectedDate", "StartingValueQ", "StartingValues",
    "Weights", "ShockType", "Method", "VaRp", "MeanModel", "VolatilityModel", "Horizon1",
    "Horizon2", "NDays", "Simulations", "ConvergencyCode", *VAR_COLUMNS,
]


@dataclass(frozen=True)
class GarchRun:
    """GARCH simulation results and sample-coverage QA."""

    results: pd.DataFrame
    qa: pd.DataFrame
    descriptions: Mapping[str, str | None]

    @property
    def long(self) -> pd.DataFrame:
        """Arithmetic VaR and simulation audit details, one row per VaR quantile."""
        return to_long(self.results)

    @property
    def excel(self) -> pd.DataFrame:
        """Arithmetic VaR and factor descriptions in the standard Excel column order."""
        if self.results.empty:
            return pd.DataFrame(columns=_GARCH_EXCEL_COLUMNS)
        results = self.results.assign(Description=self.results["Volatility_Factor_ID"].map(self.descriptions))
        return results.rename(columns={"StartingValueDate": "StartingValueStart"}).reindex(
            columns=_GARCH_EXCEL_COLUMNS,
        )


def _coverage_failure(model: GarchSim, factor_id: str) -> dict[str, str] | None:
    """Require aligned prices at the sample boundaries and usable returns in the sample."""
    prices = model.price_matrix
    aligned = (np.isfinite(prices) & prices.gt(0)).all(axis=1) & prices.index.notna()
    dates = prices.index[aligned]
    allowance = pd.offsets.Day(4)
    first_price_date = last_price_date = ""
    if len(dates):
        first = dates[0] - allowance
        last = dates[-1] + allowance
        start, end = pd.Timestamp(model.sample_start), pd.Timestamp(model.sample_end)
        in_sample = (prices.index >= start) & (prices.index <= end)
        has_returns = (aligned & aligned.shift(fill_value=False) & in_sample).any()
        if first <= start and last >= end and has_returns:
            return None
        first_price_date, last_price_date = first.strftime("%Y-%m-%d"), last.strftime("%Y-%m-%d")
    return {
        "Volatility_Factor_ID": factor_id,
        "Tickers": model.ticker_description,
        "SampleStart": model.sample_start,
        "SampleEnd": model.sample_end,
        "FirstPriceDate": first_price_date,
        "LastPriceDate": last_price_date,
    }


def run_garch_var(
    factors: Mapping[str, Factor],
    *,
    data: DataLike,
    sample_window: tuple[str, str],
    forecast_window: tuple[str, str],
    horizon1: int,
    horizon2: int,
    nsims: int,
    start_point_window: tuple[str, str],
    start_point_quantile: float,
    shocks: GarchShockSettings = DEFAULT_GARCH_SHOCKS,
    verbose: bool = True,
) -> GarchRun:
    """Run one GARCH scenario over the factors and horizons for one estimation window."""
    data = get_data(data)
    sample_start, sample_end = date_window(sample_window)
    forecast_start, forecast_end = date_window(forecast_window)
    start, end = date_window(start_point_window)
    if start < sample_start or end > sample_end:
        raise ValueError("start_point_window must be within the estimation sample")
    if not 0 <= start_point_quantile <= 1:
        raise ValueError("start_point_quantile must be between 0 and 1")
    records: list[dict[str, Any]] = []
    qa = []
    for factor_id, factor in factors.items():
        if not factor.ndays:
            continue
        model = GarchSim.from_id(
            factor_id, factors=factors, data=data, sample_start=sample_start, sample_end=sample_end,
            random_seed=shocks.random_seed,
        )
        failure = _coverage_failure(model, factor_id)
        if failure is not None:
            if verbose:
                print(f"{factor_id} failed QA check: {sample_start} to {sample_end}")
            qa.append(failure)
            continue

        shock_args = model.shock_parameters(shocks)
        for nday in factor.ndays:
            result = model.simulate(
                horizon1=horizon1, horizon2=horizon2 + nday - 1, ndays=nday, nsims=nsims,
                start_vals=(start, end, start_point_quantile), **shock_args,
            )
            records.append({
                **result,
                "Volatility_Factor_ID": factor_id,
                "ForecastStart": forecast_start,
                "ForecastEnd": forecast_end,
            })
            if verbose:
                print(f"{factor_id}: {nday} days | sample: {sample_start} to {sample_end} -- Completed")

    return GarchRun(
        pd.DataFrame.from_records(records), pd.DataFrame(qa),
        {factor_id: factor.description for factor_id, factor in factors.items()},
    )


def run_circular_bootstrap(
    factors: Mapping[str, Factor],
    *,
    data: DataLike,
    sample_window: tuple[str, str],
    forecast_window: tuple[str, str] | None = None,
    nboot: int = 10_000,
    var_p: float = 0.99,
) -> pd.DataFrame:
    """Run circular bootstrap VaR. Supply a forecast window to label a batch VaR file."""
    data = get_data(data)
    sample_start, sample_end = date_window(sample_window)
    rows = []
    for factor_id, factor in factors.items():
        model = NonParametricVar.from_id(
            factor_id, factors=factors, data=data, sample_start=sample_start, sample_end=sample_end,
        )
        for nday in factor.ndays:
            result = model.circular_block_bootstrap(n_liquidation=nday, nboot=nboot, var_p=var_p)
            rows.append({**result, "Volatility_Factor_ID": factor_id})
    results = pd.DataFrame.from_records(rows)
    if forecast_window is not None:
        start, end = date_window(forecast_window)
        if results.empty:
            return pd.DataFrame(columns=BATCH_VAR_COLUMNS)
        confidence = str(100 * var_p).removesuffix(".0")
        results = results.assign(ForecastStart=start, ForecastEnd=end, VaRQ=f"{confidence}Q")
    return results


def run_historical_var(
    factors: Mapping[str, Factor],
    *,
    data: DataLike,
    sample_window: tuple[str, str],
    forecast_window: tuple[str, str],
) -> pd.DataFrame:
    """Calculate historical VaR for one sample and label rows with their forecast dates."""
    data = get_data(data)
    sample_start, sample_end = date_window(sample_window)
    forecast_start, forecast_end = date_window(forecast_window)
    rows = []
    for factor_id, factor in factors.items():
        model = NonParametricVar.from_id(
            factor_id, factors=factors, data=data, sample_start=sample_start, sample_end=sample_end,
        )
        for horizon in factor.ndays:
            rows.append({
                "Volatility_Factor_ID": factor_id,
                "Tickers": model.ticker_description,
                "Weights": model.weight_description,
                "SampleStart": sample_start,
                "SampleEnd": sample_end,
                "ForecastStart": forecast_start,
                "ForecastEnd": forecast_end,
                "Method": "Historical",
                "NDays": horizon,
                **{f"VaR_{round(level * 100)}": model.historical_var(horizon, level)
                   for level in CONFIDENCE_LEVELS},
            })
    return pd.DataFrame.from_records(rows)
