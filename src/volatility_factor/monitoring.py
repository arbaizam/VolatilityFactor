"""Quarterly performance monitoring: F-tests, drawdowns, exceptions and shortfalls.

Each report function returns a DataFrame laid out for saving to Excel. Windows are
described by :class:`MonitoringPeriods` (the full sample, its last year, and the quarters
that follow).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.stats

from volatility_factor._utils import date_window
from volatility_factor._var_inputs import VaRFile, VaRThreshold, monitoring_thresholds
from volatility_factor.backtesting import VarBacktest, log_likelihood_test
from volatility_factor.data import DataLike, Factor, VarData, get_data
from volatility_factor.garch import DEFAULT_GARCH_SHOCKS, GarchShockSettings, GarchSim
from volatility_factor.nonparametric import NonParametricVar
from volatility_factor.results import VaRMethod

# Exceptions removed when the independence test rejects (keyed by total exceptions).
# Note: the entries for 28-30 (1) and 36 (36) look like typos for 10 and 13; they are kept
# as-is pending confirmation.
EXCEPTION_ADJUSTMENT = {
    0: 0, 1: 0, 2: 1, 3: 2, 4: 2, 5: 2, 6: 2, 7: 3, 8: 3, 9: 3, 10: 3, 11: 4, 12: 4, 13: 4,
    14: 5, 15: 5, 16: 5, 17: 5, 18: 6, 19: 6, 20: 6, 21: 7, 22: 7, 23: 8, 24: 8, 25: 8,
    26: 9, 27: 9, 28: 1, 29: 1, 30: 1, 31: 11, 32: 11, 33: 12, 34: 12, 35: 13, 36: 36,
    37: 14, 38: 14, 39: 15, 40: 15,
}  # fmt: skip
MAX_EXCEPTION_ADJUSTMENT = 15  # used above 40 exceptions

Window = tuple[str, str]


@dataclass(frozen=True)
class MonitoringPeriods:
    """The sample window, its last year, and the quarters that follow it.

    Examples
    --------
    >>> p = MonitoringPeriods.from_sample_end("2024-12-31", sample_years=9)
    >>> p.full        # ('2016-01-01', '2024-12-31')
    >>> p.start       # ('2024-01-01', '2024-12-31')
    >>> p.quarter(1)  # ('2025-01-01', '2025-03-31')
    """

    full: Window
    start: Window
    quarters: tuple[Window, ...]

    @classmethod
    def from_sample_end(
        cls, sample_end: str, sample_years: int = 9, n_quarters: int = 5
    ) -> MonitoringPeriods:
        """Build the windows from the sample end date.

        Parameters
        ----------
        sample_end : str
            last day of the sample (a month end).
        sample_years : int
            length of the full sample in years.
        n_quarters : int
            number of quarters after the sample to include.
        """
        end = pd.Timestamp(sample_end)
        fmt = "%Y-%m-%d"
        full = ((end - pd.DateOffset(years=sample_years) + pd.Timedelta(days=1)).strftime(fmt),
                end.strftime(fmt))
        start = ((end - pd.DateOffset(years=1) + pd.Timedelta(days=1)).strftime(fmt),
                 end.strftime(fmt))
        quarters = []
        for k in range(n_quarters):
            q_start = end + pd.Timedelta(days=1) + pd.DateOffset(months=3 * k)
            q_end = q_start + pd.DateOffset(months=3) - pd.Timedelta(days=1)
            quarters.append((q_start.strftime(fmt), q_end.strftime(fmt)))
        return cls(full=full, start=start, quarters=tuple(quarters))

    def quarter(self, k: int) -> Window:
        """The ``k``-th quarter after the sample (1-based)."""
        return self.quarters[k - 1]


# --------------------------------------------------------------------------- #
# F-test
# --------------------------------------------------------------------------- #
def f_monitor(
    tickers: str | Sequence[str],
    period_full: Window,
    period_start: Window,
    period_new: Window,
    alpha: float = 0.99,
    *,
    weights: Sequence[float] | None = None,
    data: DataLike,
) -> dict[str, float]:
    """F-statistics comparing out-of-sample variance with in-sample variance.

    Returns
    -------
    dict[str, float]
        ``Q-vs-Full`` (new period vs full sample), ``Q-vs-1Y`` (vs last year of sample),
        ``Q-vs-Max`` (vs the largest rolling variance of the same length in the sample),
        each with its ``_CV`` critical value at ``alpha``.
    """
    df = VarData(tickers, weights, data=data).wtd_log_return

    full = df.loc[period_full[0] : period_full[1]]
    start = df.loc[period_start[0] : period_start[1]]
    new = df.loc[period_new[0] : period_new[1]]

    return {
        "Q-vs-Full": new.values.var(ddof=1) / full.values.var(ddof=1),
        "Q-vs-Full_CV": scipy.stats.f.ppf(q=alpha, dfn=len(new) - 1, dfd=len(full) - 1),
        "Q-vs-1Y": new.values.var(ddof=1) / start.values.var(ddof=1),
        "Q-vs-1Y_CV": scipy.stats.f.ppf(q=alpha, dfn=len(new) - 1, dfd=len(start) - 1),
        "Q-vs-Max": new.values.var(ddof=1)
        / full.rolling(len(new)).var().dropna().quantile(1).values[0],
        "Q-vs-Max_CV": scipy.stats.f.ppf(q=alpha, dfn=len(new) - 1, dfd=len(new) - 1),
    }


def f_test_report(
    periods: MonitoringPeriods,
    quarters: Iterable[int] = (1, 2, 3),
    *,
    alpha: float = 0.99,
    factors: Mapping[str, Factor],
    data: DataLike,
    use_factor_weights: bool = True,
) -> pd.DataFrame:
    """F-statistics for every configured factor and quarter (columns prefixed by quarter).

    Parameters
    ----------
    use_factor_weights : bool
        weight portfolios as configured; ``False`` uses equal
        weights.
    """
    data = get_data(data)
    frames = []
    for qtr in quarters:
        results = []
        for factor_id, factor in factors.items():
            stats = f_monitor(
                factor.tickers, periods.full, periods.start, periods.quarter(qtr), alpha,
                weights=factor.weights if use_factor_weights else None, data=data,
            )
            results.append({"ID": factor_id, **stats})
        df = pd.DataFrame.from_dict(results)
        df.columns = [str(qtr) + col if col != "ID" else col for col in df.columns]
        frames.append(df.set_index("ID"))
    return pd.concat(frames, axis=1)


# --------------------------------------------------------------------------- #
# Drawdown
# --------------------------------------------------------------------------- #
def drawdown_report(
    windows: Mapping[int, Window],
    *,
    factors: Mapping[str, Factor] | None = None,
    data: DataLike,
    var_file: VaRFile | None = None,
    var_level: float = 0.95,
) -> pd.DataFrame:
    """Report the worst observed 10-day log return for each factor and quarter.

    The report includes factors configured with a 10-day liquidation horizon and uses
    their configured weights. Each return belongs to the quarter of its end date.

    Parameters
    ----------
    windows : mapping of int to tuple of str
        Quarter labels and their inclusive observation dates.
    factors : mapping of str to Factor
        Factor definitions for a report without a VaR file.
    data : DataLike
        Pricing data.
    var_file : str or path-like, optional
        Report the IDs with 10-day thresholds in the CSV or Parquet file and compare each
        arithmetic drawdown with its VaR.
    var_level : float, optional
        Confidence level to select from the VaR file, expressed as a fraction.

    Returns
    -------
    pandas.DataFrame
        One row per factor and quarter, ordered by quarter and descending drawdown.
        Log returns and log losses are decimals. The arithmetic drawdown is a positive
        loss in percent, floored at zero. Quarters without usable returns have zero
        observations and blank loss measures and dates.
    """
    quarter_windows = {quarter: date_window(window) for quarter, window in windows.items()}
    data = get_data(data)
    ndays = 10
    columns = [
        "Volatility_Factor_ID", "Tickers", "Weights", "Quarter", "Monitoring Start", "Monitoring End",
        "NDays", "Observations", "Worst 10-Day Log Return", "Realized 10-Day Log Loss",
        "Worst 10-Day Arithmetic Drawdown", "Drawdown Start", "Drawdown End",
    ]
    if var_file is None:
        if factors is None:
            raise ValueError("factors are required without a VaR file")
        selected_factors = (
            (factor_id, factor.tickers, factor.weights, None)
            for factor_id, factor in factors.items() if ndays in factor.ndays
        )
    else:
        selected_factors = (
            (item.factor_id, item.tickers, item.weights, item.value)
            for item in monitoring_thresholds(var_file, var_level).values() if item.ndays == ndays
        )
        columns.extend(["VaR", "VaR Exceeded"])
    rows = []
    for factor_id, tickers, weights, threshold in selected_factors:
        backtest = VarBacktest(tickers, ndays, weights=weights, data=data)
        returns = backtest.nday_log_return
        price_dates = backtest.log_price_matrix.index.sort_values()
        for quarter, (start, end) in quarter_windows.items():
            observations = returns.loc[start:end]
            worst_log_return = realized_log_loss = arithmetic_drawdown = np.nan
            drawdown_start = drawdown_end = None
            if not observations.empty:
                end_date = observations.idxmin()
                start_date = price_dates[price_dates.get_loc(end_date) - ndays]
                worst_log_return = float(observations.loc[end_date])
                realized_log_loss = max(0.0, -worst_log_return)
                arithmetic_drawdown = 100 * (1 - np.exp(-realized_log_loss))
                drawdown_start = start_date.strftime("%Y-%m-%d")
                drawdown_end = end_date.strftime("%Y-%m-%d")

            row = {
                "Volatility_Factor_ID": factor_id,
                "Tickers": "; ".join(tickers),
                "Weights": None if weights is None else "; ".join(map(str, weights)),
                "Quarter": quarter,
                "Monitoring Start": start,
                "Monitoring End": end,
                "NDays": ndays,
                "Observations": len(observations),
                "Worst 10-Day Log Return": worst_log_return,
                "Realized 10-Day Log Loss": realized_log_loss,
                "Worst 10-Day Arithmetic Drawdown": arithmetic_drawdown,
                "Drawdown Start": drawdown_start,
                "Drawdown End": drawdown_end,
            }
            if threshold is not None:
                row["VaR"] = threshold
                row["VaR Exceeded"] = pd.NA if observations.empty else arithmetic_drawdown > threshold
            rows.append(row)

    return pd.DataFrame.from_records(rows, columns=columns).sort_values(
        ["Quarter", "Worst 10-Day Arithmetic Drawdown"], ascending=[True, False], ignore_index=True,
    )


# --------------------------------------------------------------------------- #
# Exceptions
# --------------------------------------------------------------------------- #
def _monitoring_var(
    tickers: str | Sequence[str],
    weights: Sequence[float] | None,
    ndays: int,
    sample_window: Window,
    start_vals: Sequence[str | float] | None,
    *,
    horizon1: int,
    horizon2: int,
    nsims: int,
    var_level: float,
    data: DataLike,
    method: VaRMethod,
    shocks: GarchShockSettings,
) -> float:
    """Estimate VaR over the supplied monitoring sample.

    Parameters
    ----------
    tickers : str | Sequence[str]
        Index tickers.
    weights : Sequence[float] | None
        portfolio weights.
    ndays : int
        liquidation period.
    sample_window : tuple of str
        Inclusive estimation dates.
    start_vals : sequence, optional
        ``(start, quantile)`` or ``(start, end, quantile)`` for the fitted starting state.
    horizon1, horizon2, nsims : int, optional
        simulation settings (``horizon2 + ndays - 1`` days are
        simulated after the lag).
    var_level : float
        VaR percentile to return.
    data : DataLike | None
        pricing data.

    Returns
    -------
    float
        Arithmetic VaR in percent.
    """
    if method == "historical":
        model = NonParametricVar(tickers, weights, *sample_window, data=data)
        return model.historical_var(ndays, var_level)
    if method != "garch":
        raise ValueError("method must be 'garch' or 'historical'")
    model = GarchSim(tickers, weights, *sample_window, data=data, random_seed=shocks.random_seed)
    result = model.simulate(
        horizon1=horizon1, horizon2=horizon2 + ndays - 1, ndays=ndays, nsims=nsims,
        start_vals=start_vals, **model.shock_parameters(shocks),
    )
    return result.var(var_level)


def exception_adjustment(total_exceptions: int, independent: bool) -> int:
    """Exceptions to remove for clustering (0 when the independence test does not reject)."""
    if independent:
        return 0
    if total_exceptions > 40:
        return MAX_EXCEPTION_ADJUSTMENT
    return EXCEPTION_ADJUSTMENT[total_exceptions]


def exception_report(
    windows: Iterable[Window],
    *,
    sample_window: Window | None = None,
    start_vals: Sequence[str | float] | None = None,
    ndays: int | Sequence[int] | None = None,
    horizon1: int = 63,
    horizon2: int = 252,
    nsims: int = 10_000,
    var_level: float = 0.95,
    method: VaRMethod = "garch",
    shocks: GarchShockSettings = DEFAULT_GARCH_SHOCKS,
    factors: Mapping[str, Factor] | None = None,
    data: DataLike,
    var_file: VaRFile | None = None,
    use_factor_weights: bool = True,
) -> pd.DataFrame:
    """Count exceptions by factor, liquidation horizon and requested window.

    One-day rows report unadjusted counts. Longer horizons include the
    independence test and the clustering adjustment.

    Parameters
    ----------
    windows : iterable of tuple of str
        Inclusive observation windows for the report.
    sample_window : tuple of str, optional
        Inclusive estimation dates. Required when calculating VaR.
    start_vals : sequence, optional
        ``(start, quantile)`` or ``(start, end, quantile)``. Defaults to the final fitted state.
    ndays : int or sequence of int, optional
        Liquidation horizons to include. By default use every horizon in the VaR file,
        or the configured horizons plus one-day monitoring.
    horizon1, horizon2, nsims : int, optional
        Simulation inputs for GARCH thresholds.
    var_level : float
        Confidence level for VaR and the expected exception rate.
    method : {"garch", "historical"}
        Calculation to use when there is no VaR file.
    factors : mapping of str to Factor
        Factor definitions when estimating monitoring VaR.
    data : DataLike
        Prices used to calculate realized changes.
    var_file : str or path-like, optional
        CSV or Parquet in the batch backtesting layout.
    use_factor_weights : bool
        Use configured weights for backtesting. Set False to use equal weights.

    Returns
    -------
    pandas.DataFrame
        One row per factor, horizon and observation window.
    """
    if not 0 < var_level < 1:
        raise ValueError("var_level must be between 0 and 1")
    windows = tuple(date_window(window) for window in windows)
    selected = {ndays} if isinstance(ndays, int) else None if ndays is None else set(ndays)
    data = get_data(data)

    if var_file is None:
        if sample_window is None or factors is None:
            raise ValueError("sample_window and factors are required when calculating monitoring VaR")
        sample_window = date_window(sample_window)
        thresholds = (
            VaRThreshold.for_factor(factor_id, factor, horizon, _monitoring_var(
                factor.tickers, factor.weights, horizon, sample_window, start_vals,
                horizon1=horizon1, horizon2=horizon2, nsims=nsims,
                var_level=var_level, data=data, method=method, shocks=shocks,
            ))
            for factor_id, factor in factors.items()
            for horizon in dict.fromkeys((1, *factor.ndays))
            if windows and (selected is None or horizon in selected)
        )
    else:
        thresholds = (
            threshold for threshold in monitoring_thresholds(var_file, var_level).values()
            if windows and (selected is None or threshold.ndays in selected)
        )

    columns = [
        "Volatility_Factor_ID", "Tickers", "Weights", "NDays", "NDayVaR", "ForecastStart", "ForecastEnd",
        "TotalExceptions", "IndependenceTest", "IndependenceAdjustment", "TotalExceptionsAdjusted",
    ]
    rows = []
    for threshold in thresholds:
        horizon = threshold.ndays
        for start, end in windows:
            bt = VarBacktest(
                threshold.tickers, horizon, weights=threshold.weights if use_factor_weights else None,
                start_date=start, end_date=end, var=threshold.value, var_is_log=False, data=data,
            )
            total = bt.exceptions
            decision = None
            adjustment = 0
            if horizon > 1:
                decision = log_likelihood_test(bt.break_series, converge_rate=1 - var_level)["Independence"]
                adjustment = exception_adjustment(total, decision != "RejectNull")
            rows.append({
                "Volatility_Factor_ID": threshold.factor_id,
                "Tickers": ", ".join(threshold.tickers),
                "Weights": ", ".join(map(str, threshold.weights)) if threshold.weights is not None else "1",
                "NDays": horizon,
                "NDayVaR": threshold.value,
                "ForecastStart": start,
                "ForecastEnd": end,
                "TotalExceptions": total,
                "IndependenceTest": decision,
                "IndependenceAdjustment": adjustment,
                "TotalExceptionsAdjusted": total - adjustment,
            })
    return pd.DataFrame.from_records(rows, columns=columns)


def shortfall_report(
    window: Window,
    *,
    factor_id: str | None = None,
    tickers: str | Sequence[str] | None = None,
    sample_window: Window | None = None,
    weights: Sequence[float] | None = None,
    ndays: int = 10,
    start_vals: Sequence[str | float] | None = None,
    horizon1: int = 63,
    horizon2: int = 252,
    nsims: int = 10_000,
    var_level: float = 0.95,
    method: VaRMethod = "garch",
    shocks: GarchShockSettings = DEFAULT_GARCH_SHOCKS,
    factors: Mapping[str, Factor] | None = None,
    data: DataLike,
    var_file: VaRFile | None = None,
) -> pd.DataFrame:
    """Report daily VaR shortfalls over the requested observation window.

    Parameters
    ----------
    window : tuple of str
        Inclusive observation dates.
    factor_id : str, optional
        ID in the supplied factors or VaR file. Required when reading a VaR file.
    tickers : str or sequence of str, optional
        Raw tickers for an ad hoc calculation. Supply either ``factor_id`` or ``tickers``.
    sample_window : tuple of str, optional
        Inclusive estimation dates. Required when calculating VaR.
    start_vals : sequence, optional
        ``(start, quantile)`` or ``(start, end, quantile)``. Defaults to the final fitted state.
    method : {"garch", "historical"}
        Calculation to use when there is no VaR file.
    var_file : str or path-like, optional
        CSV or Parquet providing the threshold at the requested horizon and confidence.

    Returns
    -------
    pandas.DataFrame
        Daily arithmetic returns plus VaR, both in decimal units.
    """
    start, end = date_window(window)
    if (factor_id is None) == (tickers is None):
        raise ValueError("Supply either factor_id or tickers")
    data = get_data(data)
    if var_file is None:
        if factor_id is not None:
            if factors is None:
                raise ValueError("factors are required when supplying a factor_id without a VaR file")
            factor = factors[factor_id]
            tickers = factor.tickers
            if weights is None:
                weights = factor.weights
        if sample_window is None:
            raise ValueError("sample_window is required when calculating monitoring VaR")
        value = _monitoring_var(
            tickers, weights, ndays, date_window(sample_window), start_vals,
            horizon1=horizon1, horizon2=horizon2, nsims=nsims,
            var_level=var_level, data=data, method=method, shocks=shocks,
        )
    else:
        if factor_id is None:
            raise ValueError("A VaR file requires a factor_id")
        threshold = monitoring_thresholds(var_file, var_level).get((factor_id, ndays))
        if threshold is None:
            raise ValueError(
                f"VaR file has no threshold for {factor_id!r} at {ndays} days and {100 * var_level:g}Q"
            )
        tickers, value = threshold.tickers, threshold.value
        if weights is None:
            weights = threshold.weights

    bt = VarBacktest(
        tickers, ndays, weights=weights, start_date=start, end_date=end,
        var=value, var_is_log=False, data=data,
    )
    return bt.shortfall_series.to_frame(name=bt.ticker_description)
