"""Sample / forecast windows and stress-period selection."""

from __future__ import annotations

import numpy as np
import pandas as pd


def create_periods(
    last_sample_date: str,
    periods: int,
    forecast_mos: int,
    forecast_lag: int,
    sample_yrs: int = 9,
) -> tuple[list[list[str]], list[list[str]]]:
    """Sample windows and their forecast windows, most recent first.

    Parameters
    ----------
    last_sample_date : str
        ``YYYY-MM-DD`` of the last sample date.
    periods : int
        number of sample/forecast pairs to return.
    forecast_mos : int
        months in each forecast window.
    forecast_lag : int
        months between the sample end and the forecast start.
    sample_yrs : int
        years in each sample window.

    Returns
    -------
    tuple[list[list[str]], list[list[str]]]
        ``(sample_periods, forecast_periods)``, each a list of ``[start, end]`` strings.
    """
    sample_end_dates = pd.date_range(
        end=last_sample_date, periods=periods, freq=pd.offsets.MonthEnd(forecast_mos)
    )

    sample_periods = []
    forecast_periods = []
    for end_date in sample_end_dates:
        sample_start = end_date - pd.offsets.MonthBegin(sample_yrs * 12)
        sample_end = sample_start + pd.offsets.MonthEnd(sample_yrs * 12)
        forecast_start = sample_end + pd.offsets.MonthBegin(forecast_lag + 1)
        forecast_end = forecast_start + pd.offsets.MonthEnd(forecast_mos)

        sample_periods.append([sample_start.strftime("%Y-%m-%d"), sample_end.strftime("%Y-%m-%d")])
        forecast_periods.append(
            [forecast_start.strftime("%Y-%m-%d"), forecast_end.strftime("%Y-%m-%d")]
        )

    return sample_periods[::-1], forecast_periods[::-1]


def get_stress_range(
    returns: pd.DataFrame,
    start: str,
    end: str,
    ndays: int,
    weights: np.ndarray | None = None,
    alpha: float = 0.99,
) -> list[str]:
    """Find the rolling window at the requested quantile of volatility.

    For one index, rank the rolling population standard deviations. For a portfolio,
    combine rolling constituent volatilities using the full-period correlation matrix.
    Equal weights apply when omitted. Ties select the earliest window.
    """
    period = returns.loc[start:end]
    if not 1 <= ndays <= len(period):
        raise ValueError("ndays must fit within the stress period")
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be between 0 and 1")

    if period.shape[1] == 1:
        scores = period.iloc[:, 0].rolling(ndays).std(ddof=0)
    else:
        n = period.shape[1]
        weights = np.full(n, 1 / n) if weights is None else np.asarray(weights)
        if weights.shape != (n,):
            raise ValueError("Supply one weight per constituent")
        weighted = period.rolling(ndays).std().to_numpy() * weights
        variance = np.einsum("ij,jk,ik->i", weighted, period.corr().to_numpy(), weighted)
        scores = pd.Series(np.sqrt(np.maximum(variance, 0)), index=period.index)

    valid = np.flatnonzero(np.isfinite(scores.to_numpy()))
    if not valid.size:
        raise ValueError("No complete volatility windows in the stress period")
    threshold = scores.iloc[valid].quantile(alpha, interpolation="higher")
    last = valid[np.flatnonzero(scores.iloc[valid].to_numpy() == threshold)[0]]
    return period.index[[last - ndays + 1, last]].strftime("%Y-%m-%d").tolist()


def get_stress_range_single(
    returns: pd.DataFrame,
    start: str,
    end: str,
    ndays: int,
    alpha: float = 0.99,
) -> list[str]:
    """Find a stress window for one index's log returns."""
    if returns.shape[1] != 1:
        raise ValueError("Supply returns for one index")
    return get_stress_range(returns, start, end, ndays, alpha=alpha)


def get_stress_range_multi(
    returns: pd.DataFrame,
    start: str,
    end: str,
    weights: np.ndarray,
    ndays: int,
    alpha: float = 0.99,
) -> list[str]:
    """Find a stress window for a weighted portfolio of index log returns."""
    return get_stress_range(returns, start, end, ndays, weights=weights, alpha=alpha)
