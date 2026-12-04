"""VaR backtesting: exceptions, shortfalls, and the Kupiec / Christoffersen tests."""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import scipy.stats
from scipy.special import xlog1py, xlogy

from volatility_factor._utils import date_window, validate_date
from volatility_factor._var_inputs import VaRFile, factor_thresholds
from volatility_factor.config import ConfigLike, get_config
from volatility_factor.data import DataLike, VarData, get_data
from volatility_factor.results import LOG_VAR_COLUMNS, VAR_COLUMNS, VaRMethod

if TYPE_CHECKING:
    import plotly.graph_objects as go


def _binomial_log_likelihood(
    exceptions: int | np.ndarray, observations: int | np.ndarray, rate: float | np.ndarray
) -> np.float64 | np.ndarray:
    """Log likelihood for binary outcomes at the given exception rate."""
    return xlogy(exceptions, rate) + xlog1py(observations - exceptions, -rate)


def log_likelihood_test(
    break_ser: Sequence[int] | pd.Series, converge_rate: float = 0.01, alpha: float = 0.99
) -> dict[str, Any]:
    """Kupiec unconditional coverage and Christoffersen independence and coverage tests.

    Parameters
    ----------
    break_ser : Sequence[int] | pandas.Series
        1 for an exception (break), 0 otherwise, in observation order.
    converge_rate : float
        expected exception rate under the null.
    alpha : float
        confidence level for the chi-squared critical values.

    Returns
    -------
    dict[str, Any]
        Observation and exception counts, likelihood-ratio statistics, critical values and
        the independence decision. Unavailable statistics are NaN. An independence
        rejection is reported as ``"RejectNull"``, otherwise the decision is ``None``.

    The unconditional coverage test uses all observations. The transition likelihoods
    condition on the first observation and require both states in the transition margins.
    """
    values = np.asarray(break_ser)
    if values.ndim != 1 or not np.isin(values, (0, 1)).all():
        raise ValueError("break_ser must be a one-dimensional sequence of 0s and 1s")
    if not 0 < converge_rate < 1 or not 0 < alpha < 1:
        raise ValueError("converge_rate and alpha must be between 0 and 1")

    values = values.astype(np.intp)
    observations = values.size
    exceptions = int(values.sum())
    lr_uc = lr_ind = lr_cc = np.nan
    if observations:
        fitted = _binomial_log_likelihood(exceptions, observations, exceptions / observations)
        null = _binomial_log_likelihood(exceptions, observations, converge_rate)
        lr_uc = 2 * (fitted - null)

    transitions = np.bincount(2 * values[:-1] + values[1:], minlength=4).reshape(2, 2)
    origins = transitions.sum(axis=1)
    destinations = transitions.sum(axis=0)
    if origins.all() and destinations.all():
        fitted = _binomial_log_likelihood(transitions[:, 1], origins, transitions[:, 1] / origins).sum()
        total = int(destinations.sum())
        hits = int(destinations[1])
        independent = _binomial_log_likelihood(hits, total, hits / total)
        null = _binomial_log_likelihood(hits, total, converge_rate)
        lr_ind = 2 * (fitted - independent)
        lr_cc = 2 * (fitted - null)

    chi2_1 = scipy.stats.chi2.ppf(alpha, 1)
    chi2_2 = scipy.stats.chi2.ppf(alpha, 2)

    return {
        "Observations": observations,
        "Exceptions": exceptions,
        "LR_uc": round(lr_uc, 3),
        "LR_ind": round(lr_ind, 3),
        "LR_cc": round(lr_cc, 3),
        f"chi2(1) {int(alpha * 100)}%": round(chi2_1, 3),
        f"chi2(2) {int(alpha * 100)}%": round(chi2_2, 3),
        "Independence": "RejectNull" if lr_ind > chi2_1 else None,
        "alpha": round(alpha * 100, 1),
        "converge_rate": round(converge_rate * 100, 1),
    }


def _setting(name: str, validator: Callable[[Any, str], Any] | None = None) -> property:
    """A property that validates its value and clears cached backtest results."""
    private = f"_{name}"

    def getter(self: VarBacktest) -> Any:
        """Return the stored setting."""
        return getattr(self, private)

    def setter(self: VarBacktest, value: Any) -> None:
        """Validate and store the setting, then clear cached backtest results."""
        if validator is not None:
            value = validator(value, name)
        setattr(self, private, value)
        self._reset_backtest()

    return property(getter, setter)


def _optional_date(value: Any, name: str) -> str | None:
    """Validate an optional ``YYYY-MM-DD`` date setting.

    Parameters
    ----------
    value : Any
        the date, or ``None``.
    name : str
        setting name used in the error message.

    Returns
    -------
    str | None
        The date string, or ``None``.
    """
    return validate_date(value, name, optional=True)


class VarBacktest(VarData):
    """Backtest a VaR level against realised n-day price changes.

    Parameters
    ----------
    tickers : str | Sequence[str]
        index ticker(s).
    n_liquidation : int | None
        days in the liquidation period.
    weights : Sequence[float] | float | None
        portfolio weights (``None`` for equal weights).
    start_date, end_date : str | None
        backtest window (``YYYY-MM-DD``); ``None`` means open-ended.
    var : float | None
        VaR to test, in percent (2.0 means 2%).
    var_is_log : bool
        ``True`` if ``var`` is a log return; it is converted to arithmetic.
    forward_shift : bool
        ``False`` dates each n-day change at its end; ``True`` dates it at
        its start. With ``n_liquidation=1`` and prices 100 on 1-Jan and 105 on 2-Jan,
        the 5% change is dated 2-Jan when ``False`` and 1-Jan when ``True``.
    **kwargs
        Pricing data, config and factor ID passed to :class:`~volatility_factor.data.VarData`.

    Examples
    --------
    >>> bt = VarData.from_id("agy_cmo").backtest(10, var=3.0, start_date="2020-01-01")
    >>> bt.independence_test()
    >>> bt.backtest_plot().show()
    """

    _BACKTEST_CACHE = (
        "var_pct",
        "nday_price_return",
        "nday_log_return",
        "break_series",
        "shortfall_series",
        "duration",
    )

    start_date = _setting("start_date", _optional_date)
    end_date = _setting("end_date", _optional_date)
    n_liquidation = _setting("n_liquidation")
    var = _setting("var")
    var_is_log = _setting("var_is_log")
    forward_shift = _setting("forward_shift")

    def __init__(
        self,
        tickers: str | Sequence[str],
        n_liquidation: int | None = None,
        weights: Sequence[float] | float | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
        var: float | None = None,
        var_is_log: bool = True,
        forward_shift: bool = False,
        **kwargs: Any,
    ) -> None:
        """Store the backtest settings; see the class docstring for arguments."""
        super().__init__(tickers, weights, **kwargs)
        self.start_date = start_date
        self.end_date = end_date
        self.n_liquidation = n_liquidation
        self.var = var
        self.var_is_log = var_is_log
        self.forward_shift = forward_shift

    def _reset_backtest(self) -> None:
        """Clear cached results so they are recomputed with new settings."""
        for name in self._BACKTEST_CACHE:
            self.__dict__.pop(name, None)

    # --------------------------------------------------------------- calculations
    @cached_property
    def var_pct(self) -> float:
        """VaR as a decimal arithmetic return (log VaR is converted first)."""
        if self.var is None:
            raise ValueError("var is required (pass var=... or set the var property)")
        if not np.isfinite(self.var):
            raise ValueError("var must be finite")
        if self.var_is_log:
            return -(np.exp(-self.var / 100) - 1)
        return self.var / 100

    def _nday_change(self, frame: pd.DataFrame, log: bool) -> pd.Series:
        """N-day change of ``frame`` within the backtest window, weighted for a portfolio.

        Parameters
        ----------
        frame : pandas.DataFrame
            prices (``log=False``) or log prices (``log=True``), one column per index.
        log : bool
            compute log differences instead of percentage changes.

        Returns
        -------
        pandas.Series
            Series of n-day changes between ``start_date`` and ``end_date``.
        """
        df = frame.sort_index()
        valid = np.isfinite(df)
        if not log:
            valid &= df.gt(0)
        df = df.where(valid)
        n = self.n_liquidation
        if log:
            chg = df.shift(-n) - df if self.forward_shift else df - df.shift(n)
        else:
            chg = df.shift(-n) / df - 1 if self.forward_shift else df / df.shift(n) - 1
        if self.single_index is True:
            chg = pd.Series(data=chg.iloc[:, 0].values, index=df.index)
        else:
            chg = pd.Series(data=chg.dot(self.weights), index=df.index)
        chg = chg[self.start_date : self.end_date]
        return chg[np.isfinite(chg)]

    @cached_property
    def nday_price_return(self) -> pd.Series:
        """N-day percentage change (weighted for a portfolio)."""
        return self._nday_change(self.price_matrix, log=False)

    @cached_property
    def nday_log_return(self) -> pd.Series:
        """N-day log change (weighted for a portfolio)."""
        return self._nday_change(self.log_price_matrix, log=True)

    @cached_property
    def break_series(self) -> pd.Series:
        """1 where the n-day change is below ``-var_pct`` (an exception), else 0."""
        return (-self.var_pct > self.nday_price_return) * 1

    @cached_property
    def shortfall_series(self) -> pd.Series:
        """N-day change plus VaR: negative = shortfall (break), positive = no break."""
        return self.nday_price_return + self.var_pct

    @cached_property
    def duration(self) -> list[int]:
        """Observations (rows, not calendar days) between consecutive breaks."""
        breaks = np.array(self.break_series)
        breaks = np.insert(breaks, 0, 1)
        breaks = np.append(breaks, 1)
        return list(np.diff(np.where(breaks == 1))[0, 1:-1])

    @property
    def exceptions(self) -> int:
        """Number of breaks in the window."""
        return int(self.break_series.sum())

    def independence_test(self, converge_rate: float = 0.01, alpha: float = 0.99) -> dict[str, Any]:
        """:func:`log_likelihood_test` on :attr:`break_series`."""
        return log_likelihood_test(self.break_series, converge_rate=converge_rate, alpha=alpha)

    # ------------------------------------------------------------------- plotting
    def backtest_plot(
        self,
        title_text: str = "Standard",
        *,
        title: str | None = None,
        width: int | None = None,
        height: int | None = None,
        **kwargs: Any,
    ) -> go.Figure:
        """See :func:`volatility_factor.plotting.backtest_plot`."""
        from volatility_factor.plotting import backtest_plot

        return backtest_plot(self, title_text=title_text, title=title, width=width, height=height, **kwargs)

    def price_change_plot(
        self,
        title_text: str = "Standard",
        weighted: bool = True,
        *,
        title: str | None = None,
        width: int | None = None,
        height: int | None = None,
        **kwargs: Any,
    ) -> go.Figure:
        """See :func:`volatility_factor.plotting.price_change_plot`."""
        from volatility_factor.plotting import price_change_plot

        return price_change_plot(self, title_text=title_text, weighted=weighted,
                                 title=title, width=width, height=height, **kwargs)

    def price_plot(
        self,
        title_text: str = "Standard",
        weighted: bool = False,
        *,
        title: str | None = None,
        width: int | None = None,
        height: int | None = None,
        **kwargs: Any,
    ) -> go.Figure:
        """See :func:`volatility_factor.plotting.price_plot`."""
        from volatility_factor.plotting import price_plot

        return price_plot(self, title_text=title_text, weighted=weighted,
                          start_date=self.start_date, end_date=self.end_date,
                          title=title, width=width, height=height, **kwargs)


# --------------------------------------------------------------------------- #
# Batch backtesting of model results
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class BacktestRun:
    """Output of :func:`run_backtests`.

    Attributes
    ----------
    detail : pandas.DataFrame
        one row per date per (result row, VaR quantile).
    independence : pandas.DataFrame
        one row per (result row, VaR quantile) with the test statistics.
    """

    detail: pd.DataFrame
    independence: pd.DataFrame

    def save(self, output_file: str | os.PathLike | None = None, config: ConfigLike | None = None) -> None:
        """Write ``backtesting_detail_<name>.parquet`` and ``independence_tests_<name>.xlsx``.

        ``output_file`` defaults to the config's ``loc_output / output_filename``.
        """
        output_file = Path(output_file) if output_file else get_config(config).output_file
        output_file.parent.mkdir(parents=True, exist_ok=True)
        self.detail.to_parquet(
            output_file.parent / f"backtesting_detail_{output_file.name}.parquet",
            compression="snappy",
        )
        self.independence.to_excel(
            output_file.parent / f"independence_tests_{output_file.name}.xlsx", index=False
        )


def _as_date_str(value: Any) -> str:
    """Format any date-like value as ``YYYY-MM-DD``."""
    return pd.to_datetime(value).strftime("%Y-%m-%d")


def run_backtests(
    results: pd.DataFrame | Sequence[Mapping[str, Any]] | None = None,
    *,
    var_file: VaRFile | None = None,
    forecast_window: tuple[str, str] | None = None,
    var_level: float = 0.95,
    method: VaRMethod = "garch",
    data: DataLike | None = None,
    config: ConfigLike | None = None,
    converge_rate: float | None = None,
    alpha: float = 0.99,
    pad_incomplete: bool = True,
) -> BacktestRun:
    """Backtest configured, saved or CSV-supplied VaRs over their forecast windows.

    Parameters
    ----------
    results : pandas.DataFrame or sequence of mappings, optional
        Wide results with at least ``Volatility_Factor_ID, Tickers, Weights,
        ForecastStart, ForecastEnd, Method, NDays`` and the ``VaR_*`` columns.
        Omit both input arguments to calculate VaR from the config.
    var_file : str or path-like, optional
        CSV with ID, NDays and VaR in arithmetic percent. The config resolves the
        factor weights and tickers. Each file row is backtested once.
    forecast_window : tuple of str, optional
        Inclusive forecast dates. Required when supplying a VaR CSV.
    var_level : float
        Confidence level assigned to CSV thresholds for the exception test.
    method : {"garch", "historical"}
        Calculation to use when running directly from the config.
    data : DataLike | None
        Pricing data for the backtest.
    config : ConfigLike | None
        Factor and data configuration.
    converge_rate : float | None
        override the expected exception rate for every VaR quantile.
        By default, each quantile uses its own expected exception rate.
    alpha : float
        confidence level for the chi-squared critical values.
    pad_incomplete : bool
        when prices end inside a forecast window, extend the detail with
        calendar dates through the window end (no prices or returns on those dates).

    Returns
    -------
    BacktestRun
        :class:`BacktestRun` with ``detail`` and ``independence`` frames.
    """
    if var_file is None:
        if results is None:
            from volatility_factor.pipeline import run_garch_var, run_historical_var

            if method == "garch":
                results = run_garch_var(config, data, verbose=False).results
            elif method == "historical":
                results = run_historical_var(config, data)
            else:
                raise ValueError("method must be 'garch' or 'historical'")
        wide = results if isinstance(results, pd.DataFrame) else pd.DataFrame.from_records(results)
        if wide.empty:
            return BacktestRun(detail=pd.DataFrame(), independence=pd.DataFrame())
        id_vars = [c for c in wide.columns if c not in VAR_COLUMNS and c not in LOG_VAR_COLUMNS]
        long = pd.melt(wide, id_vars=id_vars, value_vars=VAR_COLUMNS, var_name="VaRQ", value_name="VaR")
        long["VaRQ"] = long["VaRQ"].str.rsplit("_", n=1).str[-1].astype(int)
    else:
        if results is not None:
            raise ValueError("Supply either results or var_file")
        if not 0 < var_level < 1:
            raise ValueError("var_level must be between 0 and 1")
        if forecast_window is None:
            raise ValueError("forecast_window is required when using a VaR CSV")
        start, end = date_window(forecast_window)
        config = get_config(config)
        long = pd.DataFrame.from_records([
            {
                "Volatility_Factor_ID": factor.volatility_factor_id,
                "Tickers": ";".join(factor.tickers),
                "Weights": None if factor.weights is None else ";".join(map(str, factor.weights)),
                "ForecastStart": start,
                "ForecastEnd": end,
                "Method": "CSV",
                "NDays": ndays,
                "VaRQ": 100 * var_level,
                "VaR": value,
            }
            for factor, ndays, value in factor_thresholds(config, var_file)
        ])
    data = get_data(data, config)

    bt_frames = []
    ind_dicts = []
    for row in long.itertuples(index=False):
        tickers = str(row.Tickers).split(";")
        weights = None if row.Weights is None else [float(w) for w in str(row.Weights).split(";")]
        forecast_start = _as_date_str(row.ForecastStart)
        forecast_end = _as_date_str(row.ForecastEnd)
        varq = f"{row.VaRQ:g}Q"
        rate = (100 - row.VaRQ) / 100 if converge_rate is None else converge_rate

        bt = VarBacktest(
            tickers, int(row.NDays), weights=weights, var=row.VaR,
            start_date=forecast_start, end_date=forecast_end, var_is_log=False, forward_shift=True,
            data=data, config=config, volatility_factor_id=row.Volatility_Factor_ID,
        )

        df = pd.DataFrame(data=None, index=bt.price_matrix[forecast_start:forecast_end].index)
        if pad_incomplete:
            if df.index.empty:
                df = pd.DataFrame(index=pd.date_range(start=forecast_start, end=forecast_end))
            else:
                last_price_date = bt.price_matrix.index.max()
                window_end = pd.Timestamp(forecast_end)
                if df.index.max() == last_price_date and last_price_date < window_end:
                    pad = pd.date_range(start=last_price_date + pd.Timedelta(days=1), end=window_end)
                    df = pd.concat([df, pd.DataFrame(index=pad)])

        ind_test = bt.independence_test(converge_rate=rate, alpha=alpha)
        ind_test.update({
            "Volatility_Factor_ID": bt.volatility_factor_id,
            "ForecastStart": _as_date_str(bt.start_date),
            "ForecastEnd": _as_date_str(bt.end_date),
            "Method": row.Method,
            "NDays": bt.n_liquidation,
            "VaRQ": varq,
        })
        ind_dicts.append(ind_test)

        if df.index.empty:
            continue

        df["Date"] = df.index
        df["Volatility_Factor_ID"] = bt.volatility_factor_id
        df["ForecastStart"] = _as_date_str(bt.start_date)
        df["ForecastEnd"] = _as_date_str(bt.end_date)
        df["Method"] = row.Method
        df["NDays"] = bt.n_liquidation
        df["VaRQ"] = varq
        df["VaR_Pct"] = bt.var_pct
        df["Price"] = bt.wtd_price
        df["Pct_Change_Actual"] = bt.nday_price_return
        df["Breaks"] = bt.break_series
        df["ShortfallPct"] = bt.shortfall_series
        decision = ind_test["Independence"]
        rejected = pd.NA if pd.isna(ind_test["LR_ind"]) else int(decision == "RejectNull")
        df["RejectNullIndependence"] = pd.Series(rejected, index=df.index, dtype="Int8")
        bt_frames.append(df)

    detail = pd.concat(bt_frames).reset_index(drop=True) if bt_frames else pd.DataFrame()
    return BacktestRun(detail=detail, independence=pd.DataFrame.from_dict(ind_dicts))
