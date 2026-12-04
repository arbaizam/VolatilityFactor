"""Historical prices and returns for a factor, with public pricing-data imports.

Pass ``data=`` explicitly or use the active pricing source resolved by :func:`get_data`.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import cached_property
from typing import TYPE_CHECKING, Any, TypeVar

import numpy as np
import pandas as pd

from volatility_factor._coverage import COVERAGE_COLUMNS, portfolio_coverage
from volatility_factor._pricing_data import (
    DATA_ENV_VAR,
    PRICE_COLUMNS,
    DataLike,
    PricingData,
    get_data,
    set_data,
    use_data,
)
from volatility_factor._utils import clear_cached_properties
from volatility_factor._var_inputs import VaRFile, var_for_factor
from volatility_factor.config import ConfigLike, get_config

if TYPE_CHECKING:
    import plotly.graph_objects as go

    from volatility_factor.backtesting import VarBacktest
    from volatility_factor.garch import GarchSim
    from volatility_factor.nonparametric import NonParametricVar

__all__ = [
    "COVERAGE_COLUMNS", "DATA_ENV_VAR", "PRICE_COLUMNS", "DataLike", "PricingData",
    "VarData", "get_data", "set_data", "use_data",
]

_VarDataT = TypeVar("_VarDataT", bound="VarData")


class VarData:
    """Historical prices and returns for one index or a weighted portfolio of indices.

    Parameters
    ----------
    tickers : str | Sequence[str]
        a ticker string, or a list/tuple of tickers.
    weights : Sequence[float] | float | None
        portfolio weights (must sum to one). ``None`` means equal weights. Ignored
        for a single ticker, whose weight is always 1.
    data : DataLike | None
        pricing data to use (see module docstring). Resolved once, at construction.
    config : ConfigLike | None
        config used for default data and the label for an explicit factor ID.
    volatility_factor_id : str | None
        explicit factor ID, if the model represents a configured factor.

    Examples
    --------
    >>> portfolio = VarData.from_id("agy_cmo")
    >>> model = portfolio.garch("2016-01-01", "2024-12-31")
    """

    def __init__(
        self,
        tickers: str | Sequence[str],
        weights: Sequence[float] | float | None = None,
        *,
        data: DataLike | None = None,
        config: ConfigLike | None = None,
        volatility_factor_id: str | None = None,
    ) -> None:
        """Resolve the pricing data and set tickers and weights; see the class docstring."""
        self._config_arg = config
        self._volatility_factor_id = volatility_factor_id
        self.data = get_data(data, config)
        self.tickers = tickers
        self.weights = weights

    @classmethod
    def from_id(
        cls: type[_VarDataT],
        volatility_factor_id: str,
        *,
        data: DataLike | None = None,
        config: ConfigLike | None = None,
        **kwargs: Any,
    ) -> _VarDataT:
        """Build from a ``var_settings`` entry (tickers and weights come from the config).

        Extra keyword arguments go to the class constructor, e.g.
        ``GarchSim.from_id("agy_cmo", sample_start=..., sample_end=...)``.
        """
        cfg = get_config(config)
        factor = cfg.factor(volatility_factor_id)
        return cls(
            tickers=factor.ticker_list,
            weights=factor.weight_list,
            data=data,
            config=cfg,
            volatility_factor_id=factor.volatility_factor_id,
            **kwargs,
        )

    # ------------------------------------------------------------ tickers/weights
    @property
    def tickers(self) -> list[str]:
        """Tickers as a list."""
        return self._tickers

    @tickers.setter
    def tickers(self, value: str | Sequence[str]) -> None:
        """Set the tickers (a string, list or tuple) and clear cached values.

        Weights must be set again afterwards.

        Raises
        ------
        ValueError
            for any other type.
        """
        if isinstance(value, tuple):
            tickers = list(value)
        elif isinstance(value, str):
            tickers = [value]
        elif isinstance(value, list):
            tickers = value
        else:
            raise ValueError(
                f"{value} is of object type {type(value)}.  Valid types include: str, tuple, or list"
            )
        self._tickers = tickers
        self._weights = None  # invalidate; re-set via the weights setter
        clear_cached_properties(self)

    @property
    def weights(self) -> np.ndarray:
        """Portfolio weights (a zero-dimensional ``array(1)`` for a single index)."""
        return self._weights

    @weights.setter
    def weights(self, value: Sequence[float] | float | None) -> None:
        """Validate and set the weights, then clear cached values.

        A single index always gets weight 1; ``None`` means equal weights.

        Raises
        ------
        ValueError
            if the count doesn't match the tickers or the weights don't sum to one.
        """
        n = len(self.tickers)
        if n == 1:
            weights = np.array(1)
        elif value is None:
            weights = np.array([1 / n] * n)
        else:
            weights = np.array(value)
            if weights.shape != (n,):
                raise ValueError(f"Expected {n} weights for {self.tickers}; got {value}")
            if not np.isclose(weights.sum(), 1.0):
                raise ValueError(f"Weights must add to one.  Weights totaled {sum(weights)}")
        self._weights = weights
        clear_cached_properties(self)

    # --------------------------------------------------------------------- models
    def _model_kwargs(self) -> dict[str, Any]:
        """Keyword arguments that carry this instance's data and config to a new model."""
        return {
            "data": self.data,
            "config": self._config_arg,
            "volatility_factor_id": self._volatility_factor_id,
        }

    def garch(
        self,
        sample_start: str,
        sample_end: str,
        mean_model: str = "Zero",
        vol_model: str = "Garch",
    ) -> GarchSim:
        """A :class:`~volatility_factor.garch.GarchSim` for this portfolio."""
        from volatility_factor.garch import GarchSim

        return GarchSim(self.tickers, self.weights.tolist(), sample_start, sample_end,
                        mean_model=mean_model, vol_model=vol_model, **self._model_kwargs())

    def nonparametric(self, sample_start: str, sample_end: str) -> NonParametricVar:
        """A :class:`~volatility_factor.nonparametric.NonParametricVar` for this portfolio."""
        from volatility_factor.nonparametric import NonParametricVar

        return NonParametricVar(self.tickers, self.weights.tolist(), sample_start, sample_end,
                                **self._model_kwargs())

    def backtest(
        self,
        n_liquidation: int,
        var: float | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
        var_is_log: bool = True,
        forward_shift: bool = False,
        *,
        var_file: VaRFile | None = None,
    ) -> VarBacktest:
        """Build a backtest for this portfolio, optionally using a VaR CSV.

        Parameters
        ----------
        var_file : str or path-like, optional
            Arithmetic VaR in percent, keyed by factor ID and liquidation horizon.
            Use a portfolio constructed by ID. Supply either a CSV or a numeric VaR.
        """
        from volatility_factor.backtesting import VarBacktest

        if var_file is not None:
            if var is not None:
                raise ValueError("Supply either var or var_file")
            factor_id = self.volatility_factor_id
            if factor_id is None:
                raise ValueError("A VaR CSV requires a factor ID. Use VarData.from_id().")
            var = var_for_factor(var_file, factor_id, n_liquidation)
            var_is_log = False

        return VarBacktest(self.tickers, n_liquidation, weights=self.weights.tolist(),
                           start_date=start_date, end_date=end_date, var=var,
                           var_is_log=var_is_log, forward_shift=forward_shift,
                           **self._model_kwargs())

    # --------------------------------------------------------- price matrices
    @cached_property
    def single_index(self) -> bool:
        """``True`` when there is exactly one ticker."""
        return len(self.tickers) == 1

    @cached_property
    def price_matrix(self) -> pd.DataFrame:
        """Prices, one column per ticker (in ticker order), indexed by date."""
        df = self.data.rows(self.tickers)
        return pd.DataFrame(
            df.pivot(index="Date", values="Price", columns="Ticker").rename_axis(None, axis=1)
        )[self.tickers]

    @cached_property
    def price_return_matrix(self) -> pd.DataFrame:
        """One-day percentage change."""
        return (self.price_matrix.diff() / self.price_matrix.shift(1)).dropna()

    @cached_property
    def wtd_price_return(self) -> pd.DataFrame:
        """Weighted one-day percentage change."""
        return pd.DataFrame(
            data=np.dot(self.price_return_matrix, self.weights),
            columns=["Wtd_Price_Return"],
            index=self.price_return_matrix.index,
        )

    @cached_property
    def wtd_price(self) -> pd.DataFrame:
        """Weighted price."""
        return pd.DataFrame(
            data=np.dot(self.price_matrix, self.weights),
            columns=["Wtd_Price"],
            index=self.price_matrix.index,
        )

    @cached_property
    def log_price_matrix(self) -> pd.DataFrame:
        """Natural log of :attr:`price_matrix`."""
        return np.log(self.price_matrix)

    @cached_property
    def log_return_matrix(self) -> pd.DataFrame:
        """One-day log return."""
        return self.log_price_matrix.diff().dropna()

    @cached_property
    def wtd_log_return(self) -> pd.DataFrame:
        """Weighted one-day log return."""
        return pd.DataFrame(
            data=np.dot(self.log_return_matrix, self.weights),
            columns=["Wtd_Log_Return"],
            index=self.log_return_matrix.index,
        )

    # ------------------------------------------------------------ descriptions
    @cached_property
    def index_description(self) -> str:
        """Vendor descriptions as one string, e.g. ``"Desc A (A)'; 'Desc B (B)"``.

        Indices are in sorted ticker order. :attr:`description` is the readable form.
        """
        df = self.data.rows(self.tickers).groupby("Ticker")["Description"].first()
        vals = [f"{df.iloc[i]} ({df.index[i]})" for i in range(df.shape[0])]
        return str(vals).replace("['", "").replace("']", "").replace(",", ";")

    @cached_property
    def description(self) -> str:
        """Chart label from the configured factor description or the vendor descriptions."""
        if self.volatility_factor_id is not None:
            try:
                factor = get_config(self._config_arg).factors.get(self.volatility_factor_id)
            except FileNotFoundError:
                factor = None
            if factor is not None and factor.description:
                return f"{factor.description} ({self.ticker_description})"
        vendor = self.data.rows(self.tickers).groupby("Ticker")["Description"].first()
        return "; ".join(f"{vendor.loc[ticker]} ({ticker})" for ticker in self.tickers)

    @cached_property
    def ticker_description(self) -> str:
        """Semicolon-delimited tickers."""
        return ";".join(str(t) for t in self.tickers)

    @cached_property
    def weight_description(self) -> str:
        """Weights as written to results: ``"1"`` or ``"0.5;0.5"``."""
        if self.single_index:
            return str(self.weights)
        return ";".join(str(x) for x in self.weights)

    @property
    def volatility_factor_id(self) -> str | None:
        """Explicit factor ID, or ``None`` for an ad hoc portfolio."""
        return self._volatility_factor_id

    # -------------------------------------------------------------- price QA
    def coverage_report(
        self,
        start: str | None = None,
        end: str | None = None,
        max_gap_days: int = 5,
        stale_days: int = 5,
    ) -> pd.DataFrame:
        """:meth:`PricingData.coverage_report` for this portfolio's indices.

        For a portfolio, ``MissingVsPortfolio`` counts dates within the overlap of the
        constituent histories when this constituent lacks a valid price and another has one.
        A portfolio without two consecutive dates of aligned prices is flagged for review.

        Parameters
        ----------
        start, end : str | None
            restrict the check to this date window (``YYYY-MM-DD``).
        max_gap_days, stale_days : int
            see :meth:`PricingData.coverage_report`.

        Returns
        -------
        pandas.DataFrame
            One row per constituent.
        """
        report = self.data.coverage_report(
            self.tickers, start=start, end=end, max_gap_days=max_gap_days, stale_days=stale_days
        )
        if self.single_index:
            return report

        return portfolio_coverage(report, self.data._window(start, end), self.tickers)

    # ------------------------------------------------------------------ analysis
    def rolling_volatility(
        self, window: int = 30, periods_per_year: int = 252
    ) -> pd.Series:
        """Rolling annualised volatility of the weighted log return."""
        returns = self.wtd_log_return["Wtd_Log_Return"]
        vol = returns.rolling(window=window).std() * np.sqrt(periods_per_year)
        return vol.dropna().rename("AnnualizedVol")

    def plot_rolling_volatility(
        self,
        *,
        title: str | None = None,
        width: int | None = None,
        height: int | None = None,
        **kwargs: Any,
    ) -> go.Figure:
        """See :func:`volatility_factor.plotting.rolling_volatility_plot`."""
        from volatility_factor.plotting import rolling_volatility_plot

        return rolling_volatility_plot(self, title=title, width=width, height=height, **kwargs)

    def plot_price(
        self,
        *,
        title: str | None = None,
        width: int | None = None,
        height: int | None = None,
        **kwargs: Any,
    ) -> go.Figure:
        """See :func:`volatility_factor.plotting.price_plot`."""
        from volatility_factor.plotting import price_plot

        return price_plot(self, title=title, width=width, height=height, **kwargs)

    def __repr__(self) -> str:
        """Class name, tickers and weights."""
        return (
            f"{type(self).__name__}(tickers={self.tickers}, weights={self.weights.tolist()})"
        )
