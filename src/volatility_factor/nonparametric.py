"""Non-parametric VaR from historical returns or a circular block bootstrap."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from volatility_factor._utils import validate_date
from volatility_factor.data import VarData


class NonParametricVar(VarData):
    """Non-parametric VaR from the weighted log returns in a sample window.

    Examples
    --------
    >>> model = NonParametricVar.from_id("agy_cmo", sample_start="2016-01-01", sample_end="2024-12-31")
    >>> result = model.circular_block_bootstrap(n_liquidation=10, nboot=10_000)
    """

    def __init__(
        self,
        tickers: str | Sequence[str],
        weights: Sequence[float] | float | None,
        sample_start: str,
        sample_end: str,
        **kwargs: Any,
    ) -> None:
        """Set up the model.

        Parameters
        ----------
        tickers : str | Sequence[str]
            Index tickers.
        weights : Sequence[float] | float | None
            Portfolio weights. Defaults to equal weights.
        sample_start, sample_end : str
            sample window (``YYYY-MM-DD``).
        **kwargs
            ``data``, ``description`` or ``volatility_factor_id``.
        """
        super().__init__(tickers, weights, **kwargs)
        self.sample_start = sample_start
        self.sample_end = sample_end

    @property
    def sample_start(self) -> str:
        """First date of the sample window (``YYYY-MM-DD``)."""
        return self._sample_start

    @sample_start.setter
    def sample_start(self, value: str) -> None:
        """Validate and set the window start."""
        self._sample_start = validate_date(value, "sample_start")

    @property
    def sample_end(self) -> str:
        """Last date of the sample window (``YYYY-MM-DD``)."""
        return self._sample_end

    @sample_end.setter
    def sample_end(self, value: str) -> None:
        """Validate and set the window end."""
        self._sample_end = validate_date(value, "sample_end")

    @property
    def training_data(self) -> pd.DataFrame:
        """Weighted log returns in the sample window."""
        return self.wtd_log_return[self.sample_start : self.sample_end]

    def historical_var(self, n_liquidation: int, var_p: float = 0.99) -> float:
        """Estimate arithmetic VaR from overlapping historical returns.

        Parameters
        ----------
        n_liquidation : int
            Liquidation horizon in pricing observations.
        var_p : float
            VaR confidence level. The empirical lower tail uses the higher
            observation when the quantile lies between two returns.

        Returns
        -------
        float
            Nonnegative arithmetic loss in percent. Each n-day return uses
            prices from within the estimation window.
        """
        if n_liquidation < 1:
            raise ValueError("n_liquidation must be positive")
        if not 0 < var_p < 1:
            raise ValueError("var_p must be between 0 and 1")
        prices = self.log_price_matrix.loc[self.sample_start : self.sample_end]
        changes = prices.diff(n_liquidation)
        returns = changes.iloc[:, 0] if self.single_index else changes.dot(self.weights)
        returns = returns[np.isfinite(returns)]
        if returns.empty:
            raise ValueError(
                f"No usable {n_liquidation}-day historical returns for {self.ticker_description}"
            )
        quantile = returns.quantile(1 - var_p, interpolation="higher")
        return 100 * max(0.0, float(-np.expm1(quantile)))

    def circular_block_bootstrap(
        self, n_liquidation: int, nboot: int = 1000, var_p: float = 0.99, random_seed: int = 1
    ) -> dict[str, Any]:
        """VaR from a circular block bootstrap of the sample returns.

        Blocks have length ``floor(sqrt(n))`` and wrap around the end of the sample.
        Each bootstrap sample is built from randomly chosen blocks, trimmed to ``n``
        observations; its ``n_liquidation``-day VaR is computed, and the mean across
        ``nboot`` samples is returned (in percent).

        Parameters
        ----------
        n_liquidation : int
            liquidation horizon in days.
        nboot : int
            number of bootstrap samples.
        var_p : float
            VaR confidence level.
        random_seed : int
            seed for block selection. Defaults to 1.
        """
        sample = self.training_data.to_numpy().ravel()
        size = sample.size
        if not 1 <= n_liquidation <= size or not np.isfinite(sample).all():
            raise ValueError("Bootstrap requires finite returns covering the liquidation horizon")
        if nboot < 1 or not 0 < var_p < 1:
            raise ValueError("Bootstrap requires nboot >= 1 and var_p between 0 and 1")

        block_size = int(np.sqrt(size))
        block_count = (size + block_size - 1) // block_size
        offsets = np.arange(size)[:, None] + np.arange(block_size)
        blocks = sample[offsets % size]
        starts = np.random.RandomState(random_seed).randint(size, size=(nboot, block_count))
        cumulative = np.zeros(size + 1)
        losses = np.empty(nboot)
        for i, draw in enumerate(starts):
            np.cumsum(blocks[draw].ravel()[:size], out=cumulative[1:])
            changes = cumulative[n_liquidation:] - cumulative[:-n_liquidation]
            losses[i] = -np.expm1(np.quantile(changes, 1 - var_p, method="higher"))

        return {
            "Tickers": self.ticker_description,
            "Weights": self.weight_description,
            "Method": "CircularBootstrap",
            "SampleStart": self.sample_start,
            "SampleEnd": self.sample_end,
            "VaRp": str(round(var_p * 100)) + "Q",
            "NDays": n_liquidation,
            "BootstrapReplications": nboot,
            "VaR": 100 * losses.mean(),
        }
