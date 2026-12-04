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

    @staticmethod
    def _get_boot_quantile(boot_i: np.ndarray, n_liquidation: int, var_p: float) -> pd.Series:
        """Arithmetic VaR (decimal) of one bootstrap sample."""
        df = pd.DataFrame(boot_i)
        pc_nday = df.rolling(n_liquidation).sum().dropna()
        var = pc_nday.quantile(q=1 - var_p, interpolation="higher")
        var = 1 - np.exp(var)
        return var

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
        sample = np.append(self.training_data, self.training_data)
        sample_size = len(self.training_data)
        block_size = int(np.floor(np.sqrt(sample_size)))
        block_n = int(np.ceil(sample_size / block_size))

        sample_block = np.empty([sample_size, block_size])
        for i in range(sample_size):
            sample_block[i,] = sample[i : i + block_size]

        random_state = np.random.RandomState(random_seed)
        boot_index = random_state.randint(sample_size, size=(nboot, block_n))
        boot_all = sample_block[boot_index]
        boot_array = boot_all.reshape((nboot, (boot_all.shape[1] * boot_all.shape[2])))[
            :, :sample_size
        ]

        quantile_boot_all = np.apply_along_axis(
            self._get_boot_quantile, axis=1, arr=boot_array, n_liquidation=n_liquidation,
            var_p=var_p,
        )
        quantile_boot_mean = quantile_boot_all.mean() * 100

        return {
            "Tickers": self.ticker_description,
            "Weights": self.weight_description,
            "Method": "CircularBootstrap",
            "SampleStart": self.sample_start,
            "SampleEnd": self.sample_end,
            "VaRp": str(round(var_p * 100)) + "Q",
            "NDays": n_liquidation,
            "BootstrapReplications": nboot,
            "VaR": quantile_boot_mean,
        }
