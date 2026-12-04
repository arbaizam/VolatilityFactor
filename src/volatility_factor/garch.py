"""GARCH(1,1) estimation and custom n-day price simulation."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cached_property
from math import isfinite, sqrt
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from arch import arch_model
from arch.univariate.base import ARCHModelResult

from volatility_factor._kernels import nday_price_sim
from volatility_factor._utils import date_window, validate_date
from volatility_factor.data import VarData
from volatility_factor.periods import get_stress_range_single
from volatility_factor.results import VaRResult

if TYPE_CHECKING:
    import plotly.graph_objects as go

Y_SCALES = (1000, 10000, 100, 10)  # tried in this order until the optimiser converges


SHOCK_TYPES = ("normal", "custom_normal", "bootstrap", "custom_bootstrap")
BOOTSTRAP_SHOCK_TYPES = ("bootstrap", "custom_bootstrap")
DEFAULT_UPLIFT_DAYS = 5
DEFAULT_UPLIFT_MULTIPLIER = sqrt(2.0)


@dataclass(frozen=True)
class GarchShockSettings:
    """Shock distribution, resampling window, uplift and seed for GARCH."""

    shock_type: str = "custom_normal"
    bootstrap_window: tuple[str, str] | None = None
    bootstrap_window_days: int | None = None
    bootstrap_volatility_quantile: float | None = None
    bootstrap_search_window: tuple[str, str] | None = None
    uplift_days: int = DEFAULT_UPLIFT_DAYS
    uplift_multiplier: float = DEFAULT_UPLIFT_MULTIPLIER
    random_seed: int = 1

    def __post_init__(self) -> None:
        """Validate settings before a scenario is run."""
        if self.shock_type not in SHOCK_TYPES:
            raise ValueError(f"shocks.type must be one of: {', '.join(SHOCK_TYPES)}")
        uplift_days = self.uplift_days
        if not isinstance(uplift_days, int) or isinstance(uplift_days, bool) or uplift_days < 0:
            raise ValueError("shocks.uplift_days must be a nonnegative integer")
        if not isfinite(self.uplift_multiplier) or self.uplift_multiplier <= 0:
            raise ValueError("shocks.uplift_multiplier must be finite and positive")
        seed = self.random_seed
        if not isinstance(seed, int) or isinstance(seed, bool) or not 0 <= seed < 2**32:
            raise ValueError("shocks.random_seed must be an integer from 0 through 4294967295")

        days = self.bootstrap_window_days
        quantile = self.bootstrap_volatility_quantile
        ranked = any(v is not None for v in (days, quantile, self.bootstrap_search_window))
        if self.shock_type not in BOOTSTRAP_SHOCK_TYPES:
            if self.bootstrap_window is not None or ranked:
                raise ValueError("A bootstrap window requires bootstrap or custom_bootstrap shocks")
        elif self.bootstrap_window is not None:
            if ranked:
                raise ValueError("Supply a fixed bootstrap_window or a volatility-ranked bootstrap window")
        else:
            if days is None or quantile is None:
                raise ValueError(
                    "Bootstrap shocks need bootstrap_window or both window days and volatility quantile"
                )
            if type(days) is not int or days < 2:
                raise ValueError("shocks.bootstrap_window_days must be an integer of at least 2")
            if not 0 <= quantile <= 1:
                raise ValueError("shocks.bootstrap_volatility_quantile must be between 0 and 1")


DEFAULT_GARCH_SHOCKS = GarchShockSettings()


@dataclass(frozen=True)
class GarchFit:
    """One fitted GARCH model: the full ``arch`` result plus how it was obtained.

    Every attribute of :class:`arch.univariate.base.ARCHModelResult` is available
    directly (``fit.aic``, ``fit.params``, ``fit.summary()``, ``fit.forecast(...)``,
    ``fit.std_resid`` ...), or through ``fit.result``.

    Attributes
    ----------
    ticker : str
        the constituent this model was fitted to.
    result : ARCHModelResult
        the ``arch`` result object.
    yscale : int
        factor the log returns were multiplied by before fitting.
    attempts : tuple[tuple[int, int], ...]
        ``(yscale, convergence_flag)`` for every scale tried.
    """

    ticker: str
    result: ARCHModelResult
    yscale: int
    attempts: tuple[tuple[int, int], ...]

    def __getattr__(self, name: str) -> Any:
        """Look up any other attribute on the ``arch`` result."""
        if name in {"result", "__setstate__", "__getstate__"}:
            raise AttributeError(name)
        return getattr(self.result, name)

    def __dir__(self) -> list[str]:
        """Own attributes plus those of the ``arch`` result (for tab completion)."""
        return sorted(set(super().__dir__()) | set(dir(self.result)))

    @property
    def convergence_code(self) -> int:
        """Optimiser convergence flag of the final fit (0 = converged)."""
        return int(self.result.convergence_flag)

    @property
    def coefficients(self) -> list[float]:
        """``[omega, alpha[1], beta[1]]`` on the scaled returns."""
        p = self.result.params
        return [p["omega"], p["alpha[1]"], p["beta[1]"]]

    @property
    def constant_mean(self) -> float:
        """``mu`` for a constant-mean model, else 0 (on the scaled returns)."""
        return self.result.params["mu"] if self.result.num_params == 4 else 0

    def __repr__(self) -> str:
        """Ticker, scale, convergence code and parameters."""
        return (
            f"GarchFit(ticker={self.ticker!r}, yscale={self.yscale}, "
            f"convergence_code={self.convergence_code}, params={dict(self.result.params)})"
        )


class GarchSim(VarData):
    """GARCH(1,1) models and simulation for one index or a weighted portfolio.

    One GARCH(1,1) (normal errors) is fitted per constituent on the sample-window log
    returns. The models are fitted on first access to a fitted value.

    Parameters
    ----------
    tickers : str | Sequence[str]
        index ticker(s).
    weights : Sequence[float] | float | None
        portfolio weights (``None`` for equal weights).
    sample_start : str
        first date of the training window (``YYYY-MM-DD``).
    sample_end : str
        last date of the training window (``YYYY-MM-DD``).
    mean_model : str
        ``arch`` mean model. Defaults to ``"Zero"``.
    vol_model : str
        ``arch`` volatility model. Defaults to ``"Garch"``.
    random_seed : int
        seed for shock generation. Defaults to 1.
    **kwargs
        Pricing data and factor metadata passed to :class:`~volatility_factor.data.VarData`.

    Examples
    --------
    >>> model = GarchSim.from_id("agy_cmo", sample_start="2016-01-01", sample_end="2024-12-31")
    >>> result = model.simulate(63, 261, 10, "custom_normal", 10_000, start_vals=("2024-01-01", 0.5))
    >>> var_99 = result["VaR_99"]
    """

    _FIT_CACHE = (
        "fits",
        "training_data",
        "training_data_scaled",
        "residuals",
        "std_residuals",
        "conditional_vol",
        "std_returns",
        "_starting_score_cache",
    )

    def __init__(
        self,
        tickers: str | Sequence[str],
        weights: Sequence[float] | float | None,
        sample_start: str,
        sample_end: str,
        mean_model: str = "Zero",
        vol_model: str = "Garch",
        *,
        random_seed: int = 1,
        **kwargs: Any,
    ) -> None:
        """Set up the model; fitting happens on first use. See the class docstring."""
        super().__init__(tickers, weights, **kwargs)
        self.sample_start = sample_start
        self.sample_end = sample_end
        self.mean_model = mean_model
        self.vol_model = vol_model
        self.random_seed = random_seed
        self.sim_paths: np.ndarray | None = None

    # --------------------------------------------------------------- settings
    def _reset_fit(self) -> None:
        """Drop the fitted models and everything derived from them."""
        for name in self._FIT_CACHE:
            self.__dict__.pop(name, None)

    @property
    def sample_start(self) -> str:
        """First date of the training window (``YYYY-MM-DD``)."""
        return self._sample_start

    @sample_start.setter
    def sample_start(self, value: str) -> None:
        """Validate and set the window start, clearing any fit."""
        self._sample_start = validate_date(value, "sample_start")
        self._reset_fit()

    @property
    def sample_end(self) -> str:
        """Last date of the training window (``YYYY-MM-DD``)."""
        return self._sample_end

    @sample_end.setter
    def sample_end(self, value: str) -> None:
        """Validate and set the window end, clearing any fit."""
        self._sample_end = validate_date(value, "sample_end")
        self._reset_fit()

    @cached_property
    def training_data(self) -> pd.DataFrame:
        """Constituent one-day log returns in the sample window."""
        return self.log_return_matrix[self.sample_start : self.sample_end].copy()

    @cached_property
    def fits(self) -> dict[str, GarchFit]:
        """Fitted models keyed by ticker."""
        fits = {}
        for col in self.training_data.columns:
            attempts = []
            for y_scale in Y_SCALES:
                scaled = self.training_data[col] * y_scale
                result = arch_model(
                    y=scaled,
                    mean=self.mean_model,
                    vol=self.vol_model,
                    p=1,
                    o=0,
                    q=1,
                    dist="Normal",
                    rescale=False,
                ).fit(disp="off", show_warning=False)
                flag = int(result.convergence_flag)
                attempts.append((y_scale, flag))
                if flag == 0:
                    break
            fits[col] = GarchFit(ticker=col, result=result, yscale=y_scale, attempts=tuple(attempts))
        return fits

    def _fit_frame(self, getter: Callable[[GarchFit], np.ndarray]) -> pd.DataFrame:
        """One column per ticker built from each fit, on the training-data index.

        Parameters
        ----------
        getter : Callable[[GarchFit], numpy.ndarray]
            function from a :class:`GarchFit` to an array of training-length values.
        """
        return pd.DataFrame(
            {col: getter(fit) for col, fit in self.fits.items()},
            index=self.training_data.index,
            columns=self.training_data.columns,
        )

    @cached_property
    def training_data_scaled(self) -> pd.DataFrame:
        """Training data multiplied by each constituent's ``yscale``."""
        return self._fit_frame(lambda f: (self.training_data[f.ticker] * f.yscale).values)

    @cached_property
    def residuals(self) -> pd.DataFrame:
        """Fitted residuals (on the scaled returns), one column per ticker."""
        return self._fit_frame(lambda f: f.result.resid.values)

    @cached_property
    def std_residuals(self) -> pd.DataFrame:
        """Standardized residuals, one column per ticker."""
        return self._fit_frame(lambda f: f.result.std_resid.values)

    @cached_property
    def conditional_vol(self) -> pd.DataFrame:
        """Fitted conditional volatility (on the scaled returns), one column per ticker."""
        return self._fit_frame(lambda f: f.result.conditional_volatility.values)

    @cached_property
    def std_returns(self) -> pd.DataFrame:
        """Scaled training data divided by conditional volatility."""
        return self.training_data_scaled / self.conditional_vol

    @property
    def garch_fit(self) -> list[ARCHModelResult]:
        """``arch`` result objects, one per ticker (in ticker order)."""
        return [f.result for f in self.fits.values()]

    @property
    def yscale(self) -> list[int]:
        """Scale applied to each ticker's returns before fitting."""
        return [f.yscale for f in self.fits.values()]

    @property
    def convergence_codes(self) -> list[int]:
        """Convergence flag of each ticker's final fit (0 = converged)."""
        return [f.convergence_code for f in self.fits.values()]

    @property
    def coefficients(self) -> list[list[float]]:
        """``[omega, alpha, beta]`` for each ticker."""
        return [f.coefficients for f in self.fits.values()]

    @property
    def constant_mean(self) -> list[float]:
        """Constant mean for each ticker (0 for the zero-mean model)."""
        return [f.constant_mean for f in self.fits.values()]

    def summary(self) -> pd.DataFrame:
        """One row per constituent: parameters, scale and fit statistics."""
        rows = []
        for ticker, f in self.fits.items():
            rows.append({
                "Ticker": ticker,
                "yscale": f.yscale,
                "ConvergenceCode": f.convergence_code,
                **{name: value for name, value in f.result.params.items()},
                "LogLikelihood": f.result.loglikelihood,
                "AIC": f.result.aic,
                "BIC": f.result.bic,
                "NObs": f.result.nobs,
            })
        return pd.DataFrame(rows).set_index("Ticker")

    # ------------------------------------------------------------------- shocks
    def get_normal_shocks(self, horizon: int, nsims: int) -> np.ndarray:
        """Standard normal shocks; correlated across constituents for a portfolio."""
        random_state = np.random.RandomState(self.random_seed)
        if self.single_index is True:
            shocks = random_state.standard_normal(size=(nsims, horizon))
        else:
            sigma = self.std_returns.corr().values
            shocks = random_state.multivariate_normal(
                mean=np.zeros(len(self.tickers)), cov=sigma, size=(nsims, horizon)
            )
        return shocks

    def get_custom_normal_shocks(
        self,
        horizon1: int,
        horizon2: int,
        nsims: int,
        *,
        shock_uplift_days: int = DEFAULT_UPLIFT_DAYS,
        shock_uplift_multiplier: float = DEFAULT_UPLIFT_MULTIPLIER,
    ) -> np.ndarray:
        """Scale the specified number of normal shocks immediately after the lag."""
        if (not isinstance(shock_uplift_days, (int, np.integer))
                or isinstance(shock_uplift_days, bool) or shock_uplift_days < 0):
            raise ValueError("shock_uplift_days must be a nonnegative integer")
        if not np.isfinite(shock_uplift_multiplier) or shock_uplift_multiplier <= 0:
            raise ValueError("shock_uplift_multiplier must be finite and positive")
        horizon = horizon1 + horizon2
        shocks = self.get_normal_shocks(horizon, nsims)
        shocks[:, horizon1 : horizon1 + shock_uplift_days] *= shock_uplift_multiplier
        return shocks

    def _in_sample_window(self, window: tuple[str, str]) -> tuple[str, str]:
        """Require a selection window wholly inside the fitted sample."""
        start, end = date_window(window)
        if start < self.sample_start or end > self.sample_end:
            raise ValueError(
                f"Selection window {start} through {end} must be within the estimation sample "
                f"{self.sample_start} through {self.sample_end}"
            )
        return start, end

    def shock_parameters(self, settings: GarchShockSettings) -> dict[str, Any]:
        """Resolve shock arguments for this estimation sample."""
        window = settings.bootstrap_window
        if settings.shock_type in BOOTSTRAP_SHOCK_TYPES:
            if window is not None:
                window = self._in_sample_window(window)
            else:
                search = settings.bootstrap_search_window or (self.sample_start, self.sample_end)
                start, end = self._in_sample_window(search)
                training = self.training_data.loc[start:end]
                aligned = training.loc[np.isfinite(training).all(axis=1)]
                returns = aligned if self.single_index else aligned.dot(self.weights).to_frame()
                days = settings.bootstrap_window_days
                quantile = settings.bootstrap_volatility_quantile
                assert days is not None and quantile is not None
                if len(returns) < days:
                    raise ValueError(
                        f"Bootstrap search window {start} through {end} has fewer than {days} returns"
                    )
                window = tuple(get_stress_range_single(returns, start, end, ndays=days, alpha=quantile))
        return {
            "shock_type": settings.shock_type,
            "bootstrap_start": None if window is None else window[0],
            "bootstrap_end": None if window is None else window[1],
            "shock_uplift_days": settings.uplift_days,
            "shock_uplift_multiplier": settings.uplift_multiplier,
        }

    def _bootstrap_pool(self, bootstrap_start: str, bootstrap_end: str) -> np.ndarray:
        """Return complete fitted shock rows, preserving joint observations."""
        start, end = self._in_sample_window((bootstrap_start, bootstrap_end))
        fitted_shocks = self.std_residuals if self.single_index else self.std_returns
        pool = fitted_shocks.loc[start:end].to_numpy()
        pool = pool[np.isfinite(pool).all(axis=1)]
        if not len(pool):
            raise ValueError(f"No usable fitted shocks in bootstrap window {start} through {end}")
        return pool[:, 0] if self.single_index else pool

    def get_bootstrap_shocks(
        self, horizon: int, nsims: int, bootstrap_start: str, bootstrap_end: str
    ) -> np.ndarray:
        """Shocks resampled from fitted standardized residuals in the bootstrap window."""
        random_state = np.random.RandomState(self.random_seed)
        pool = self._bootstrap_pool(bootstrap_start, bootstrap_end)
        indices = random_state.randint(0, len(pool), size=(nsims, horizon))
        return pool[indices]

    def get_custom_boot_shocks(
        self,
        horizon1: int,
        horizon2: int,
        nsims: int,
        bootstrap_start: str,
        bootstrap_end: str,
    ) -> np.ndarray:
        """Bootstrapped shocks for ``horizon1``, then normal shocks for ``horizon2``."""
        random_state = np.random.RandomState(self.random_seed)
        if self.single_index is True:
            h2shocks = random_state.standard_normal(size=(nsims, horizon2))
        else:
            fitted_shocks = self.std_returns
            sigma = fitted_shocks.corr().values
            h2shocks = random_state.multivariate_normal(
                mean=np.zeros(fitted_shocks.shape[1]), cov=sigma, size=(nsims, horizon2)
            )
        pool = self._bootstrap_pool(bootstrap_start, bootstrap_end)
        shock_idx = random_state.randint(0, len(pool), size=(nsims, horizon1))
        h1shocks = pool[shock_idx]
        return np.hstack((h1shocks, h2shocks))

    # ---------------------------------------------------------- starting values
    nday_price_sim = staticmethod(nday_price_sim)

    def _start_spec(self, start_vals: Sequence[str | float]) -> tuple[str, str, float]:
        """Resolve the two- or three-value starting-state specification."""
        if len(start_vals) == 2:
            start, quantile = start_vals
            end = self.sample_end
        elif len(start_vals) == 3:
            start, end, quantile = start_vals
        else:
            raise ValueError("start_vals must contain (start, quantile) or (start, end, quantile)")
        start, end = self._in_sample_window((str(start), str(end)))
        quantile = float(quantile)
        if not 0 <= quantile <= 1:
            raise ValueError("The starting-value quantile must be between 0 and 1")
        return start, end, quantile

    @cached_property
    def _starting_score_cache(self) -> dict[tuple[str, str], pd.Series]:
        """Cache the most recent starting-state window for this fit."""
        return {}

    def _starting_scores(self, start: str, end: str) -> pd.Series:
        """Rank fitted starting dates once per window across horizons and quantiles."""
        window = start, end
        cached = self._starting_score_cache.get(window)
        if cached is not None:
            return cached

        forecast_start = max(pd.Timestamp(start), self.training_data.index[0])
        if forecast_start > pd.Timestamp(end):
            raise ValueError(f"No fitted returns in starting-value window {start} through {end}")
        forecasts = [
            fit.forecast(horizon=1, start=forecast_start, reindex=False).variance.iloc[:, 0].loc[:end]
            for fit in self.garch_fit
        ]
        scores = forecasts[0]
        if not self.single_index:
            sigmas = np.sqrt(np.column_stack(forecasts))
            rho = self.std_residuals.corr().values
            portfolio_sigmas = []
            for sigma in sigmas:
                scale = np.diag(sigma)
                covariance = scale.dot(rho).dot(scale)
                portfolio_sigmas.append(np.sqrt(self.weights.dot(covariance).dot(self.weights)))
            scores = pd.Series(portfolio_sigmas, index=scores.index)
        scores = scores.loc[np.isfinite(scores)]
        if scores.empty:
            raise ValueError(f"No usable volatility forecasts from {start} through {end}")

        self._starting_score_cache = {window: scores}
        return scores

    def _initial_state(
        self, selection: tuple[str, str, float] | None
    ) -> tuple[pd.Timestamp, np.ndarray, np.ndarray]:
        """Select the fitted residuals and volatilities for one date."""
        if selection is None:
            selected = self.residuals.index[-1]
        else:
            start, end, quantile = selection
            scores = self._starting_scores(start, end)
            target = scores.quantile(quantile, interpolation="higher")
            selected = scores.index[scores == target][0]
        residuals = self.residuals.loc[selected].to_numpy()
        sigmas = self.conditional_vol.loc[selected].to_numpy()
        return selected, residuals, sigmas

    def get_single_index_startvals(self, start_vals: Sequence[str | float]) -> tuple[float, float]:
        """Return fitted residual and volatility at the requested starting-state quantile."""
        _, residuals, sigmas = self._initial_state(self._start_spec(start_vals))
        return float(residuals[0]), float(sigmas[0])

    def get_multi_index_startvals(self, start_vals: Sequence[str | float]) -> tuple[np.ndarray, np.ndarray]:
        """Return constituent residuals and volatilities for the selected portfolio date."""
        _, residuals, sigmas = self._initial_state(self._start_spec(start_vals))
        return residuals, sigmas

    # --------------------------------------------------------------- simulation
    def _shocks(
        self,
        shock_type: str,
        horizon1: int,
        horizon2: int,
        nsims: int,
        bootstrap_start: str | None,
        bootstrap_end: str | None,
        shock_uplift_days: int,
        shock_uplift_multiplier: float,
    ) -> np.ndarray:
        """Generate the shock array for ``shock_type``.

        Raises
        ------
        ValueError
            for an unknown shock type, or a bootstrap type without its window.
        """
        horizon = horizon1 + horizon2
        if shock_type in BOOTSTRAP_SHOCK_TYPES and (
            bootstrap_start is None or bootstrap_end is None
        ):
            raise ValueError(f"bootstrap_start and bootstrap_end are required for {shock_type!r}")
        if shock_type == "normal":
            return self.get_normal_shocks(horizon, nsims)
        if shock_type == "custom_normal":
            return self.get_custom_normal_shocks(
                horizon1, horizon2, nsims,
                shock_uplift_days=shock_uplift_days, shock_uplift_multiplier=shock_uplift_multiplier,
            )
        if shock_type == "bootstrap":
            return self.get_bootstrap_shocks(horizon, nsims, bootstrap_start, bootstrap_end)
        if shock_type == "custom_bootstrap":
            return self.get_custom_boot_shocks(
                horizon1, horizon2, nsims, bootstrap_start, bootstrap_end
            )
        raise ValueError(f"shock_type must be one of the following: {', '.join(SHOCK_TYPES)}")

    def simulate(
        self,
        horizon1: int,
        horizon2: int,
        ndays: int,
        shock_type: str,
        nsims: int,
        var_p: float = 0.99,
        start_vals: Sequence[str | float] | None = None,
        bootstrap_start: str | None = None,
        bootstrap_end: str | None = None,
        *,
        shock_uplift_days: int = DEFAULT_UPLIFT_DAYS,
        shock_uplift_multiplier: float = DEFAULT_UPLIFT_MULTIPLIER,
    ) -> VaRResult:
        """Simulate price paths and compute n-day VaR.

        Parameters
        ----------
        horizon1 : int
            lag; the first ``horizon1`` simulated days are dropped.
        horizon2 : int
            days simulated after the lag (usually ``252 + ndays - 1``).
        ndays : int
            liquidation period in days.
        shock_type : str
            ``"normal"``, ``"custom_normal"``, ``"bootstrap"`` or
            ``"custom_bootstrap"``.
        nsims : int
            number of simulated paths.
        var_p : float
            confidence level used for each path's VaR. Defaults to 0.99.
        start_vals : Sequence | None
            ``(start, quantile)`` ranks through the sample end. Use
            ``(start, end, quantile)`` to set both bounds or ``None`` for the
            final fitted state.
        bootstrap_start, bootstrap_end : str | None
            bootstrap window (required for the two
            bootstrap shock types).
        shock_uplift_days : int
            Maximum days to scale immediately after the lag with custom normal shocks.
        shock_uplift_multiplier : float
            Factor applied to those shocks. Defaults to the square root of two.

        Returns
        -------
        VaRResult
            VaR and a record of the fitted starting values and applied shock settings.
        """
        horizon = horizon1 + horizon2
        shocks = self._shocks(
            shock_type, horizon1, horizon2, nsims, bootstrap_start, bootstrap_end,
            shock_uplift_days, shock_uplift_multiplier,
        )
        selection = self._start_spec(start_vals) if start_vals is not None else None
        selected, residuals, sigmas = self._initial_state(selection)

        if self.single_index:
            coefs = np.array(self.coefficients[0]).squeeze()
            mean = np.array(self.constant_mean[0])
            ysims, _, _ = nday_price_sim(horizon=horizon, shocks=shocks, coefs=coefs, mean=mean,
                                         resid_start=residuals[0], sigma_start=sigmas[0],
                                         nsims=nsims)
            sim_paths = ysims / self.yscale[0]
        else:
            ysims = np.empty_like(shocks)
            for i in range(len(self.tickers)):
                coefs = np.array(self.coefficients[i]).squeeze()
                mean = np.array(self.constant_mean[i])
                ysims[:, :, i] = nday_price_sim(
                    horizon=horizon, shocks=shocks[:, :, i], coefs=coefs, mean=mean,
                    resid_start=residuals[i], sigma_start=sigmas[i], nsims=nsims,
                )[0] / self.yscale[i]
            sim_paths = np.empty(shape=(nsims, horizon))
            for i in range(nsims):
                sim_paths[i, :] = ysims[i, :, :].dot(self.weights)
        self.sim_paths = sim_paths

        sim_paths_sub = sim_paths[:, horizon1:]
        ndaypc = pd.DataFrame(sim_paths_sub.T).rolling(ndays).sum().dropna().reset_index(drop=True)
        var = ndaypc.quantile(1 - var_p, interpolation="higher") * 100  # log percent

        record = self._result_record(
            var, horizon1, horizon2, ndays, shock_type, nsims, var_p, selection,
            bootstrap_start, bootstrap_end,
        )
        uplift_days = min(shock_uplift_days, horizon2) if shock_type == "custom_normal" else 0
        # Keep full precision and a consistent cell format across Excel and Parquet.
        fitted_state = zip(self.tickers, residuals, sigmas, self.yscale, strict=True)
        starting_values = {
            ticker: {"residual": float(residual), "volatility": float(sigma), "return_scale": scale}
            for ticker, residual, sigma, scale in fitted_state
        }
        record.update({
            "RandomSeed": self.random_seed,
            "StartingValueEnd": selection[1] if selection is not None else None,
            "StartingValueSelectedDate": selected.strftime("%Y-%m-%d"),
            "StartingValues": json.dumps(starting_values),
            "ShockUpliftDays": uplift_days,
            "ShockUpliftMultiplier": shock_uplift_multiplier if uplift_days else 1.0,
        })
        return VaRResult(record=record, sim_paths=sim_paths, nday_returns=ndaypc, var_by_path=var)

    def _result_record(
        self,
        var: pd.Series,
        horizon1: int,
        horizon2: int,
        ndays: int,
        shock_type: str,
        nsims: int,
        var_p: float,
        selection: tuple[str, str, float] | None,
        bootstrap_start: str | None,
        bootstrap_end: str | None,
    ) -> dict[str, Any]:
        """Record the simulation settings, convergence codes and VaR percentiles."""
        is_boot = shock_type in BOOTSTRAP_SHOCK_TYPES
        quantile = f"{100 * selection[2]:g}" if selection is not None else None

        def q(level: float) -> float:
            """Quantile of the per-path VaR at ``level`` (the left tail)."""
            return var.quantile(1 - level, interpolation="higher")

        return {
            "Tickers": self.ticker_description,
            "Weights": self.weight_description,
            "SampleStart": self.sample_start,
            "SampleEnd": self.sample_end,
            "BootstrapStart": bootstrap_start if is_boot else None,
            "BootstrapEnd": bootstrap_end if is_boot else None,
            "ShockType": shock_type,
            "VaRp": str(round(var_p * 100)) + "Q",
            "MeanModel": self.mean_model,
            "VolatilityModel": self.vol_model,
            "Method": (
                f"GarchSim_{shock_type}_{quantile}"
                if quantile is not None
                else f"GarchSim_{shock_type}"
            ),
            "Horizon1": horizon1,
            "Horizon2": horizon2,
            "NDays": ndays,
            "Simulations": nsims,
            "StartingValueQ": f"{quantile}Q" if quantile is not None else "None",
            "StartingValueDate": selection[0] if selection is not None else "None",
            "ConvergencyCode": ";".join([str(x) for x in self.convergence_codes]),
            "LogVaR_50": round(q(0.50) * -1, 4),
            "LogVaR_75": round(q(0.75) * -1, 4),
            "LogVaR_95": round(q(0.95) * -1, 4),
            "LogVaR_99": round(q(0.99) * -1, 4),
            "VaR_50": round(-(np.exp(q(0.5) / 100) - 1) * 100, 4),
            "VaR_75": round(-(np.exp(q(0.75) / 100) - 1) * 100, 4),
            "VaR_95": round(-(np.exp(q(0.95) / 100) - 1) * 100, 4),
            "VaR_99": round(-(np.exp(q(0.99) / 100) - 1) * 100, 4),
        }

    # ------------------------------------------------------------------ plotting
    def plot_fit(
        self,
        ticker: str | None = None,
        *,
        title: str | None = None,
        width: int | None = None,
        height: int | None = None,
        **kwargs: Any,
    ) -> go.Figure:
        """See :func:`volatility_factor.plotting.garch_fit_plot`."""
        from volatility_factor.plotting import garch_fit_plot

        return garch_fit_plot(self, ticker=ticker, title=title, width=width, height=height, **kwargs)
