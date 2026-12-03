"""Model configuration (the ``var_config_volfactor.yml`` file).

Nothing is read at import time. The active configuration is resolved lazily, in order:

1. a config passed explicitly (``config=`` arguments, :func:`set_config`, :func:`use_config`)
2. the ``VOLFACTOR_CONFIG`` environment variable
3. ``configs/var_config_volfactor.yml`` in the working directory or any parent directory

Relative paths inside the file (``pricing_data``, ``loc_output``) are resolved against
the directory that contains the config file, so notebooks work from any folder.
"""

from __future__ import annotations

import os
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from math import isfinite, sqrt
from pathlib import Path
from typing import Any

import yaml

from volatility_factor._utils import date_window

CONFIG_ENV_VAR = "VOLFACTOR_CONFIG"
DEFAULT_CONFIG_RELPATH = Path("configs") / "var_config_volfactor.yml"
SHOCK_TYPES = ("normal", "custom_normal", "bootstrap", "custom_bootstrap")
BOOTSTRAP_SHOCK_TYPES = ("bootstrap", "custom_bootstrap")
DEFAULT_UPLIFT_DAYS = 5
DEFAULT_UPLIFT_MULTIPLIER = sqrt(2.0)


def _normalize_weights(value: Any) -> tuple[float, ...] | None:
    """YAML weights are either a list or the literal ``None`` / ``"None"``."""
    if value is None or (isinstance(value, str) and value.strip().lower() == "none"):
        return None
    return tuple(value)


def _optional_window(value: Any) -> tuple[str, str] | None:
    """Read a YAML date pair, allowing an omitted window."""
    if value is None:
        return None
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError("Date windows must contain [start, end]")
    return date_window((str(value[0]), str(value[1])))


@dataclass(frozen=True)
class FactorConfig:
    """One entry of ``var_settings``."""

    volatility_factor_id: str
    tickers: tuple[str, ...]
    ndays: tuple[int, ...]
    weights: tuple[float, ...] | None = None
    description: str | None = None

    @classmethod
    def from_dict(cls, volatility_factor_id: str, values: Mapping[str, Any]) -> FactorConfig:
        """Build from one ``var_settings`` entry.

        Parameters
        ----------
        volatility_factor_id : str
            the entry's key.
        values : Mapping[str, Any]
            The tickers, horizons, optional weights and optional description.
        """
        description = values.get("description")
        if description is not None and not isinstance(description, str):
            raise ValueError(f"description for {volatility_factor_id!r} must be a string")
        return cls(
            volatility_factor_id=str(volatility_factor_id),
            tickers=tuple(values["tickers"]),
            ndays=tuple(int(n) for n in values["ndays"]),
            weights=_normalize_weights(values.get("weights")),
            description=description.strip() if description else None,
        )

    @property
    def ticker_list(self) -> list[str]:
        """Tickers as a list."""
        return list(self.tickers)

    @property
    def weight_list(self) -> list[float] | None:
        """Weights as a list, or ``None`` for equal weights."""
        return None if self.weights is None else list(self.weights)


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
            if not isinstance(days, int) or days < 2:
                raise ValueError("shocks.bootstrap_window_days must be an integer of at least 2")
            if not 0 <= quantile <= 1:
                raise ValueError("shocks.bootstrap_volatility_quantile must be between 0 and 1")

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> GarchShockSettings:
        """Parse the optional ``garch_settings.shocks`` mapping."""
        quantile = values.get("bootstrap_volatility_quantile")
        return cls(
            shock_type=values.get("type", "custom_normal"),
            bootstrap_window=_optional_window(values.get("bootstrap_window")),
            bootstrap_window_days=values.get("bootstrap_window_days"),
            bootstrap_volatility_quantile=None if quantile is None else float(quantile),
            bootstrap_search_window=_optional_window(values.get("bootstrap_search_window")),
            uplift_days=values.get("uplift_days", DEFAULT_UPLIFT_DAYS),
            uplift_multiplier=float(values.get("uplift_multiplier", DEFAULT_UPLIFT_MULTIPLIER)),
            random_seed=values.get("random_seed", 1),
        )


@dataclass(frozen=True)
class GarchSettings:
    """The ``garch_settings`` section."""

    last_sample_date: str
    horizon1: int
    horizon2: int
    nsims: int
    number_of_periods: int
    sample_years: int
    forecast_months: int
    forecast_lag: int
    start_point_quantiles: tuple[float, ...] = (0.50,)
    start_point_lookback_months: int = 12
    start_point_window: tuple[str, str] | None = None
    shocks: GarchShockSettings = GarchShockSettings()

    def __post_init__(self) -> None:
        """Validate the configured starting-value selection."""
        if not self.start_point_quantiles or any(not 0 <= q <= 1 for q in self.start_point_quantiles):
            raise ValueError("start_point_quantiles must contain at least one quantile between 0 and 1")
        months = self.start_point_lookback_months
        if not isinstance(months, int) or isinstance(months, bool) or months < 1:
            raise ValueError("start_point_lookback_months must be a positive integer")

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> GarchSettings:
        """Build from the ``garch_settings`` section.

        Parameters
        ----------
        values : Mapping[str, Any]
            the section as a mapping.
        """
        return cls(
            last_sample_date=str(values["last_sample_date"]),
            horizon1=int(values["horizon1"]),
            horizon2=int(values["horizon2"]),
            nsims=int(values["nsims"]),
            number_of_periods=int(values["number_of_periods"]),
            sample_years=int(values["sample_years"]),
            forecast_months=int(values["forecast_months"]),
            forecast_lag=int(values["forecast_lag"]),
            start_point_quantiles=tuple(map(float, values.get("start_point_quantiles", (0.50,)))),
            start_point_lookback_months=values.get("start_point_lookback_months", 12),
            start_point_window=_optional_window(values.get("start_point_window")),
            shocks=GarchShockSettings.from_dict(values.get("shocks", {}) or {}),
        )


@dataclass(frozen=True)
class Config:
    """Parsed configuration file.

    Examples
    --------
    >>> cfg = Config.load("configs/var_config_volfactor.yml")
    >>> cfg.factor("agy_cmo").tickers
    """

    raw: Mapping[str, Any]
    path: Path | None = None

    # ----------------------------------------------------------------- loading
    @classmethod
    def load(cls, path: str | os.PathLike | None = None) -> Config:
        """Load a YAML config. With no path, use the default resolution order."""
        resolved = Path(path) if path is not None else _discover_config_path()
        if resolved is None:
            raise FileNotFoundError(
                f"No config file found. Pass a path, set ${CONFIG_ENV_VAR}, or run from a "
                f"directory that contains {DEFAULT_CONFIG_RELPATH}."
            )
        with resolved.open("r", encoding="utf-8") as handle:
            raw = yaml.safe_load(handle) or {}
        return cls(raw=raw, path=resolved.resolve())

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any], base_dir: str | os.PathLike | None = None) -> Config:
        """Build a config from a dict. ``base_dir`` anchors relative paths."""
        path = Path(base_dir).resolve() / "<dict>" if base_dir is not None else None
        return cls(raw=dict(raw), path=path)

    # ----------------------------------------------------------------- sections
    @property
    def base_dir(self) -> Path:
        """Directory that relative paths in the config are resolved against."""
        return self.path.parent if self.path is not None else Path.cwd()

    @property
    def data_settings(self) -> Mapping[str, Any]:
        """The ``data_settings`` section (empty if absent)."""
        return self.raw.get("data_settings", {}) or {}

    @property
    def garch(self) -> GarchSettings:
        """The model and simulation settings from ``garch_settings``."""
        return GarchSettings.from_dict(self.raw.get("garch_settings", {}))

    @property
    def factors(self) -> dict[str, FactorConfig]:
        """Configured factors keyed by ``volatility_factor_id``, in file order."""
        return {
            vf_id: FactorConfig.from_dict(vf_id, values)
            for vf_id, values in (self.raw.get("var_settings", {}) or {}).items()
        }

    def factor(self, volatility_factor_id: str) -> FactorConfig:
        """One configured factor.

        Parameters
        ----------
        volatility_factor_id : str
            key in ``var_settings``.

        Raises
        ------
        KeyError
            if the id is not configured (the message lists the known ids).
        """
        try:
            return self.factors[volatility_factor_id]
        except KeyError:
            known = ", ".join(self.factors) or "<none>"
            raise KeyError(
                f"Unknown volatility_factor_id {volatility_factor_id!r}. Known ids: {known}"
            ) from None

    def find_factor_id(self, tickers: Sequence[str]) -> str | None:
        """The factor id configured for exactly these tickers (order matters; the last match wins)."""
        found = None
        for vf_id, factor in self.factors.items():
            if list(factor.tickers) == list(tickers):
                found = vf_id
        return found

    def factor_by_description(self, description: str) -> FactorConfig:
        """Find one factor by its configured description, ignoring case and outer spaces.

        Raises
        ------
        KeyError
            If no configured factor has the description.
        ValueError
            If more than one factor has the description.
        """
        query = description.strip().casefold()
        matches = [
            factor for factor in self.factors.values()
            if factor.description and factor.description.casefold() == query
        ]
        if not matches:
            raise KeyError(f"Unknown factor description: {description!r}")
        if len(matches) > 1:
            ids = ", ".join(factor.volatility_factor_id for factor in matches)
            raise ValueError(f"Ambiguous factor description {description!r}. Matching IDs: {ids}")
        return matches[0]

    def resolve_path(self, value: str | os.PathLike) -> Path:
        """Resolve a path from the config file.

        Parameters
        ----------
        value : str | path-like
            absolute path, or a path relative to the config file's directory.

        Returns
        -------
        Path
            Absolute path.
        """
        path = Path(value)
        return path if path.is_absolute() else (self.base_dir / path).resolve()

    @property
    def pricing_data_path(self) -> Path | None:
        """``data_settings.pricing_data`` as an absolute path, or ``None``."""
        value = self.data_settings.get("pricing_data")
        return self.resolve_path(value) if value else None

    @property
    def output_dir(self) -> Path:
        """``data_settings.loc_output`` as an absolute path (default ``output``)."""
        return self.resolve_path(self.data_settings.get("loc_output", "output"))

    @property
    def output_file(self) -> Path:
        """``loc_output / output_filename`` (the stem used for all saved outputs)."""
        return self.output_dir / self.data_settings.get("output_filename", "combined_vars.xlsx")

    def periods(self) -> tuple[list[list[str]], list[list[str]]]:
        """Sample and forecast windows from ``garch_settings`` (see :func:`create_periods`)."""
        from volatility_factor.periods import create_periods

        g = self.garch
        return create_periods(
            last_sample_date=g.last_sample_date,
            periods=g.number_of_periods,
            forecast_mos=g.forecast_months,
            forecast_lag=g.forecast_lag,
            sample_yrs=g.sample_years,
        )


# --------------------------------------------------------------------------- #
# Active (default) configuration
# --------------------------------------------------------------------------- #
ConfigLike = Config | str | os.PathLike[str] | Mapping[str, Any]
_active_config: Config | None = None


def _discover_config_path() -> Path | None:
    """Find the default config file.

    Checks ``$VOLFACTOR_CONFIG``, then ``configs/var_config_volfactor.yml`` in the working
    directory and each parent directory.

    Returns
    -------
    Path | None
        The path, or ``None`` if none is found.
    """
    env = os.environ.get(CONFIG_ENV_VAR)
    if env:
        return Path(env)
    cwd = Path.cwd().resolve()
    for directory in (cwd, *cwd.parents):
        candidate = directory / DEFAULT_CONFIG_RELPATH
        if candidate.is_file():
            return candidate
    return None


def _coerce_config(config: ConfigLike) -> Config:
    """Turn a :class:`Config`, path or dict into a :class:`Config`."""
    if isinstance(config, Config):
        return config
    if isinstance(config, Mapping):
        return Config.from_dict(config)
    return Config.load(config)


def get_config(config: ConfigLike | None = None) -> Config:
    """Return ``config`` coerced to :class:`Config`, or the active default config."""
    global _active_config
    if config is not None:
        return _coerce_config(config)
    if _active_config is None:
        _active_config = Config.load()
    return _active_config


def set_config(config: ConfigLike | None) -> Config | None:
    """Set the active default config (``None`` resets to automatic discovery)."""
    global _active_config
    _active_config = None if config is None else _coerce_config(config)
    return _active_config


@contextmanager
def use_config(config: ConfigLike) -> Iterator[Config]:
    """Temporarily make ``config`` the active default (handy in tests)."""
    global _active_config
    previous = _active_config
    _active_config = _coerce_config(config)
    try:
        yield _active_config
    finally:
        _active_config = previous
