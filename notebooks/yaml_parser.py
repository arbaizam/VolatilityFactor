"""Strict YAML inputs for the notebooks. Model code receives only explicit arguments."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from math import isclose, isfinite
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from volatility_factor import Factor, GarchShockSettings, create_periods

Window = tuple[str, str]


class _UniqueKeys(yaml.SafeLoader):
    """Reject duplicate keys instead of silently taking the last value."""

    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict:
        """Read one mapping with unique string keys."""
        self.flatten_mapping(node)
        result = {}
        for key, value in node.value:
            name = self.construct_object(key, deep=deep)
            if not isinstance(name, str) or name in result:
                raise ValueError(f"Invalid or duplicate YAML key {name!r} at line {key.start_mark.line + 1}")
            result[name] = self.construct_object(value, deep=deep)
        return result


@dataclass(frozen=True)
class RunInputs:
    """Validated inputs and explicitly named files for one notebook model run."""

    model: str
    pricing_data: Path
    factors: dict[str, Factor]
    sample_window: Window
    forecast_window: Window | None
    model_args: dict[str, Any]
    outputs: dict[str, Path]


@dataclass(frozen=True)
class PricingRefresh:
    """Explicit files and merge mode for the pricing refresh notebook."""

    current_csv: Path
    holidays: Path
    ice_file: Path | None
    jpm_file: Path | None
    override: bool
    outputs: dict[str, Path]


def _mapping(
    value: Any, name: str, *, required: tuple[str, ...] = (), optional: tuple[str, ...] = ()
) -> dict[str, Any]:
    if not isinstance(value, dict) or (not value and not optional):
        raise ValueError(f"{name} must be a mapping")
    if required or optional:
        missing = sorted(set(required) - value.keys())
        unknown = sorted(value.keys() - set(required) - set(optional))
        if missing or unknown:
            raise ValueError(f"{name}: missing keys {missing}; unknown keys {unknown}")
    return value


def _read(path: Path, yaml_text: str | None) -> dict[str, Any]:
    source = path.read_text(encoding="utf-8-sig") if yaml_text is None else yaml_text
    try:
        config = yaml.load(source, Loader=_UniqueKeys)
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML for {path}: {exc}") from exc
    return _mapping(config, str(path))


def _text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")
    return value.strip()


def _int(value: Any, name: str, minimum: int = 1) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer of at least {minimum}")
    return value


def _number(value: Any, name: str) -> float:
    if type(value) not in (int, float) or not isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def _date(value: Any, name: str) -> str:
    if type(value) is date:
        return value.isoformat()
    try:
        converted = date.fromisoformat(_text(value, name))
        if converted.isoformat() == value:
            return value
    except ValueError:
        pass
    raise ValueError(f"{name} must be a date in YYYY-MM-DD format")


def _sample_subwindow(value: Any, name: str, sample: Window) -> Window:
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError(f"{name} must contain [start, end]")
    start, end = (_date(day, name) for day in value)
    if not sample[0] <= start <= end <= sample[1]:
        raise ValueError(f"{name} must be ordered and within the estimation sample {sample}")
    return start, end


def _path(base: Path, value: Any, name: str, suffixes: tuple[str, ...]) -> Path:
    path = (base / _text(value, name)).resolve()
    if path.suffix.lower() not in suffixes:
        raise ValueError(f"{name} must use one of these extensions: {', '.join(suffixes)}")
    return path


def _outputs(
    base: Path, value: Any, formats: dict[str, str], protected: tuple[Path, ...]
) -> dict[str, Path]:
    settings = _mapping(value, "outputs", required=tuple(formats))
    outputs = {
        key: _path(base, settings[key], f"outputs.{key}", (suffix,)) for key, suffix in formats.items()
    }
    if len(set(outputs.values())) != len(outputs) or any(path in protected for path in outputs.values()):
        raise ValueError("Output filenames must be distinct and separate from the input files")
    return outputs


def _factors(value: Any) -> dict[str, Factor]:
    factors = {}
    for factor_id, record in _mapping(value, "factors").items():
        if _text(factor_id, "factor ID") != factor_id:
            raise ValueError(f"Factor ID {factor_id!r} has leading or trailing whitespace")
        fields = _mapping(
            record, factor_id, required=("tickers", "ndays"), optional=("weights", "description"),
        )
        tickers, ndays = fields["tickers"], fields["ndays"]
        if not isinstance(tickers, list) or not tickers or not isinstance(ndays, list) or not ndays:
            raise ValueError(f"{factor_id}: tickers and ndays must be nonempty lists")
        tickers = tuple(_text(ticker, f"{factor_id}.tickers") for ticker in tickers)
        ndays = tuple(_int(nday, f"{factor_id}.ndays") for nday in ndays)
        if len(set(tickers)) != len(tickers) or len(set(ndays)) != len(ndays):
            raise ValueError(f"{factor_id}: duplicate tickers or horizons")
        weights = fields.get("weights")
        if weights is not None:
            if not isinstance(weights, list) or len(weights) != len(tickers):
                raise ValueError(f"{factor_id}: supply one weight per ticker")
            weights = tuple(_number(weight, f"{factor_id}.weights") for weight in weights)
            if not isclose(sum(weights), 1.0, abs_tol=1e-8):
                raise ValueError(f"{factor_id}: weights must sum to one")
        description = fields.get("description")
        if description is not None:
            description = _text(description, f"{factor_id}.description")
        factors[factor_id] = Factor(tickers, ndays, weights, description)
    return factors


def _periods(value: Any, forecast_months: int, forecast_lag: int) -> tuple[Window, Window]:
    period = _mapping(value, "period_settings", required=("last_sample_date", "sample_years"))
    end = _date(period["last_sample_date"], "last_sample_date")
    if not pd.Timestamp(end).is_month_end:
        raise ValueError("last_sample_date must be a month-end date")
    years = _int(period["sample_years"], "sample_years")
    samples, forecasts = create_periods(end, 1, forecast_months, forecast_lag, years)
    return (samples[0][0], samples[0][1]), (forecasts[0][0], forecasts[0][1])


def _garch_shocks(value: Any, sample: Window) -> GarchShockSettings:
    fields = _mapping(value, "shocks", optional=(
        "type", "bootstrap_window", "bootstrap_search_window", "bootstrap_window_days",
        "bootstrap_volatility_quantile", "uplift_days", "uplift_multiplier", "random_seed",
    ))
    args = {}
    if "type" in fields:
        args["shock_type"] = _text(fields["type"], "shocks.type")
    for key in ("bootstrap_window", "bootstrap_search_window"):
        if key in fields:
            args[key] = _sample_subwindow(fields[key], f"shocks.{key}", sample)
    for key, minimum in (("bootstrap_window_days", 2), ("uplift_days", 0), ("random_seed", 0)):
        if key in fields:
            args[key] = _int(fields[key], f"shocks.{key}", minimum)
    for key in ("bootstrap_volatility_quantile", "uplift_multiplier"):
        if key in fields:
            args[key] = _number(fields[key], f"shocks.{key}")
    return GarchShockSettings(**args)


def _garch_args(garch: dict[str, Any], sample: Window) -> dict[str, Any]:
    """Validate the GARCH simulation arguments against the estimation sample."""
    quantile = _number(garch["start_point_quantile"], "garch.start_point_quantile")
    if not 0 <= quantile <= 1:
        raise ValueError("garch.start_point_quantile must be between 0 and 1")
    return {
        "horizon1": _int(garch["horizon1"], "garch.horizon1", 0),
        "horizon2": _int(garch["horizon2"], "garch.horizon2"),
        "nsims": _int(garch["nsims"], "garch.nsims"),
        "start_point_window": _sample_subwindow(
            garch["start_point_window"], "garch.start_point_window", sample,
        ),
        "start_point_quantile": quantile,
        "shocks": _garch_shocks(garch["shocks"], sample) if "shocks" in garch else GarchShockSettings(),
    }


def load_run(path: str | Path, *, model: str, yaml_text: str | None = None) -> RunInputs:
    """Validate the supplied VaR model sections and return inputs for the selected model."""
    models = ("garch", "circular_bootstrap")
    if model not in models:
        raise ValueError("model must be garch or circular_bootstrap")
    path = Path(path).resolve()
    source = _mapping(
        _read(path, yaml_text), "VaR specifications",
        required=("pricing_data", "factors", "period_settings"), optional=models,
    )
    if model not in source:
        raise ValueError(f"{path.name} is missing the selected {model} section")
    prices = _path(path.parent, source["pricing_data"], "pricing_data", (".csv", ".parquet"))
    factors = _factors(source["factors"])
    protected = (path, prices)
    garch = {}
    if "garch" in source:
        garch = _mapping(source["garch"], "garch", required=(
            "forecast_months", "forecast_lag", "horizon1", "horizon2", "nsims",
            "start_point_window", "start_point_quantile", "outputs",
        ), optional=("shocks",))
    months = _int(garch.get("forecast_months", 12), "garch.forecast_months")
    lag = _int(garch.get("forecast_lag", 0), "garch.forecast_lag", 0)
    sample, forecast = _periods(source["period_settings"], months, lag)

    runs = {}
    if garch:
        outputs = _outputs(
            path.parent, garch["outputs"],
            {"excel": ".xlsx", "parquet": ".parquet", "qa": ".xlsx"}, protected,
        )
        runs["garch"] = RunInputs(
            "garch", prices, factors, sample, forecast, _garch_args(garch, sample), outputs,
        )
        protected += tuple(outputs.values())
    if "circular_bootstrap" in source:
        bootstrap = _mapping(
            source["circular_bootstrap"], "circular_bootstrap", required=("nboot", "var_p", "outputs"),
        )
        var_p = _number(bootstrap["var_p"], "circular_bootstrap.var_p")
        if not 0 < var_p < 1:
            raise ValueError("circular_bootstrap.var_p must be between 0 and 1")
        args = {"nboot": _int(bootstrap["nboot"], "circular_bootstrap.nboot"), "var_p": var_p}
        outputs = _outputs(path.parent, bootstrap["outputs"], {"excel": ".xlsx"}, protected)
        runs["circular_bootstrap"] = RunInputs(
            "circular_bootstrap", prices, factors, sample, None, args, outputs,
        )
    return runs[model]


def load_pricing_refresh(path: str | Path, *, yaml_text: str | None = None) -> PricingRefresh:
    """Read explicit pricing-refresh paths; require the holiday CSV at startup."""
    path = Path(path).resolve()
    fields = _mapping(_read(path, yaml_text), "pricing refresh", required=(
        "current_csv", "holidays", "outputs",
    ), optional=("ice_file", "jpm_file", "override"))
    base = path.parent
    current = _path(base, fields["current_csv"], "current_csv", (".csv",))
    holidays = _path(base, fields["holidays"], "holidays", (".csv",))
    if not holidays.is_file():
        raise FileNotFoundError(holidays)
    ice = None if fields.get("ice_file") is None else _path(base, fields["ice_file"], "ice_file", (".xlsx",))
    jpm = None if fields.get("jpm_file") is None else _path(base, fields["jpm_file"], "jpm_file", (".csv",))
    override = fields.get("override", False)
    if type(override) is not bool:
        raise ValueError("override must be true or false")
    inputs = tuple(file for file in (path, current, holidays, ice, jpm) if file is not None)
    if len(inputs) != len(set(inputs)):
        raise ValueError("Pricing refresh input paths must be distinct")
    outputs = _outputs(
        base, fields["outputs"], {"review": ".csv", "observations": ".csv", "coverage": ".csv"}, inputs,
    )
    return PricingRefresh(current, holidays, ice, jpm, override, outputs)
