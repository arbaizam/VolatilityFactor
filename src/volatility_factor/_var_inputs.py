"""Normalize VaR thresholds for backtesting and monitoring."""

from __future__ import annotations

import os
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from volatility_factor.results import _melt_arithmetic_var

if TYPE_CHECKING:
    from volatility_factor.data import Factor

VaRFile = str | os.PathLike[str]


@dataclass(frozen=True)
class VaRThreshold:
    """An arithmetic VaR percentage and the portfolio and horizon it applies to."""

    factor_id: str
    tickers: tuple[str, ...]
    weights: tuple[float, ...] | None
    ndays: int
    value: float

    @classmethod
    def for_factor(cls, factor_id: str, factor: Factor, ndays: int, value: float) -> VaRThreshold:
        """Attach a configured portfolio and a horizon to an arithmetic VaR."""
        return cls(factor_id, factor.tickers, factor.weights, ndays, value)


def read_var_file(var_file: VaRFile) -> dict[tuple[str, int], float]:
    """Read unique ID and NDays pairs with VaR in arithmetic percent."""
    frame = pd.read_csv(var_file, dtype=str, keep_default_na=False)
    if "ID" not in frame:
        frame = frame.rename(columns={"Volatility_Factor_ID": "ID"})
    required = ["ID", "NDays", "VaR"]
    missing = [column for column in required if column not in frame]
    if missing:
        raise ValueError(f"VaR CSV is missing required columns: {', '.join(missing)}")
    if frame.empty:
        raise ValueError("VaR CSV must contain at least one threshold")

    ids = frame["ID"].str.strip()
    horizons = pd.to_numeric(frame["NDays"], errors="coerce")
    values = pd.to_numeric(frame["VaR"], errors="coerce")
    if ids.eq("").any():
        raise ValueError("VaR CSV contains a blank ID")
    if not np.isfinite(horizons).all() or horizons.le(0).any() or horizons.mod(1).ne(0).any():
        raise ValueError("NDays in the VaR CSV must be a positive integer")
    if not np.isfinite(values).all() or values.lt(0).any():
        raise ValueError("VaR in the CSV must be a finite, nonnegative arithmetic percentage")

    thresholds = {}
    for factor_id, ndays, value in zip(ids, horizons, values, strict=True):
        key = (factor_id, int(ndays))
        if key in thresholds:
            raise ValueError(f"Duplicate VaR CSV threshold for {factor_id!r} at {ndays:g} days")
        thresholds[key] = float(value)
    return thresholds


def var_for_factor(var_file: VaRFile, factor_id: str, ndays: int) -> float:
    """Require a CSV threshold for the requested factor and horizon."""
    try:
        return read_var_file(var_file)[factor_id, ndays]
    except KeyError:
        raise ValueError(f"VaR CSV has no threshold for {factor_id!r} at {ndays} days") from None


def factor_thresholds(
    factors: Mapping[str, Factor], var_file: VaRFile, ndays: int | None = None
) -> Iterator[VaRThreshold]:
    """Resolve relevant CSV rows to the configured portfolios in file order."""
    for (factor_id, horizon), value in read_var_file(var_file).items():
        if ndays is not None and horizon != ndays:
            continue
        if factor_id not in factors:
            raise ValueError(f"VaR CSV ID {factor_id!r} is absent from the supplied factors")
        yield VaRThreshold.for_factor(factor_id, factors[factor_id], horizon, value)


def wide_thresholds(results: pd.DataFrame) -> Iterator[tuple[VaRThreshold, tuple[str, str], str, float]]:
    """Yield each wide result's thresholds with forecast window, method and confidence percent."""
    for row in _melt_arithmetic_var(results).itertuples(index=False):
        threshold = VaRThreshold(
            row.Volatility_Factor_ID, tuple(str(row.Tickers).split(";")),
            None if row.Weights is None else tuple(map(float, str(row.Weights).split(";"))),
            int(row.NDays), row.VaR,
        )
        window = (pd.to_datetime(row.ForecastStart).strftime("%Y-%m-%d"),
                  pd.to_datetime(row.ForecastEnd).strftime("%Y-%m-%d"))
        yield threshold, window, row.Method, int(row.VaRQ.rsplit("_", 1)[-1])
