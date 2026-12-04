"""Normalize VaR thresholds for backtesting and monitoring."""

from __future__ import annotations

import os
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from volatility_factor._utils import date_window
from volatility_factor.results import BATCH_VAR_COLUMNS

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


def file_thresholds(var_file: VaRFile) -> Iterator[tuple[VaRThreshold, tuple[str, str], str, float]]:
    """Read the shared long CSV/Parquet layout and yield validated thresholds."""
    path = Path(var_file)
    suffix = path.suffix.lower()
    if suffix == ".csv":
        frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    elif suffix == ".parquet":
        frame = pd.read_parquet(path)
    else:
        raise ValueError("A batch VaR file must be CSV or Parquet")
    missing = [column for column in BATCH_VAR_COLUMNS if column not in frame]
    if missing:
        raise ValueError(f"VaR file {path} is missing required columns: {', '.join(missing)}")

    for number, row in enumerate(frame[list(BATCH_VAR_COLUMNS)].itertuples(index=False), 1):
        try:
            factor_id = _required_text(row.Volatility_Factor_ID, "Volatility_Factor_ID")
            tickers = tuple(part.strip() for part in _required_text(row.Tickers, "Tickers").split(";"))
            if not all(tickers) or len(set(tickers)) != len(tickers):
                raise ValueError("Tickers must contain unique, nonempty ticker symbols")
            weights = None
            if not pd.isna(row.Weights) and str(row.Weights).strip():
                weights = tuple(map(float, str(row.Weights).split(";")))
                if len(weights) != len(tickers) or not np.isfinite(weights).all():
                    raise ValueError("Weights must contain one finite number per ticker")
                if not np.isclose(sum(weights), 1.0):
                    raise ValueError("Weights must add to one")
            horizon = float(row.NDays)
            if not horizon.is_integer() or horizon < 1:
                raise ValueError("NDays must be a positive integer")
            confidence = _required_text(row.VaRQ, "VaRQ")
            level = float(confidence[:-1]) if confidence.endswith("Q") else float("nan")
            if not 0 < level < 100:
                raise ValueError("VaRQ must be a confidence such as 95Q")
            value = float(row.VaR)
            if not np.isfinite(value):
                raise ValueError("VaR must be a finite arithmetic percentage")
            window = date_window((row.ForecastStart, row.ForecastEnd))
            method = _required_text(row.Method, "Method")
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid VaR row {number} in {path}: {exc}") from exc
        yield VaRThreshold(factor_id, tickers, weights, int(horizon), value), window, method, level


def _required_text(value: object, column: str) -> str:
    """Read a nonempty text field without silently converting missing values."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{column} must be a nonempty string")
    return value.strip()


def monitoring_thresholds(var_file: VaRFile, var_level: float) -> dict[tuple[str, int], VaRThreshold]:
    """Select one confidence and require an unambiguous threshold per factor and horizon."""
    selected = {}
    for threshold, _, _, percent in file_thresholds(var_file):
        if not np.isclose(percent, 100 * var_level, rtol=0, atol=1e-9):
            continue
        key = (threshold.factor_id, threshold.ndays)
        if key in selected:
            raise ValueError(f"Multiple VaR thresholds for {key} at {percent:g}Q. Use one run per file.")
        selected[key] = threshold
    if not selected:
        raise ValueError(f"The VaR file has no thresholds at {100 * var_level:g}Q")
    return selected
