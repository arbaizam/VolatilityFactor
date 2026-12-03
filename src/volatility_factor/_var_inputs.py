"""Read arithmetic VaR thresholds keyed by configured factor and horizon."""

from __future__ import annotations

import os
from collections.abc import Iterator

import numpy as np
import pandas as pd

from volatility_factor.config import Config, FactorConfig

VaRFile = str | os.PathLike[str]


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
    config: Config, var_file: VaRFile, ndays: int | None = None
) -> Iterator[tuple[FactorConfig, int, float]]:
    """Resolve relevant CSV rows to the configured portfolios in file order."""
    factors = config.factors
    for (factor_id, horizon), value in read_var_file(var_file).items():
        if ndays is not None and horizon != ndays:
            continue
        if factor_id not in factors:
            raise ValueError(f"VaR CSV ID {factor_id!r} is absent from var_settings")
        yield factors[factor_id], horizon, value
