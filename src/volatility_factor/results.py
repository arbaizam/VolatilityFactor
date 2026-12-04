"""Result containers returned by the VaR models."""

from __future__ import annotations

import os
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    import plotly.graph_objects as go

CONFIDENCE_LEVELS = (0.50, 0.75, 0.95, 0.99)
VaRMethod = Literal["garch", "historical"]
VAR_COLUMNS = ["VaR_50", "VaR_75", "VaR_95", "VaR_99"]
LOG_VAR_COLUMNS = ["LogVaR_50", "LogVaR_75", "LogVaR_95", "LogVaR_99"]
BATCH_VAR_COLUMNS = (
    "Volatility_Factor_ID", "Tickers", "Weights", "NDays", "ForecastStart", "ForecastEnd",
    "Method", "VaRQ", "VaR",
)
DATE_COLUMNS = [
    "SampleStart",
    "SampleEnd",
    "ForecastStart",
    "ForecastEnd",
    "BootstrapStart",
    "BootstrapEnd",
    "StartingValueDate",
    "StartingValueEnd",
    "StartingValueSelectedDate",
]


def save_results(frame: pd.DataFrame, path: str | os.PathLike[str], *, index: bool = False) -> Path:
    """Write one frame to the explicit Excel, Parquet or CSV path and return the path."""
    path = Path(path)
    writers = {".xlsx": frame.to_excel, ".parquet": frame.to_parquet, ".csv": frame.to_csv}
    suffix = path.suffix.lower()
    if suffix not in writers:
        raise ValueError("Results path must end in .xlsx, .parquet or .csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as directory:
        staged = Path(directory) / f"result{suffix}"
        writers[suffix](staged, index=index)
        staged.replace(path)
    return path


@dataclass(frozen=True)
class VaRResult(Mapping[str, Any]):
    """Output of :meth:`GarchSim.simulate`.

    Behaves like a read-only dict of the results (``result["VaR_99"]``, ``dict(result)``)
    and also keeps the simulation arrays.

    Attributes
    ----------
    record : dict[str, Any]
        Simulation settings, VaR and audit fields. ``StartingValues`` is JSON
        keyed by ticker, with the residual and volatility in daily log-return
        units and the scale used for fitting each ticker.
    sim_paths : numpy.ndarray
        ``(nsims, horizon)`` simulated one-day log returns (portfolio level).
    nday_returns : pandas.DataFrame
        rolling ``ndays`` sums of the forecast part of each path
        (rows = rolling windows, columns = simulations).
    var_by_path : pandas.Series
        VaR quantile of each path, in log-percent.
    """

    record: dict[str, Any]
    sim_paths: np.ndarray = field(repr=False)
    nday_returns: pd.DataFrame = field(repr=False)
    var_by_path: pd.Series = field(repr=False)

    # Mapping interface ---------------------------------------------------------
    def __getitem__(self, key: str) -> Any:
        """Value from the result dict."""
        return self.record[key]

    def __iter__(self) -> Iterator[str]:
        """Iterate over the result dict's keys."""
        return iter(self.record)

    def __len__(self) -> int:
        """Number of keys in the result dict."""
        return len(self.record)

    # Conversions ---------------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        """The result dict, one key per output column (a copy)."""
        return dict(self.record)

    def to_frame(self) -> pd.DataFrame:
        """One-row DataFrame of :meth:`to_dict`."""
        return pd.DataFrame([self.record])

    def var(self, level: float = 0.99) -> float:
        """Arithmetic VaR (percent) at ``level`` (one of 0.50, 0.75, 0.95, 0.99)."""
        return self.record[f"VaR_{round(level * 100)}"]

    def log_var(self, level: float = 0.99) -> float:
        """Log VaR (percent) at ``level``."""
        return self.record[f"LogVaR_{round(level * 100)}"]

    def plot_distribution(
        self,
        *,
        title: str | None = None,
        width: int | None = None,
        height: int | None = None,
        **kwargs: Any,
    ) -> go.Figure:
        """See :func:`volatility_factor.plotting.var_distribution_plot`."""
        from volatility_factor.plotting import var_distribution_plot

        return var_distribution_plot(self, title=title, width=width, height=height, **kwargs)

    def __repr__(self) -> str:
        """Tickers, method, liquidation days and the 50th and 99th percentile VaR."""
        keys = ("Tickers", "Method", "NDays", "VaR_50", "VaR_99")
        body = ", ".join(f"{k}={self.record.get(k)!r}" for k in keys)
        return f"VaRResult({body})"


def to_long(results: pd.DataFrame | list[Mapping[str, Any]]) -> pd.DataFrame:
    """Melt wide results to one row per VaR quantile for CSV and Parquet.

    When present, log VaR is paired with arithmetic VaR at the same quantile.
    ``LogVaR_99`` is also kept as metadata for existing readers.
    """
    df = pd.DataFrame.from_records(results) if not isinstance(results, pd.DataFrame) else results
    if df.columns.empty:
        return pd.DataFrame(columns=BATCH_VAR_COLUMNS)
    df = df.copy()
    date_cols = [c for c in DATE_COLUMNS if c in df.columns]
    df[date_cols] = df[date_cols].replace("None", None).apply(pd.to_datetime)
    excluded = [*VAR_COLUMNS, *LOG_VAR_COLUMNS[:-1]]
    id_cols = [column for column in df.columns if column not in excluded]
    long = df.melt(id_vars=id_cols, value_vars=VAR_COLUMNS, var_name="VaRQ", value_name="VaR")
    long["VaRQ"] = long["VaRQ"].str[-2:] + "Q"
    if any(column in df.columns for column in LOG_VAR_COLUMNS):
        log_values = df.reindex(columns=LOG_VAR_COLUMNS).melt(value_name="LogVaR")
        long["LogVaR"] = log_values["LogVaR"]
    return long
