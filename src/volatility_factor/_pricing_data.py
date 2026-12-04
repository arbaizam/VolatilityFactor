"""Long-format pricing data and default source resolution.

Pricing data is never read at import time. Every model takes an optional ``data=``
argument (a :class:`PricingData`, a path to a CSV/parquet file, or a DataFrame). When it
is omitted, the active data is resolved lazily, in order:

1. :func:`set_data` / :func:`use_data`
2. the ``VOLFACTOR_DATA`` environment variable
3. ``data_settings.pricing_data`` in the active config file

Files loaded by path are cached and refreshed when the file changes.
"""

from __future__ import annotations

import os
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Any, Union

import numpy as np
import pandas as pd

from volatility_factor import _coverage
from volatility_factor.config import ConfigLike, get_config

if TYPE_CHECKING:
    import plotly.graph_objects as go

DATA_ENV_VAR = "VOLFACTOR_DATA"
PRICE_COLUMNS = ("Date", "Ticker", "Source", "Description", "Price")

DataLike = Union["PricingData", str, os.PathLike[str], pd.DataFrame]  # noqa: UP007 (forward ref)


class PricingData:
    """Long-format index prices: ``Date, Ticker, Source, Description, Price``.

    Build one with :meth:`from_csv`, :meth:`from_parquet` or :meth:`from_frame`.
    Rows are sorted by ``Ticker, Date``.
    """

    def __init__(self, frame: pd.DataFrame, *, source: str | None = None) -> None:
        """Wrap an already-normalised price DataFrame.

        Use the ``from_*`` constructors for files and raw frames.

        Parameters
        ----------
        frame : pandas.DataFrame
            rows with ``Date, Ticker, Source, Description, Price``.
        source : str | None
            where the data came from (shown in messages).

        Raises
        ------
        ValueError
            if a required column is missing.
        """
        missing = [c for c in PRICE_COLUMNS if c not in frame.columns]
        if missing:
            raise ValueError(f"Pricing data is missing required columns: {missing}")
        self._frame = frame
        self.source = source

    # ------------------------------------------------------------- constructors
    @classmethod
    def from_csv(cls, path: str | os.PathLike, **read_csv_kwargs: Any) -> PricingData:
        """Read the standard pricing CSV (prices may contain thousands separators)."""
        kwargs = {
            "parse_dates": ["Date"],
            "dtype": {"Price": np.float64},
            "thousands": ",",
            **read_csv_kwargs,
        }
        return cls.from_frame(pd.read_csv(path, **kwargs), source=str(path))

    @classmethod
    def from_parquet(cls, path: str | os.PathLike) -> PricingData:
        """Read a parquet file with the standard pricing columns."""
        return cls.from_frame(pd.read_parquet(path), source=str(path))

    @classmethod
    def from_frame(cls, frame: pd.DataFrame, *, source: str | None = "DataFrame") -> PricingData:
        """Normalise an in-memory DataFrame (dates parsed, prices as float64)."""
        df = frame.copy()
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
        if df["Price"].dtype == object:
            df["Price"] = df["Price"].astype("string").str.replace(",", "", regex=False)
        df["Price"] = df["Price"].astype(np.float64)
        return cls(df.sort_values(by=["Ticker", "Date"]), source=source)

    @classmethod
    def load(cls, path: str | os.PathLike) -> PricingData:
        """Load by file extension (``.csv`` or ``.parquet``)."""
        suffix = Path(path).suffix.lower()
        if suffix == ".parquet":
            return cls.from_parquet(path)
        if suffix in {".csv", ".txt"}:
            return cls.from_csv(path)
        raise ValueError(f"Unsupported pricing data file type: {path}")

    # ------------------------------------------------------------------ access
    @property
    def frame(self) -> pd.DataFrame:
        """The underlying DataFrame (treat as read-only)."""
        return self._frame

    @cached_property
    def tickers(self) -> list[str]:
        """Sorted list of tickers in the data."""
        return sorted(self._frame["Ticker"].unique())

    def rows(self, tickers: Sequence[str]) -> pd.DataFrame:
        """Rows for ``tickers`` (a copy with a fresh RangeIndex)."""
        missing = [t for t in tickers if t not in set(self.tickers)]
        if missing:
            raise KeyError(f"Tickers not found in pricing data ({self.source}): {missing}")
        return self._frame[self._frame["Ticker"].isin(tickers)].copy().reset_index(drop=True)

    def filter(
        self,
        tickers: Sequence[str] | None = None,
        start: str | None = None,
        end: str | None = None,
    ) -> PricingData:
        """Return a new :class:`PricingData` restricted to tickers and/or dates."""
        df = self._frame
        if tickers is not None:
            df = df[df["Ticker"].isin(list(tickers))]
        if start is not None:
            df = df[df["Date"] >= pd.Timestamp(start)]
        if end is not None:
            df = df[df["Date"] <= pd.Timestamp(end)]
        return PricingData(df, source=self.source)

    def date_range(self, ticker: str | None = None) -> tuple[pd.Timestamp, pd.Timestamp]:
        """First and last date, for one ticker or for the whole data set.

        Parameters
        ----------
        ticker : str | None
            ticker to restrict to; ``None`` for all rows.

        Returns
        -------
        tuple[pandas.Timestamp, pandas.Timestamp]
            ``(first_date, last_date)``.
        """
        df = self._frame if ticker is None else self._frame[self._frame["Ticker"] == ticker]
        return df["Date"].min(), df["Date"].max()

    def latest_observations(self) -> pd.DataFrame:
        """Report the last valid pricing date for each ticker and source.

        The report includes today's date, the latest available description and a blank
        observation date for series with no dated, finite, positive price.
        """
        frame = self._frame.assign(
            LastObservation=self._frame["Date"].where(_coverage.valid_observations(self._frame)).dt.normalize()
        )
        report = (
            frame.sort_values("Date", kind="stable", na_position="first")
            .groupby(["Ticker", "Source"], as_index=False, dropna=False, observed=True)
            .agg(Description=("Description", "last"), LastObservation=("LastObservation", "max"))
        )
        report.insert(0, "CurrentDate", pd.Timestamp.today().normalize())
        return report

    # --------------------------------------------------------- observation QA
    def _window(
        self, start: str | None, end: str | None, priced_only: bool = False
    ) -> pd.DataFrame:
        """Rows between ``start`` and ``end`` (inclusive; ``None`` means open-ended).

        Parameters
        ----------
        start, end : str | None
            date bounds (``YYYY-MM-DD``).
        priced_only : bool
            keep only dated observations with finite, positive prices.
            Otherwise, undated rows are kept for reporting.
        """
        df = self._frame
        if priced_only:
            df = df[_coverage.valid_observations(df)]
        if start is not None:
            df = df[df["Date"].isna() | df["Date"].ge(pd.Timestamp(start))]
        if end is not None:
            df = df[df["Date"].isna() | df["Date"].le(pd.Timestamp(end))]
        return df

    def _resolve_tickers(self, tickers: str | Sequence[str] | None) -> list[str]:
        """Normalise a ticker argument and check every ticker exists."""
        if tickers is None:
            return list(self.tickers)
        tickers = [tickers] if isinstance(tickers, str) else list(tickers)
        missing = [t for t in tickers if t not in set(self.tickers)]
        if missing:
            raise KeyError(f"Tickers not found in pricing data ({self.source}): {missing}")
        return tickers

    def coverage_report(
        self,
        tickers: str | Sequence[str] | None = None,
        start: str | None = None,
        end: str | None = None,
        max_gap_days: int = 5,
        stale_days: int = 5,
        min_vendor_share: float = 0.5,
    ) -> pd.DataFrame:
        """Summarise price observations by index to spot incomplete pricing.

        An index's *expected* dates are its vendor's (``Source``) pricing dates between the
        index's own first and last observation. A vendor pricing date is one on which at
        least ``min_vendor_share`` of that vendor's live indices are priced, so vendor
        holidays and sporadic dates (e.g. weekend month-end marks) are not counted as missing.

        Parameters
        ----------
        tickers : str | Sequence[str] | None
            tickers to report on; ``None`` for every ticker in the data.
        start, end : str | None
            restrict the check to this date window (``YYYY-MM-DD``).
        max_gap_days : int
            calendar days between consecutive observations above which a gap
            is flagged.
        stale_days : int
            number of consecutive observations with an unchanged price at or
            above which the run is flagged as stale.
        min_vendor_share : float
            share of a vendor's live indices that must be priced on a
            date for it to count as an expected date.

        Returns
        -------
        pandas.DataFrame
            One row per ticker with ``Ticker, Description, Source, FirstDate, LastDate,
            Observations, ExpectedObservations, MissingObservations, CoveragePct,
            LargestGapDays, LargestGapStart, LargestGapEnd, GapsOverThreshold,
            LongestStaleRun, DuplicateDates, InvalidDates, MissingPrices, NonFinitePrices,
            NonPositivePrices, MissingSources,
            WeekendObservations, StartsLate, EndsEarly, Status, Issues``.

            ``Status`` is ``"Review"`` when any issue is found: missing vendor dates, gaps
            longer than ``max_gap_days`` that span vendor pricing dates, stale runs,
            duplicate or invalid dates, missing sources, missing or invalid prices, or prices
            ending before the vendor's last pricing date. ``LargestGapDays``, ``WeekendObservations`` and
            ``StartsLate`` (usually the index's inception) are informational.

        Examples
        --------
        >>> vf.get_data().coverage_report(start="2016-01-01").query("Status == 'Review'")
        """
        window = self._window(start, end)
        return _coverage.coverage_report(
            window, self._resolve_tickers(tickers), max_gap_days, stale_days, min_vendor_share
        )

    def gaps(
        self,
        ticker: str,
        min_days: int = 5,
        start: str | None = None,
        end: str | None = None,
        min_vendor_share: float = 0.5,
    ) -> pd.DataFrame:
        """Every gap between consecutive observations of one index longer than ``min_days``.

        Parameters
        ----------
        ticker : str
            the index to inspect.
        min_days : int
            minimum gap, in calendar days, to report.
        start, end : str | None
            restrict to this date window (``YYYY-MM-DD``).
        min_vendor_share : float
            see :meth:`coverage_report`.

        Returns
        -------
        pandas.DataFrame
            One row per gap: ``LastPriceDate`` (before the gap), ``NextPriceDate``,
            ``CalendarDays`` and ``MissingVendorDates`` (dates the vendor priced other indices
            but not this one).
        """
        self._resolve_tickers(ticker)
        window = self._window(start, end, priced_only=True)
        return _coverage.gaps(window, ticker, min_days, min_vendor_share)

    def observation_counts(
        self,
        freq: str = "ME",
        tickers: str | Sequence[str] | None = None,
        start: str | None = None,
        end: str | None = None,
        normalize: bool = False,
    ) -> pd.DataFrame:
        """Priced observations per index per period (rows = period end, columns = tickers).

        Parameters
        ----------
        freq : str
            pandas period frequency, e.g. ``"ME"`` (month), ``"QE"`` (quarter) or
            ``"YE"`` (year).
        tickers : str | Sequence[str] | None
            tickers to include; ``None`` for all.
        start, end : str | None
            restrict to this date window (``YYYY-MM-DD``).
        normalize : bool
            return coverage (observations / vendor dates in the period) instead
            of counts. Periods without a vendor calendar and periods before an
            index's first observation are ``NaN``.

        Returns
        -------
        pandas.DataFrame
            DataFrame of counts (or coverage fractions).
        """
        tickers = self._resolve_tickers(tickers)
        window = self._window(start, end, priced_only=True)
        return _coverage.observation_counts(window, tickers, freq, normalize)

    def plot_observation_counts(
        self,
        *,
        title: str | None = None,
        width: int | None = None,
        height: int | None = None,
        **kwargs: Any,
    ) -> go.Figure:
        """See :func:`volatility_factor.plotting.observation_heatmap`."""
        from volatility_factor.plotting import observation_heatmap

        return observation_heatmap(self, title=title, width=width, height=height, **kwargs)

    def __len__(self) -> int:
        """Number of price rows."""
        return len(self._frame)

    def __repr__(self) -> str:
        """Short summary: row count, ticker count and source."""
        return f"PricingData(rows={len(self)}, tickers={len(self.tickers)}, source={self.source!r})"


# --------------------------------------------------------------------------- #
# Active (default) pricing data
# --------------------------------------------------------------------------- #
_active_data: PricingData | None = None
_path_cache: dict[Path, tuple[tuple[int, int, int], PricingData]] = {}


def _load_cached(path: str | os.PathLike) -> PricingData:
    """Reuse a pricing file while its identity, size and modified time match."""
    key = Path(path).resolve()
    stat = key.stat()
    revision = (stat.st_ino, stat.st_size, stat.st_mtime_ns)
    cached = _path_cache.get(key)
    if cached is None or cached[0] != revision:
        cached = (revision, PricingData.load(key))
        _path_cache[key] = cached
    return cached[1]


def _coerce_data(data: DataLike) -> PricingData:
    """Turn a :class:`PricingData`, DataFrame or path into :class:`PricingData`."""
    if isinstance(data, PricingData):
        return data
    if isinstance(data, pd.DataFrame):
        return PricingData.from_frame(data)
    return _load_cached(data)


def get_data(data: DataLike | None = None, config: ConfigLike | None = None) -> PricingData:
    """Resolve pricing data (see the module docstring for the lookup order)."""
    if data is not None:
        return _coerce_data(data)
    if _active_data is not None:
        return _active_data
    env = os.environ.get(DATA_ENV_VAR)
    if env:
        return _load_cached(env)
    try:
        cfg = get_config(config)
    except FileNotFoundError:
        cfg = None
    if cfg is not None and cfg.pricing_data_path is not None:
        return _load_cached(cfg.pricing_data_path)
    raise FileNotFoundError(
        "No pricing data available. Pass data=..., call set_data(...), set "
        f"${DATA_ENV_VAR}, or add data_settings.pricing_data to the config file."
    )


def set_data(data: DataLike | None) -> PricingData | None:
    """Set the active default pricing data (``None`` resets to automatic lookup)."""
    global _active_data
    _active_data = None if data is None else _coerce_data(data)
    return _active_data


@contextmanager
def use_data(data: DataLike) -> Iterator[PricingData]:
    """Temporarily make ``data`` the active default pricing data."""
    global _active_data
    previous = _active_data
    _active_data = _coerce_data(data)
    try:
        yield _active_data
    finally:
        _active_data = previous
