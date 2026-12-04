"""Vendor-calendar and portfolio coverage diagnostics for pricing observations."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import Any

import numpy as np
import pandas as pd

COVERAGE_COLUMNS = [
    "Ticker", "Description", "Source", "FirstDate", "LastDate", "Observations",
    "ExpectedObservations", "MissingObservations", "CoveragePct", "LargestGapDays",
    "LargestGapStart", "LargestGapEnd", "GapsOverThreshold", "LongestStaleRun",
    "DuplicateDates", "InvalidDates", "MissingPrices", "NonFinitePrices", "NonPositivePrices",
    "MissingSources", "WeekendObservations",
    "StartsLate", "EndsEarly", "Status", "Issues",
]  # fmt: skip


def valid_observations(frame: pd.DataFrame) -> pd.Series:
    """Identify dated observations with finite, positive prices."""
    price = frame["Price"]
    return frame["Date"].notna() & np.isfinite(price) & price.gt(0)


def _longest_run(values: np.ndarray) -> int:
    """Length of the longest run of consecutive equal, non-missing values."""
    if len(values) == 0:
        return 0
    longest = current = 1
    for prev, cur in zip(values[:-1], values[1:], strict=True):
        current = current + 1 if (cur == prev and not np.isnan(cur)) else 1
        longest = max(longest, current)
    return longest


def _coverage_row(
    ticker: str,
    group: pd.DataFrame,
    calendars: dict[str, pd.DatetimeIndex],
    max_gap_days: int,
    stale_days: int,
) -> dict[str, Any]:
    """Build one :meth:`PricingData.coverage_report` row for one ticker's rows."""
    prices = group["Price"]
    dated = group["Date"].dropna()
    row = {
        "Ticker": ticker,
        "Description": group["Description"].iloc[0] if len(group) else None,
        "Source": group["Source"].iloc[0] if len(group) else None,
        "FirstDate": pd.NaT,
        "LastDate": pd.NaT,
        "Observations": 0,
        "ExpectedObservations": 0,
        "MissingObservations": 0,
        "CoveragePct": np.nan,
        "LargestGapDays": np.nan,
        "LargestGapStart": pd.NaT,
        "LargestGapEnd": pd.NaT,
        "GapsOverThreshold": 0,
        "LongestStaleRun": 0,
        "DuplicateDates": int(dated.duplicated().sum()),
        "InvalidDates": int(group["Date"].isna().sum()),
        "MissingPrices": int(prices.isna().sum()),
        "NonFinitePrices": int(np.isinf(prices).sum()),
        "NonPositivePrices": int((np.isfinite(prices) & prices.le(0)).sum()),
        "MissingSources": int(group["Source"].isna().sum()),
        "WeekendObservations": 0,
        "StartsLate": False,
        "EndsEarly": False,
    }
    issues = [
        f"{row[column]} {label}"
        for column, label in (
            ("DuplicateDates", "duplicate dates"),
            ("InvalidDates", "rows without a valid date"),
            ("MissingPrices", "rows without a price"),
            ("NonFinitePrices", "non-finite prices"),
            ("NonPositivePrices", "non-positive prices"),
            ("MissingSources", "rows without a source"),
        )
        if row[column]
    ]

    priced = group[valid_observations(group)]
    if priced.empty:
        issues.insert(0, "no valid observations in window")
        return dict(row, Status="Review", Issues="; ".join(issues))

    dates = pd.DatetimeIndex(priced["Date"].unique()).sort_values()
    first, last = dates[0], dates[-1]
    calendar = calendars.get(row["Source"], dates)
    expected = calendar[(calendar >= first) & (calendar <= last)]
    missing = len(expected.difference(dates))

    days = np.diff(dates.values).astype("timedelta64[D]").astype(int)
    if len(days):
        i = int(np.argmax(days))
        largest, gap_start, gap_end = int(days[i]), dates[i], dates[i + 1]
    else:
        largest, gap_start, gap_end = 0, pd.NaT, pd.NaT
    # Count long gaps only when the vendor priced other indices during them, so vendor-wide
    # holidays and outages don't flag every index.
    gaps_over = sum(missing > 0 for _, _, _, missing in _price_gaps(dates, calendar, max_gap_days))

    prices = priced.drop_duplicates("Date")["Price"].to_numpy(dtype=float)
    stale = _longest_run(prices)
    weekend = int((dates.dayofweek >= 5).sum())
    starts_late = bool(len(calendar) and first > calendar[0])
    ends_early = bool(len(calendar) and last < calendar[-1])

    if missing:
        issues.append(f"{missing} missing vendor dates")
    if gaps_over:
        issues.append(f"{gaps_over} gaps over {max_gap_days} days with vendor prices "
                      f"(largest gap {largest} days)")
    if stale >= stale_days:
        issues.append(f"{stale} consecutive unchanged prices")
    if ends_early:
        issues.append(f"ends {last:%Y-%m-%d}, vendor data runs to {calendar[-1]:%Y-%m-%d}")

    coverage = (len(expected) - missing) / len(expected) * 100 if len(expected) else np.nan
    row.update({
        "FirstDate": first,
        "LastDate": last,
        "Observations": len(dates),
        "ExpectedObservations": len(expected),
        "MissingObservations": missing,
        "CoveragePct": round(coverage, 2),
        "LargestGapDays": largest,
        "LargestGapStart": gap_start,
        "LargestGapEnd": gap_end,
        "GapsOverThreshold": gaps_over,
        "LongestStaleRun": stale,
        "WeekendObservations": weekend,
        "StartsLate": starts_late,
        "EndsEarly": ends_early,
    })
    return dict(row, Status="Review" if issues else "OK", Issues="; ".join(issues))


def _vendor_calendars(
    window: pd.DataFrame, min_vendor_share: float = 0.5
) -> dict[str, pd.DatetimeIndex]:
    """Expected pricing dates per vendor (``Source``) within ``window``.

    A date is expected for a vendor when at least ``min_vendor_share`` of that vendor's
    indices that are live on the date (between their first and last price) are priced on
    it. This ignores dates only a few indices are priced on, such as weekend month-end
    marks.
    """
    calendars = {}
    for source, group in window.groupby("Source"):
        priced = group.drop_duplicates(["Ticker", "Date"]).groupby("Date")["Ticker"].size()
        spans = group.groupby("Ticker")["Date"].agg(["min", "max"])
        dates = priced.index.values
        started = np.searchsorted(np.sort(spans["min"].values), dates, side="right")
        ended = np.searchsorted(np.sort(spans["max"].values), dates, side="left")
        live = np.maximum(started - ended, 1)
        keep = priced.values >= min_vendor_share * live
        calendars[source] = pd.DatetimeIndex(dates[keep])
    return calendars


def _price_gaps(
    dates: pd.DatetimeIndex, calendar: pd.DatetimeIndex, min_days: int
) -> Iterator[tuple[int, pd.Timestamp, pd.Timestamp, int]]:
    """Yield calendar gaps and the number of expected vendor dates in each."""
    days = np.diff(dates.values).astype("timedelta64[D]").astype(int)
    for i in np.flatnonzero(days > min_days):
        before, after = dates[i], dates[i + 1]
        missing = int(((calendar > before) & (calendar < after)).sum())
        yield int(days[i]), before, after, missing


def coverage_report(
    window: pd.DataFrame, tickers: Sequence[str], max_gap_days: int, stale_days: int,
    min_vendor_share: float,
) -> pd.DataFrame:
    """Return coverage diagnostics for the requested tickers in a price window."""
    calendars = _vendor_calendars(window[valid_observations(window)], min_vendor_share)
    rows = []
    for ticker in tickers:
        group = window[window["Ticker"] == ticker].sort_values("Date")
        rows.append(_coverage_row(ticker, group, calendars, max_gap_days, stale_days))
    return pd.DataFrame(rows, columns=COVERAGE_COLUMNS)


def gaps(window: pd.DataFrame, ticker: str, min_days: int, min_vendor_share: float) -> pd.DataFrame:
    """Return the gaps between consecutive valid observations for a ticker."""
    group = window[window["Ticker"] == ticker]
    dates = pd.DatetimeIndex(np.sort(group["Date"].unique()))
    columns = ["LastPriceDate", "NextPriceDate", "CalendarDays", "MissingVendorDates"]
    if len(dates) < 2:
        return pd.DataFrame(columns=columns)
    calendar = _vendor_calendars(window, min_vendor_share).get(
        group["Source"].iloc[0], dates
    )
    rows = [(before, after, days, missing) for days, before, after, missing
            in _price_gaps(dates, calendar, min_days)]
    return pd.DataFrame(rows, columns=columns)


def observation_counts(
    window: pd.DataFrame, tickers: Sequence[str], freq: str, normalize: bool
) -> pd.DataFrame:
    """Count valid observations, optionally relative to their vendor calendars."""
    subset = window[window["Ticker"].isin(tickers)].drop_duplicates(["Ticker", "Date"])
    periods = pd.Series(1, index=pd.DatetimeIndex(window["Date"].unique())).resample(freq).sum()
    counts = (
        subset.groupby(["Ticker", pd.Grouper(key="Date", freq=freq)]).size()
        .unstack("Ticker").reindex(index=periods.index, columns=tickers).fillna(0).astype(int)
    )
    counts.index.name = "Date"
    if not normalize:
        return counts

    calendars = _vendor_calendars(window)
    source_of = subset.groupby("Ticker")["Source"].first()
    first_of = subset.groupby("Ticker")["Date"].min()
    coverage = pd.DataFrame(np.nan, index=counts.index, columns=tickers)
    for ticker in tickers:
        calendar = calendars.get(source_of.get(ticker))
        if calendar is None:
            continue
        # Start at each index's first valid observation.
        calendar = calendar[calendar >= first_of[ticker]]
        expected = pd.Series(1, index=calendar).resample(freq).sum().reindex(counts.index)
        # Count only vendor pricing dates, so off-calendar prints can't push coverage
        # above 100%.
        own = subset.loc[subset["Ticker"] == ticker, "Date"]
        on_calendar = own[own.isin(calendar)]
        observed = pd.Series(1, index=pd.DatetimeIndex(on_calendar)).resample(freq).sum()
        share = observed.reindex(counts.index).fillna(0) / expected
        # Period labels are period ends, so the period holding the first price qualifies.
        coverage[ticker] = share.where(counts.index >= first_of[ticker])
    return coverage


def portfolio_coverage(
    report: pd.DataFrame, window: pd.DataFrame, tickers: Sequence[str]
) -> pd.DataFrame:
    """Add constituent alignment diagnostics to a ticker coverage report."""
    rows = window.loc[window["Ticker"].isin(tickers) & window["Date"].notna()]
    present = (
        rows.assign(Priced=valid_observations(rows))
        .groupby(["Date", "Ticker"])["Priced"].any().unstack(fill_value=False)
        .reindex(columns=tickers, fill_value=False)
    )
    aligned = present.all(axis=1)
    has_returns = bool((aligned & aligned.shift(fill_value=False)).any())

    spans = rows.loc[valid_observations(rows)].groupby("Ticker")["Date"].agg(["min", "max"])
    report["MissingVsPortfolio"] = 0
    if len(spans) == len(tickers):
        first, last = spans["min"].max(), spans["max"].min()
        overlap = present.loc[first:last]
        missing = (~overlap.loc[overlap.any(axis=1)]).sum()
        report["MissingVsPortfolio"] = report["Ticker"].map(missing)

    for i, missing in report["MissingVsPortfolio"].items():
        issues = [report.at[i, "Issues"]]
        if missing:
            issues.append(f"{missing} dates priced by other constituents only")
        if not has_returns:
            issues.append("insufficient aligned prices for portfolio returns")
        report.at[i, "Issues"] = "; ".join(filter(None, issues))
        if report.at[i, "Issues"]:
            report.at[i, "Status"] = "Review"
    return report
