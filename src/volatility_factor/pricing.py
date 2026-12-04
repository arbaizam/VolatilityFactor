"""Prepare vendor pricing files and assemble updates to the combined pricing CSV."""

from __future__ import annotations

import os
from collections.abc import Mapping

import numpy as np
import pandas as pd

from volatility_factor._coverage import valid_observations
from volatility_factor._pricing_data import PRICE_COLUMNS, PricingData

_PricePath = str | os.PathLike
_PRICE_KEY = ["Date", "Ticker"]
_CPI_TICKERS = {"CTCNPI", "CTLCPI", "CTSYPI", "CTWWPI"}
_CPI_HOLIDAYS = {"Columbus Day", "Veterans Day"}
_LEGACY_CMO_TICKERS = {"CMOO", "CMOP", "CMOQ", "CMOS", "CMOZ"}
_LEGACY_CMO_END = pd.Timestamp("2005-11-01")


def prepare_pricing_update(
    *,
    holidays: _PricePath,
    ice: _PricePath | None = None,
    jpm: _PricePath | None = None,
) -> pd.DataFrame:
    """Read raw ICE workbooks and JPM CSVs into the five combined pricing columns.

    Parameters
    ----------
    holidays : str or path-like
        Required holiday CSV with Year, Holiday and Date columns.
    ice : str or path-like, optional
        One ICE Excel export. The header follows one title row.
    jpm : str or path-like, optional
        One JPM CSV export with Date and Jumbo2.0 columns.

    Returns
    -------
    pandas.DataFrame
        Daily vendor observations sorted by ticker and date. Empty price cells are retained
        for QA. Identical rows from overlapping exports are collapsed.

    Raises
    ------
    ValueError
        If no files are supplied, an export has an invalid observation or the
        files contain conflicting rows for a ticker and date.
    """
    calendar = _load_holidays(holidays)
    for path in (ice, jpm):
        if path is not None and not isinstance(path, (str, os.PathLike)):
            raise ValueError("Supply a single ICE path and a single JPM path")
    frames = [
        _normalize_vendor_rows(reader(path), path, calendar)
        for path, reader in ((ice, _read_ice), (jpm, _read_jpm))
        if path is not None
    ]
    if not frames:
        raise ValueError("Provide at least one ICE workbook or JPM CSV.")

    rows = pd.concat(frames, ignore_index=True).drop_duplicates()
    conflicts = rows.loc[rows.duplicated(_PRICE_KEY, keep=False), _PRICE_KEY].drop_duplicates()
    if not conflicts.empty:
        raise ValueError(
            "Conflicting vendor rows for the same date and ticker:\n"
            f"{conflicts.head(10).to_string(index=False)}"
        )
    return rows.sort_values(["Ticker", "Date"], ignore_index=True)


def update_pricing_data(
    current: PricingData, incoming: pd.DataFrame, *, override: bool = False
) -> PricingData:
    """Merge prepared vendor rows into pricing data in memory.

    The key is Date and Ticker. Existing rows win by default. With override enabled,
    an incoming observation with a price replaces the existing row for the same key.
    A blank vendor price cannot replace an existing row.
    """
    existing = current.frame
    missing_tickers = existing["Ticker"].astype("string").str.strip().fillna("").eq("")
    if existing["Date"].isna().any() or missing_tickers.any():
        raise ValueError(f"Combined pricing data has rows without a valid Date or Ticker: {current.source}")

    existing_keys = pd.MultiIndex.from_arrays([existing["Date"].dt.normalize(), existing["Ticker"]])
    incoming_keys = pd.MultiIndex.from_frame(incoming[_PRICE_KEY])
    take_incoming = ~incoming_keys.isin(existing_keys)
    if override:
        take_incoming |= incoming["Price"].notna().to_numpy()
        existing = existing.loc[~existing_keys.isin(incoming_keys[take_incoming])]

    combined = pd.concat([existing, incoming.loc[take_incoming]], ignore_index=True)
    return PricingData.from_frame(combined, source=current.source)


def pricing_gaps(current: PricingData, proposed: PricingData) -> pd.DataFrame:
    """Find vendor/ticker gaps greater than three calendar days at the start of new prices."""
    keys = ["Source", "Ticker"]
    existing = current.frame.loc[valid_observations(current.frame), keys + ["Date"]].copy()
    additions = proposed.frame.loc[valid_observations(proposed.frame), keys + ["Date"]].copy()
    existing["Date"] = existing["Date"].dt.normalize()
    additions["Date"] = additions["Date"].dt.normalize()
    last = existing.groupby(keys)["Date"].max().rename("LastSavedDate")
    candidates = additions.join(last, on=keys)
    first = (
        candidates.loc[candidates["Date"] > candidates["LastSavedDate"]]
        .groupby(keys + ["LastSavedDate"], as_index=False)["Date"].min()
        .rename(columns={"Date": "FirstNewDate"})
    )
    first["GapDays"] = (first["FirstNewDate"] - first["LastSavedDate"]).dt.days
    return first.loc[first["GapDays"] > 3].reset_index(drop=True)


def _vendor_columns(frame: pd.DataFrame, columns: list[str], path: _PricePath) -> pd.DataFrame:
    """Select the vendor columns and name the file if any are missing."""
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"{path} is missing vendor columns: {', '.join(missing)}")
    return frame[columns]


def _read_ice(path: _PricePath) -> pd.DataFrame:
    """Read the ICE export and remove footer notes."""
    columns = ["Date", "Bond/Index", "Description", "Price"]
    raw = pd.read_excel(path, skiprows=1, thousands=",", dtype={"Bond/Index": "string"})
    raw = _vendor_columns(raw, columns, path)
    return (
        raw.dropna(how="all", subset=columns[1:])
        .rename(columns={"Bond/Index": "Ticker"})
        .assign(Source="ICE")
    )


def _read_jpm(path: _PricePath) -> pd.DataFrame:
    """Read the Jumbo2.0 series from the JPM export."""
    raw = pd.read_csv(path, thousands=",", float_precision="round_trip", dtype={"Date": "string"})
    raw = _vendor_columns(raw, ["Date", "Jumbo2.0"], path)
    return raw.rename(columns={"Jumbo2.0": "Price"}).assign(
        Ticker="Jumbo2.0", Source="JPM", Description="Jumbo2.0"
    )


def _load_holidays(path: _PricePath) -> dict[pd.Timestamp, str]:
    """Read an explicit holiday CSV and validate its years, names and dates."""
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    if set(table) != {"Year", "Holiday", "Date"} or table.empty:
        raise ValueError(f"{path} must contain Year, Holiday and Date columns with at least one row.")
    dates = pd.to_datetime(table["Date"], format="%Y-%m-%d", errors="coerce")
    names = table["Holiday"].str.strip()
    if (dates.isna().any() or dates.duplicated().any() or names.eq("").any()
            or not dates.dt.strftime("%Y").eq(table["Year"]).all()
            or not dates.dt.strftime("%Y-%m-%d").eq(table["Date"]).all()):
        raise ValueError(f"{path} has an invalid or duplicate holiday date, name or year.")
    return dict(zip(dates, names, strict=True))


def _normalize_vendor_rows(
    frame: pd.DataFrame, path: _PricePath, calendar: Mapping[pd.Timestamp, str]
) -> pd.DataFrame:
    """Normalize daily observations and apply the holiday and CMO history rules."""
    rows = frame.loc[frame["Date"].notna(), list(PRICE_COLUMNS)].copy()
    for column in ("Ticker", "Source", "Description"):
        rows[column] = rows[column].astype("string").str.strip()

    try:
        rows["Date"] = pd.to_datetime(rows["Date"].astype("string"), format="mixed").dt.normalize()
        rows = PricingData.from_frame(rows).frame
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid vendor date or price in {path}: {exc}") from exc

    if rows["Date"].isna().any() or rows["Ticker"].fillna("").eq("").any():
        raise ValueError(f"Vendor export has rows without a valid Date or Ticker: {path}")

    holiday = rows["Date"].map(calendar)
    cpi_exception = rows["Ticker"].isin(_CPI_TICKERS) & holiday.isin(_CPI_HOLIDAYS)
    legacy_cmo = rows["Ticker"].isin(_LEGACY_CMO_TICKERS) & rows["Date"].lt(_LEGACY_CMO_END)
    rows = rows.loc[~((holiday.notna() & ~cpi_exception) | legacy_cmo)]

    price = rows["Price"]
    if (price.notna() & (~np.isfinite(price) | price.le(0))).any():
        raise ValueError(f"Vendor export has non-finite or non-positive prices: {path}")
    return rows
