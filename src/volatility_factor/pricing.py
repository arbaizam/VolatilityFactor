"""Prepare vendor pricing files and assemble updates to the combined pricing CSV."""

from __future__ import annotations

import os
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import yaml

from volatility_factor._pricing_data import PRICE_COLUMNS, PricingData

_PricePath = str | os.PathLike
_PriceFiles = _PricePath | Sequence[_PricePath]
_Holidays = Mapping[str | date, str] | _PricePath
_PRICE_KEY = ["Date", "Ticker"]
_CPI_TICKERS = {"CTCNPI", "CTLCPI", "CTSYPI", "CTWWPI"}
_CPI_HOLIDAYS = {"Columbus Day", "Veterans Day"}
_LEGACY_CMO_TICKERS = {"CMOO", "CMOP", "CMOQ", "CMOS", "CMOZ"}
_LEGACY_CMO_END = pd.Timestamp("2005-11-01")


def prepare_pricing_update(
    *,
    ice: _PriceFiles | None = None,
    jpm: _PriceFiles | None = None,
    holidays: _Holidays | None = None,
) -> pd.DataFrame:
    """Read raw ICE workbooks and JPM CSVs into the five combined pricing columns.

    Parameters
    ----------
    ice : path or sequence of paths | None
        An ICE Excel export or a sequence of exports. The header follows one title row.
    jpm : path or sequence of paths | None
        A JPM CSV export or a sequence of exports with Date and Jumbo2.0 columns.
    holidays : mapping or path | None
        A date-to-name mapping or a YAML file with a top-level holidays mapping.
        Pass the pricing calendar to remove holiday rows, with the two CPI exceptions.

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
    frames = [
        _normalize_vendor_rows(reader(path), path, calendar)
        for files, reader in ((ice, _read_ice), (jpm, _read_jpm))
        for path in _paths(files)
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
    csv_file: _PricePath,
    *,
    ice: _PriceFiles | None = None,
    jpm: _PriceFiles | None = None,
    holidays: _Holidays | None = None,
    override: bool = False,
    output_file: _PricePath | None = None,
) -> PricingData:
    """Merge raw vendor files with an existing combined pricing CSV.

    The key is Date and Ticker. Existing rows win by default. With override enabled,
    an incoming observation with a price replaces the existing row for the same key.
    A blank vendor price cannot replace an existing row.

    Parameters
    ----------
    csv_file : str or path-like
        Existing combined pricing CSV.
    ice : path or sequence of paths | None
        ICE Excel export paths, as accepted by :func:`prepare_pricing_update`.
    jpm : path or sequence of paths | None
        JPM CSV export paths, as accepted by :func:`prepare_pricing_update`.
    holidays : mapping or path | None
        Holiday mapping or pricing calendar YAML.
    override : bool
        Apply incoming historical revisions.
    output_file : str or path-like | None
        Where to write the complete CSV. Pass csv_file here for an in-place
        refresh. Omit this argument to assemble the data in memory for review.

    Returns
    -------
    PricingData
        The combined pricing data, ready for observation QA or modeling.
    """
    incoming = prepare_pricing_update(ice=ice, jpm=jpm, holidays=holidays)
    source = Path(csv_file).resolve()
    target = Path(output_file).resolve() if output_file is not None else None
    text_columns = {column: "string" for column in ("Ticker", "Source", "Description")}

    with _lock_in_place_update(source, target):
        existing = PricingData.from_csv(
            source, float_precision="round_trip", dtype={"Price": np.float64, **text_columns}
        ).frame
        if existing["Date"].isna().any() or existing["Ticker"].str.strip().fillna("").eq("").any():
            raise ValueError(f"Combined pricing CSV has rows without a valid Date or Ticker: {source}")

        existing_keys = pd.MultiIndex.from_arrays([existing["Date"].dt.normalize(), existing["Ticker"]])
        incoming_keys = pd.MultiIndex.from_frame(incoming[_PRICE_KEY])
        take_incoming = ~incoming_keys.isin(existing_keys)
        if override:
            take_incoming |= incoming["Price"].notna().to_numpy()
            existing = existing.loc[~existing_keys.isin(incoming_keys[take_incoming])]

        combined = pd.concat([existing, incoming.loc[take_incoming]], ignore_index=True)
        pricing = PricingData.from_frame(combined, source=str(target or source))
        if target is not None:
            target.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=target.parent) as directory:
                staged = Path(directory) / target.name
                pricing.frame.to_csv(staged, index=False)
                staged.replace(target)
    return pricing


def _paths(files: _PriceFiles | None) -> Sequence[_PricePath]:
    """Treat one path and a sequence of paths the same way."""
    if files is None:
        return ()
    return (files,) if isinstance(files, (str, os.PathLike)) else files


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


def _load_holidays(holidays: _Holidays | None) -> dict[pd.Timestamp, str]:
    """Read named holiday dates from the supplied mapping or YAML section."""
    if holidays is None:
        return {}
    if isinstance(holidays, (str, os.PathLike)):
        with Path(holidays).open(encoding="utf-8") as handle:
            config = yaml.safe_load(handle)
        if not isinstance(config, Mapping) or not isinstance(config.get("holidays"), Mapping):
            raise ValueError(f"Expected a holidays date-to-name mapping in {holidays}.")
        holidays = config["holidays"]

    calendar = {}
    for day, name in holidays.items():
        parsed = pd.Timestamp(day)
        if pd.isna(parsed) or not isinstance(name, str) or not name.strip():
            raise ValueError(f"Invalid holiday date or name: {day!r} = {name!r}")
        calendar[parsed.normalize()] = name.strip()
    return calendar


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


@contextmanager
def _lock_in_place_update(source: Path, target: Path | None) -> Iterator[None]:
    """Prevent concurrent in-place refreshes from overwriting one another."""
    if source != target:
        yield
        return

    lock = source.with_name(f".{source.name}.lock")
    try:
        lock.touch(exist_ok=False)
    except FileExistsError as exc:
        raise RuntimeError(f"Another pricing update holds {lock}.") from exc
    try:
        yield
    finally:
        lock.unlink()
