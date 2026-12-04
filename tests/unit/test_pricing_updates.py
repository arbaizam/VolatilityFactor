"""Tests for pricing snapshots, vendor imports and refreshes of the combined CSV."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from volatility_factor import (
    PricingData,
    get_data,
    prepare_pricing_update,
    pricing_gaps,
    save_results,
    update_pricing_data,
)
from volatility_factor.data import PRICE_COLUMNS


def test_latest_observations_uses_valid_prices_and_lists_each_source() -> None:
    """Report one row per ticker and source even when a series has no usable price."""
    data = PricingData.from_frame(pd.DataFrame([
        ("2025-01-02", "A", "ICE", "Original", 99.5),
        ("2025-01-03", "A", "ICE", "Renamed", None),
        ("2025-01-06", "A", "ICE", "Renamed", float("inf")),
        ("2025-01-07", "A", "ICE", "Renamed", 0.0),
        ("2025-01-06", "A", "JPM", "A", 108.5),
        ("2025-01-02", "B", "ICE", "Index B", None),
    ], columns=PRICE_COLUMNS))

    before = pd.Timestamp.today().normalize()
    report = data.latest_observations()
    assert report.columns.tolist() == ["CurrentDate", "Ticker", "Source", "Description", "LastObservation"]
    assert report["CurrentDate"].nunique() == 1
    assert report["CurrentDate"].iloc[0] in (before, pd.Timestamp.today().normalize())

    series = report.set_index(["Ticker", "Source"])
    assert len(series) == 3
    assert series.loc[("A", "ICE"), "LastObservation"] == pd.Timestamp("2025-01-02")
    assert series.loc[("A", "ICE"), "Description"] == "Renamed"
    assert series.loc[("A", "JPM"), "LastObservation"] == pd.Timestamp("2025-01-06")
    assert pd.isna(series.loc[("B", "ICE"), "LastObservation"])


def test_prepare_pricing_update_applies_vendor_and_calendar_rules(tmp_path: Path) -> None:
    """Read the two photographed layouts and preserve the pricing-calendar exceptions."""
    ice = tmp_path / "ice.xlsx"
    pd.DataFrame([
        ("2005-10-31", "CMOZ", "CMO", 98.0),
        ("2005-11-01", "CMOZ", "CMO", 99.0),
        ("2025-10-13 09:00", "CTWWPI", "CPI", 100.0),
        ("2025-10-13", "TEST", "Index", 101.0),
        ("2025-11-11", "CTCNPI", "CPI", 102.0),
        ("2025-11-11", "TEST", "Index", 103.0),
        ("2025-11-12", "TEST", "Index", "1,234.56"),
        ("2025-11-13", "TEST", "Index", None),
        (None, "TEST", "Index", 105.0),
        ("Vendor footer", None, None, None),
    ], columns=["Date", "Bond/Index", "Description", "Price"]).to_excel(ice, startrow=1, index=False)
    jpm = tmp_path / "jpm.csv"
    jpm.write_text("Date,Other,Jumbo2.0\n20251111,3,98.5\n,5,98.6\n20251112,4,99.5\n", encoding="utf-8")
    calendar = tmp_path / "holidays.csv"
    calendar.write_text(
        "Year,Holiday,Date\n2025,Columbus Day,2025-10-13\n2025,Veterans Day,2025-11-11\n",
        encoding="utf-8",
    )

    incoming = prepare_pricing_update(ice=ice, jpm=jpm, holidays=calendar)
    assert incoming.columns.tolist() == list(PRICE_COLUMNS)
    with pytest.raises(ValueError, match="single ICE path"):
        prepare_pricing_update(ice=[ice], jpm=jpm, holidays=calendar)
    with pytest.raises(FileNotFoundError):
        prepare_pricing_update(jpm=jpm, holidays=tmp_path / "missing.csv")
    actual = incoming.set_index(["Ticker", "Date"])
    assert len(actual) == 6 and actual.index.is_unique
    assert actual.loc[("CMOZ", pd.Timestamp("2005-11-01")), "Price"] == 99.0
    assert actual.loc[("CTWWPI", pd.Timestamp("2025-10-13")), "Price"] == 100.0
    assert actual.loc[("CTCNPI", pd.Timestamp("2025-11-11")), "Price"] == 102.0
    assert actual.loc[("TEST", pd.Timestamp("2025-11-12")), "Price"] == 1234.56
    assert pd.isna(actual.loc[("TEST", pd.Timestamp("2025-11-13")), "Price"])
    assert actual.loc[("Jumbo2.0", pd.Timestamp("2025-11-12"))].to_dict() == {
        "Source": "JPM", "Description": "Jumbo2.0", "Price": 99.5,
    }


def test_conflicting_vendor_rows_raise_before_merge(tmp_path: Path) -> None:
    """Conflicting dates and prices within a vendor export raise an error."""
    vendor = tmp_path / "vendor.csv"
    vendor.write_text("Date,Jumbo2.0\n2025-01-02,101\n2025-01-02,102\n", encoding="utf-8")
    calendar = tmp_path / "holidays.csv"
    calendar.write_text("Year,Holiday,Date\n2025,Christmas,2025-12-25\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Conflicting vendor rows"):
        prepare_pricing_update(jpm=vendor, holidays=calendar)


def test_update_pricing_data_preview_publish_and_override(tmp_path: Path) -> None:
    """Append new keys, apply explicit revisions and refresh cached reads after publication."""
    old = tmp_path / "pricing_data_combined.csv"
    original_price = 1.2345678901234567
    pd.DataFrame([
        ("2025-01-02", "Jumbo2.0", "JPM", "Jumbo2.0", 100.00),
        ("2025-01-03", "Jumbo2.0", "JPM", "Jumbo2.0", 101.00),
        ("2025-01-06", "Jumbo2.0", "JPM", "Jumbo2.0", None),
        ("2025-01-02", "001", "Bloomberg", "Other", original_price),
    ], columns=PRICE_COLUMNS).to_csv(old, index=False)
    vendor = tmp_path / "jpm.csv"
    vendor.write_text(
        "Date,Jumbo2.0\n2025-01-02,110\n2025-01-03,\n2025-01-06,113\n2025-01-07,114\n",
        encoding="utf-8",
    )
    original = old.read_bytes()
    cached = get_data(old)
    calendar = tmp_path / "holidays.csv"
    calendar.write_text("Year,Holiday,Date\n2025,Christmas,2025-12-25\n", encoding="utf-8")
    current = PricingData.from_csv(old, float_precision="round_trip", dtype={"Ticker": "string"})
    incoming = prepare_pricing_update(jpm=vendor, holidays=calendar)

    preview = update_pricing_data(current, incoming)
    expected = pd.Series([100.0, 101.0, float("nan"), 114.0], name="Price")
    pd.testing.assert_series_equal(preview.rows(["Jumbo2.0"])["Price"], expected)
    assert old.read_bytes() == original

    draft = tmp_path / "review" / old.name
    save_results(preview.frame, draft)
    assert old.read_bytes() == original
    assert len(PricingData.from_csv(draft)) == 5

    updated = update_pricing_data(current, incoming, override=True)
    save_results(updated.frame, old)
    saved = get_data(old)
    assert saved is not cached
    assert saved.rows(["Jumbo2.0"])["Price"].tolist() == [110.0, 101.0, 113.0, 114.0]
    stored = pd.read_csv(old, float_precision="round_trip", dtype={"Ticker": str})
    assert stored.loc[stored["Ticker"].eq("001"), "Price"].item() == original_price
    assert not stored.duplicated(["Date", "Ticker"]).any()

    repeated = update_pricing_data(updated, incoming, override=True)
    pd.testing.assert_frame_equal(repeated.frame, updated.frame)


def test_in_place_update_cleans_up_after_failed_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An interrupted CSV write leaves the old file available and a retry can succeed."""
    old = tmp_path / "pricing.csv"
    old.write_text(
        "Date,Ticker,Source,Description,Price\n2025-01-02,Jumbo2.0,JPM,Jumbo2.0,100\n",
        encoding="utf-8",
    )
    updated = PricingData.from_csv(old).frame.assign(Price=101.0)
    original = old.read_bytes()

    def fail_save(*args: Any, **kwargs: Any) -> None:
        """Fail while writing before the staged CSV can be published."""
        raise OSError("failed to save pricing data")

    with monkeypatch.context() as patch:
        patch.setattr(pd.DataFrame, "to_csv", fail_save)
        with pytest.raises(OSError, match="failed to save pricing data"):
            save_results(updated, old)

    assert old.read_bytes() == original
    save_results(updated, old)
    assert get_data(old).frame.iloc[0]["Price"] == 101.0


def test_pricing_gaps_use_the_first_new_valid_price_by_vendor_and_ticker() -> None:
    """Ignore overlaps, blank cells and new tickers; only a gap above three days is flagged."""
    current = PricingData.from_frame(pd.DataFrame([
        ("2025-01-02", "A", "ICE", "A", 100.0),
        ("2025-01-03", "A", "ICE", "A", None),
        ("2025-01-03", "B", "ICE", "B", 100.0),
        ("2025-01-03", "X", "JPM", "X", 100.0),
    ], columns=PRICE_COLUMNS))
    incoming = PricingData.from_frame(pd.DataFrame([
        ("2025-01-02", "A", "ICE", "A", 200.0),
        ("2025-01-04", "A", "ICE", "A", None),
        ("2025-01-06", "A", "ICE", "A", 103.0),
        ("2025-01-07", "A", "ICE", "A", 104.0),
        ("2025-01-06", "B", "ICE", "B", 103.0),
        ("2025-01-07", "C", "ICE", "C", 103.0),
        ("2025-01-10", "X", "JPM", "X", 103.0),
    ], columns=PRICE_COLUMNS)).frame
    proposed = update_pricing_data(current, incoming)
    gaps = pricing_gaps(current, proposed)
    assert gaps[["Source", "Ticker", "GapDays"]].values.tolist() == [["ICE", "A", 4], ["JPM", "X", 7]]
    assert gaps["FirstNewDate"].tolist() == [pd.Timestamp("2025-01-06"), pd.Timestamp("2025-01-10")]
    assert pricing_gaps(proposed, proposed).empty
