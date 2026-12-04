"""Pricing inputs and portfolio construction."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from volatility_factor import Factor, GarchSim, PricingData, VarData, get_data

FIXTURE_CSV = Path(__file__).parent / "fixtures" / "pricing_sample.csv"
SAMPLE = ("2016-01-01", "2024-12-31")


def test_prices_follow_file_replacement(pricing: PricingData, tmp_path: Path) -> None:
    """A replaced price file supplies the new series."""
    file = tmp_path / "prices.csv"
    pricing.filter(tickers=["CMOS"]).frame.to_csv(file, index=False)
    first = get_data(file)
    assert first.tickers == ["CMOS"]
    file.unlink()
    pricing.filter(tickers=["M0A0"]).frame.to_csv(file, index=False)
    assert get_data(file).tickers == ["M0A0"]

def test_data_argument_forms(pricing: PricingData) -> None:
    """A DataFrame, a path and a PricingData give the same prices."""
    frame = pricing.filter(tickers=["M0A0"]).frame
    a = VarData("M0A0", data=frame).price_matrix
    b = VarData("M0A0", data=FIXTURE_CSV).price_matrix
    c = VarData("M0A0", data=pricing).price_matrix
    pd.testing.assert_frame_equal(a, c)
    pd.testing.assert_frame_equal(b, c)

def test_missing_ticker_message(pricing: PricingData) -> None:
    """An unknown ticker raises a KeyError naming it."""
    with pytest.raises(KeyError, match="NOPE"):
        _ = VarData("NOPE", data=pricing).price_matrix

def test_from_frame_handles_text_prices() -> None:
    """Text prices with thousands separators are parsed."""
    df = pd.DataFrame({
        "Date": ["2024-01-02", "2024-01-03"], "Ticker": ["X", "X"], "Source": "s",
        "Description": "d", "Price": ["1,000.5", "1,001.5"],
    })
    pdata = PricingData.from_frame(df)
    assert pdata.frame["Price"].tolist() == [1000.5, 1001.5]
    assert pdata.frame["Date"].dtype.kind == "M"

def test_weights_rules(pricing: PricingData) -> None:
    """Weight defaults and validation errors."""
    assert VarData("M0A0", data=pricing).weights.tolist() == 1
    assert VarData("M0A0", weights=2, data=pricing).weights.tolist() == 1  # ignored for one ticker
    assert VarData(["G6P0", "G9P0"], data=pricing).weights.tolist() == [0.5, 0.5]
    assert VarData(["G1P0", "G2P0", "CMOS"], [0.7, 0.2, 0.1], data=pricing).weights.sum() == pytest.approx(1)
    with pytest.raises(ValueError, match="add to one"):
        VarData(["G6P0", "G9P0"], [1, 2], data=pricing)
    with pytest.raises(ValueError, match="Expected 2 weights"):
        VarData(["G6P0", "G9P0"], [1.0], data=pricing)
    with pytest.raises(ValueError, match="Valid types"):
        VarData({"G6P0"}, data=pricing)

def test_from_id_and_descriptions(pricing: PricingData, factors: dict[str, Factor]) -> None:
    """from_id sets tickers, weights and id; descriptions are formatted."""
    v = VarData.from_id("three_way", factors=factors, data=pricing)
    assert v.tickers == ["G1P0", "G2P0", "CMOS"]
    assert v.weight_description == "0.5;0.3;0.2"
    assert v.volatility_factor_id == "three_way"
    assert VarData.from_id("agy_cmo", factors=factors, data=pricing).weight_description == "1"

def test_configured_description_labels_only_the_identified_factor(pricing: PricingData) -> None:
    """Use configured labels for explicit IDs and vendor labels for raw ticker selections."""
    factors = {
        "agency": Factor(("G1P0", "CMOS"), (10,), (0.7, 0.3), "Agency Bond and CMO Portfolio"),
        "cmo": Factor(("CMOS",), (10,)),
    }
    portfolio = VarData.from_id("agency", data=pricing, factors=factors)
    assert portfolio.volatility_factor_id == "agency"
    assert portfolio.tickers == ["G1P0", "CMOS"] and portfolio.weights.tolist() == [0.7, 0.3]
    assert portfolio.description == "Agency Bond and CMO Portfolio (G1P0;CMOS)"
    assert "Agency Bond and CMO Portfolio" in portfolio.plot_price().layout.title.text
    cmo = VarData.from_id("cmo", data=pricing, factors=factors)
    assert cmo.description == "ICE BofA US Agency CMO Index (CMOS)"
    raw = VarData(portfolio.tickers, portfolio.weights.tolist(), data=pricing)
    assert raw.volatility_factor_id is None
    assert "Agency Bond and CMO Portfolio" not in raw.description
    garch = GarchSim.from_id(
        "agency", data=pricing, factors=factors,
        sample_start=SAMPLE[0], sample_end=SAMPLE[1],
    )
    assert isinstance(garch, GarchSim) and garch.tickers == portfolio.tickers

def test_configured_factor_lookup_uses_ids(pricing: PricingData) -> None:
    """Identical labels and tickers can belong to distinct factor IDs."""
    factor = Factor(("G1P0",), (10,), description="Agency")
    factors = {"first": factor, "second": factor}
    assert VarData.from_id("first", data=pricing, factors=factors).volatility_factor_id == "first"
    assert VarData.from_id("second", data=pricing, factors=factors).volatility_factor_id == "second"
    with pytest.raises(KeyError, match="Known ids: first, second"):
        VarData.from_id("Agency", data=pricing, factors=factors)

def test_changes_portfolio_tickers_and_uses_equal_weights(pricing: PricingData) -> None:
    """Replacing the constituents selects their prices and uses equal weights."""
    portfolio = VarData("M0A0", data=pricing)
    assert list(portfolio.price_matrix) == ["M0A0"]
    portfolio.tickers = ["CMOS", "G1P0"]
    prices = portfolio.price_matrix
    assert list(prices) == ["CMOS", "G1P0"]
    pd.testing.assert_series_equal(portfolio.wtd_price.iloc[:, 0], prices.mean(axis=1), check_names=False)
