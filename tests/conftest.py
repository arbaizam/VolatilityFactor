"""Shared pricing and portfolio fixtures."""

from __future__ import annotations

from pathlib import Path

import pytest

from volatility_factor import Factor, PricingData

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="session")
def pricing() -> PricingData:
    """The fixture price extract (tests/fixtures/pricing_sample.csv)."""
    return PricingData.from_csv(FIXTURES / "pricing_sample.csv")


@pytest.fixture(scope="session")
def factors() -> dict[str, Factor]:
    """Single-index and weighted portfolios in the pricing fixture."""
    return {
        "agy_cmo": Factor(("CMOS",), (10,), description="Agency CMO"),
        "G6P0[50];G9P0[50]": Factor(("G6P0", "G9P0"), (10,), (0.5, 0.5), "US agency bond portfolio"),
        "three_way": Factor(("G1P0", "G2P0", "CMOS"), (10,), (0.5, 0.3, 0.2)),
    }
