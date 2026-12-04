"""Shared pytest fixtures for fixture prices, run inputs and golden outputs."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from yaml_parser import RunInputs, load_run

from volatility_factor import Factor, PricingData

FIXTURES = Path(__file__).parent / "fixtures"
GOLDEN = FIXTURES / "golden"


@pytest.fixture(scope="session")
def pricing() -> PricingData:
    """The fixture price extract (tests/fixtures/pricing_sample.csv)."""
    return PricingData.from_csv(FIXTURES / "pricing_sample.csv")


@pytest.fixture(scope="session")
def run_inputs() -> RunInputs:
    """Model run inputs with the same schema as the main notebook."""
    return load_run(FIXTURES / "config_test.yml", model="garch")


@pytest.fixture(scope="session")
def factors(run_inputs: RunInputs) -> dict[str, Factor]:
    """Factor mapping for the fixture prices."""
    return run_inputs.factors


@pytest.fixture(scope="session")
def golden() -> Callable[[str], Any]:
    """Loader for the gzipped golden outputs, cached per file."""
    cache: dict[str, object] = {}

    def load(name: str) -> Any:
        """Load one golden file by name (e.g. ``"pipeline"``)."""
        if name not in cache:
            cache[name] = pd.read_pickle(GOLDEN / f"{name}.pkl.gz")
        return cache[name]

    return load
