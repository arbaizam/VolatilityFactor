"""Validate strict notebook inputs and one-run YAML overrides."""

from pathlib import Path

import pytest
import yaml
from yaml_parser import RunInputs, load_pricing_refresh, load_run

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs" / "var_specs.yaml"


def test_run_inputs(run_inputs: RunInputs) -> None:
    """Read factor definitions, scalar settings, dates and paths."""
    assert run_inputs.sample_window == ("2016-01-01", "2024-12-31")
    assert run_inputs.forecast_window == ("2025-04-01", "2026-03-31")
    assert run_inputs.model_args["start_point_quantile"] == 0.50
    assert run_inputs.factors["three_way"].weights == (0.5, 0.3, 0.2)
    assert run_inputs.pricing_data == ROOT / "tests" / "fixtures" / "pricing_sample.csv"


def test_yaml_text_changes_one_period() -> None:
    """Parse a single prior period with paths relative to the original YAML."""
    settings = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    settings["period_settings"]["last_sample_date"] = "2023-12-31"
    settings["garch"]["start_point_window"] = ["2023-01-01", "2023-12-31"]
    settings["garch"]["outputs"]["parquet"] = "../output/prior.parquet"
    settings["circular_bootstrap"]["outputs"]["excel"] = "../output/cbb_prior.xlsx"
    source = yaml.safe_dump(settings)
    prior = load_run(CONFIG, model="garch", yaml_text=source)
    bootstrap = load_run(CONFIG, model="circular_bootstrap", yaml_text=source)
    assert prior.sample_window == ("2015-01-01", "2023-12-31")
    assert prior.outputs["parquet"] == ROOT / "output" / "prior.parquet"
    assert bootstrap.sample_window == prior.sample_window
    assert bootstrap.outputs["excel"] == ROOT / "output" / "cbb_prior.xlsx"


@pytest.mark.parametrize(("key", "value", "message"), [
    ("start_point_quantile", [0.50], "finite number"),
    ("start_point_window", ["2025-01-01", "2025-12-31"], "within the estimation sample"),
    ("start_point_lookback_months", 12, "unknown keys"),
    ("start_point_quantiles", [0.50], "unknown keys"),
    ("number_of_periods", 2, "unknown keys"),
])
def test_reject_invalid_garch_settings(key: str, value: object, message: str) -> None:
    """Reject legacy keys and inputs that describe an invalid run."""
    settings = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    settings["garch"][key] = value
    with pytest.raises(ValueError, match=message):
        load_run(CONFIG, model="garch", yaml_text=yaml.safe_dump(settings))


def test_bootstrap_schema() -> None:
    """Share factors and dates while keeping bootstrap settings and output separate."""
    garch = load_run(CONFIG, model="garch")
    case = load_run(CONFIG, model="circular_bootstrap")
    assert case.forecast_window is None
    assert case.model_args == {"nboot": 10_000, "var_p": 0.99}
    assert case.factors == garch.factors and case.pricing_data == garch.pricing_data
    assert case.sample_window == garch.sample_window
    assert case.outputs["excel"] != garch.outputs["excel"]


@pytest.mark.parametrize(("model", "other"), [
    ("garch", "circular_bootstrap"), ("circular_bootstrap", "garch"),
])
def test_selects_model_without_other_section(model: str, other: str) -> None:
    """A standalone model can run without any settings for the other model."""
    settings = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    del settings[other]
    source = yaml.safe_dump(settings)
    case = load_run(CONFIG, model=model, yaml_text=source)
    assert case.model == model
    assert case.sample_window == ("2016-01-01", "2024-12-31")
    with pytest.raises(ValueError, match=rf"missing the selected {other} section"):
        load_run(CONFIG, model=other, yaml_text=source)


@pytest.mark.parametrize(("model", "other"), [
    ("garch", "circular_bootstrap"), ("circular_bootstrap", "garch"),
])
def test_validates_unselected_model(model: str, other: str) -> None:
    """An invalid model section fails validation even when selecting the other model."""
    settings = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    settings[other]["typo"] = 1
    with pytest.raises(ValueError, match=rf"{other}.*unknown keys"):
        load_run(CONFIG, model=model, yaml_text=yaml.safe_dump(settings))


def test_outputs_must_be_distinct_across_models() -> None:
    """Reject output paths that allow one model to overwrite the other's results."""
    settings = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    settings["circular_bootstrap"]["outputs"]["excel"] = settings["garch"]["outputs"]["qa"]
    with pytest.raises(ValueError, match="Output filenames must be distinct"):
        load_run(CONFIG, model="garch", yaml_text=yaml.safe_dump(settings))


def test_yaml_rejects_duplicate_keys() -> None:
    """A repeated key raises before any value can be silently overwritten."""
    source = CONFIG.read_text(encoding="utf-8") + "\ngarch: {}\n"
    with pytest.raises(ValueError, match="duplicate YAML key 'garch'"):
        load_run(CONFIG, model="garch", yaml_text=source)


def test_pricing_refresh_inputs() -> None:
    """Resolve the holiday file and require a singleton input for each vendor."""
    path = CONFIG.with_name("index_pricing.yml")
    assert load_pricing_refresh(path).holidays == path.with_name("index_holiday_list.csv")
    settings = yaml.safe_load(path.read_text(encoding="utf-8"))
    for key, file in (("ice_file", "ice.xlsx"), ("jpm_file", "jpm.csv")):
        with pytest.raises(ValueError, match=key):
            load_pricing_refresh(path, yaml_text=yaml.safe_dump({**settings, key: [file]}))
    settings["holidays"] = "missing.csv"
    with pytest.raises(FileNotFoundError, match="missing.csv"):
        load_pricing_refresh(path, yaml_text=yaml.safe_dump(settings))
