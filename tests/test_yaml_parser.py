"""Validate strict notebook inputs and one-run YAML overrides."""

from importlib.resources import as_file, files
from pathlib import Path

import pytest
import yaml

from volatility_factor.garch import BOOTSTRAP_SHOCK_TYPES, SHOCK_TYPES
from volatility_factor.yaml_parser import load_pricing_refresh, load_run, load_runs

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "var_specs.yaml"


def test_run_inputs() -> None:
    """Read factor definitions, scalar settings, dates and paths."""
    run_inputs = load_run(CONFIG, run_id="garch_2024")
    assert run_inputs.sample_window == ("2016-01-01", "2024-12-31")
    assert run_inputs.forecast_window == ("2025-04-01", "2026-03-31")
    assert run_inputs.model_args["start_point_quantile"] == 0.50
    assert run_inputs.factors["G6P0[50];G9P0[50]"].weights == (0.5, 0.5)
    assert run_inputs.pricing_data == ROOT / "data" / "pricing_data_combined.csv"


def test_yaml_text_changes_one_period() -> None:
    """Parse a single prior period with paths relative to the original YAML."""
    settings = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    earlier = settings["runs"]["garch_2024"]
    earlier["period_settings"]["last_sample_date"] = "2023-12-31"
    earlier["settings"]["start_point_window"] = ["2023-01-01", "2023-12-31"]
    earlier["outputs"]["var"] = "../output/prior.parquet"
    runs = load_runs(CONFIG, yaml_text=yaml.safe_dump(settings))
    prior, bootstrap = runs["garch_2024"], runs["cbs_2024"]
    assert prior.sample_window == ("2015-01-01", "2023-12-31")
    assert prior.outputs["var"] == ROOT / "output" / "prior.parquet"
    assert bootstrap.sample_window == ("2016-01-01", "2024-12-31")


@pytest.mark.parametrize(("key", "value", "message"), [
    ("start_point_quantile", [0.50], "finite number"),
    ("start_point_window", ["2025-01-01", "2025-12-31"], "within the estimation sample"),
    ("nsims", 0, "integer of at least 1"),
])
def test_reject_invalid_garch_settings(key: str, value: object, message: str) -> None:
    """Reject settings that cannot describe a valid simulation."""
    settings = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    settings["runs"]["garch_2024"]["settings"][key] = value
    with pytest.raises(ValueError, match=message):
        load_run(CONFIG, run_id="garch_2024", yaml_text=yaml.safe_dump(settings))


def test_bootstrap_schema() -> None:
    """Share factors and dates while keeping bootstrap settings and output separate."""
    garch = load_run(CONFIG, run_id="garch_2024")
    case = load_run(CONFIG, run_id="cbs_2024")
    assert case.forecast_window == ("2025-04-01", "2026-03-31")
    assert case.model_args == {"nboot": 10_000, "var_p": 0.99}
    assert case.factors == garch.factors and case.pricing_data == garch.pricing_data
    assert case.sample_window == garch.sample_window
    assert case.outputs["excel"] != garch.outputs["excel"]


@pytest.mark.parametrize(("model", "other"), [
    ("garch_2024", "cbs_2024"), ("cbs_2024", "garch_2024"),
])
def test_selects_model_without_other_section(model: str, other: str) -> None:
    """A standalone model can run without any settings for the other model."""
    settings = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    del settings["runs"][other]
    source = yaml.safe_dump(settings)
    case = load_run(CONFIG, run_id=model, yaml_text=source)
    assert case.run_id == model
    assert case.sample_window == ("2016-01-01", "2024-12-31")
    with pytest.raises(ValueError, match=rf"Unknown run ID .{other}."):
        load_run(CONFIG, run_id=other, yaml_text=source)


@pytest.mark.parametrize(("model", "other"), [
    ("garch_2024", "cbs_2024"), ("cbs_2024", "garch_2024"),
])
def test_validates_unselected_model(model: str, other: str) -> None:
    """An invalid model section fails validation even when selecting the other model."""
    settings = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    settings["runs"][other]["typo"] = 1
    with pytest.raises(ValueError, match=rf"{other}.*unknown keys"):
        load_run(CONFIG, run_id=model, yaml_text=yaml.safe_dump(settings))


def test_outputs_must_be_distinct_across_models() -> None:
    """Reject output paths that allow one model to overwrite the other's results."""
    settings = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    settings["runs"]["cbs_2024"]["outputs"]["excel"] = settings["runs"]["garch_2024"]["outputs"]["qa"]
    with pytest.raises(ValueError, match="Output filenames must be distinct"):
        load_run(CONFIG, run_id="garch_2024", yaml_text=yaml.safe_dump(settings))


def test_yaml_rejects_duplicate_keys() -> None:
    """A repeated key raises before any value can be silently overwritten."""
    source = CONFIG.read_text(encoding="utf-8") + "  garch_2024: {}\n"
    with pytest.raises(ValueError, match="duplicate YAML key 'garch_2024'"):
        load_run(CONFIG, run_id="garch_2024", yaml_text=source)


def test_packaged_example_and_standalone_bootstrap() -> None:
    """The installed template validates, and an Excel-only bootstrap needs no forecast."""
    resource = files("volatility_factor").joinpath("examples", "var_specs.yaml")
    with as_file(resource) as example:
        runs = load_runs(example)
        assert {case.model for case in runs.values()} == {"garch", "circular_bootstrap"}
        shocks = [case.model_args["shocks"] for case in runs.values() if case.model == "garch"]
        assert {shock.shock_type for shock in shocks} == set(SHOCK_TYPES)
        for shock_type in BOOTSTRAP_SHOCK_TYPES:
            settings = [shock for shock in shocks if shock.shock_type == shock_type]
            windows = {shock.bootstrap_window is not None for shock in settings}
            assert windows == {False, True}
        settings = yaml.safe_load(example.read_text(encoding="utf-8"))
        bootstrap = settings["runs"]["cbs_2024"]
        settings["runs"] = {"boot_only": bootstrap}
        del bootstrap["outputs"]["var"]
        del bootstrap["period_settings"]["forecast_months"], bootstrap["period_settings"]["forecast_lag"]
        case = load_run(example, run_id="boot_only", yaml_text=yaml.safe_dump(settings))
        assert case.forecast_window is None
        assert set(case.outputs) == {"excel", "qa"}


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
