"""Named VaR runs feed the public backtesting and monitoring workflows."""

from importlib.resources import files
from pathlib import Path

import pytest
import yaml

import volatility_factor as vf
from volatility_factor import monitoring
from volatility_factor.yaml_parser import load_run


@pytest.mark.parametrize(("run_id", "confidence"), [("garch_2024", 0.95), ("cbs_2024", 0.99)])
def test_named_run_feeds_saved_var_to_reports(tmp_path: Path, run_id: str, confidence: float) -> None:
    """Estimate VaR from observed prices, then use its file for both reports."""
    example = files("volatility_factor").joinpath("examples").joinpath("var_specs.yaml")
    config = yaml.safe_load(example.read_text(encoding="utf-8"))
    config["pricing_data"] = str(Path(__file__).parent / "fixtures" / "pricing_sample.csv")
    config["factors"]["agy_cmo"]["ndays"] = [10]
    run = config["runs"][run_id]
    config["runs"] = {run_id: run}
    if run["model"] == "garch":
        run["settings"]["nsims"] = 40
    else:
        run["settings"]["nboot"] = 30
    case = load_run(tmp_path / "var_specs.yaml", run_id=run_id, yaml_text=yaml.safe_dump(config))
    args = {
        "sample_window": case.sample_window,
        "forecast_window": case.forecast_window,
        "data": case.pricing_data,
        **case.model_args,
    }
    if case.model == "garch":
        thresholds = vf.run_garch_var(case.factors, **args, verbose=False).long
    else:
        thresholds = vf.run_circular_bootstrap(case.factors, **args)

    path = vf.save_results(thresholds, case.outputs["var"])
    backtest = vf.run_backtests(path, data=case.pricing_data)
    exceptions = monitoring.exception_report(
        [case.forecast_window], var_file=path, var_level=confidence, data=case.pricing_data,
    )
    assert backtest.independence["Observations"].gt(0).all()
    expected_var = thresholds.loc[thresholds["VaRQ"] == f"{confidence * 100:g}Q", "VaR"].item()
    assert exceptions["NDayVaR"].item() == pytest.approx(expected_var)
    assert set(backtest.detail["Volatility_Factor_ID"]) == {"agy_cmo"}
