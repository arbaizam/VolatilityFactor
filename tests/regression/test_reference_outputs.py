"""Comparisons with the reference VaR, backtesting and monitoring fixtures."""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import pytest
from yaml_parser import RunInputs

from volatility_factor import (
    Factor,
    GarchRun,
    GarchSim,
    MonitoringPeriods,
    NonParametricVar,
    PricingData,
    VarBacktest,
    VarData,
    create_periods,
    get_stress_range_multi,
    get_stress_range_single,
    monitoring,
    run_backtests,
    run_circular_bootstrap,
    run_garch_var,
)

pytestmark = pytest.mark.regression

PORTFOLIOS = {
    "single": (["M0A0"], None),
    "pair": (["G6P0", "G9P0"], [0.5, 0.5]),
    "three": (["G1P0", "G2P0", "CMOS"], [0.5, 0.3, 0.2]),
}
SAMPLE = ("2016-01-01", "2024-12-31")
START_VALS = ["2024-01-01", 0.5]
BOOT = ("2024-07-01", "2024-12-31")
PATH_SAMPLE = np.ix_([0, 1, 19, 101, 250, 499, 750, 999], [0, 62, 63, 67, 68, 161, 322, 323])
FLOAT_TOLERANCE = 1e-12
GARCH_AUDIT_COLUMNS = {
    "RandomSeed", "StartingValueEnd", "StartingValueSelectedDate", "StartingValues",
    "ShockUpliftDays", "ShockUpliftMultiplier",
}


def assert_same(actual: Any, expected: Any, path: str="value", *, approximate: bool=False) -> None:
    """Compare recursively, allowing small roundoff for unrounded calculations."""
    if isinstance(expected, pd.DataFrame):
        pd.testing.assert_frame_equal(
            actual, expected, check_exact=not approximate, obj=path,
            rtol=FLOAT_TOLERANCE, atol=FLOAT_TOLERANCE,
        )
    elif isinstance(expected, pd.Series):
        pd.testing.assert_series_equal(
            actual, expected, check_exact=not approximate, obj=path,
            rtol=FLOAT_TOLERANCE, atol=FLOAT_TOLERANCE,
        )
    elif isinstance(expected, np.ndarray):
        assert np.asarray(actual).shape == expected.shape, path
        if approximate and np.issubdtype(expected.dtype, np.inexact):
            np.testing.assert_allclose(
                actual, expected, rtol=FLOAT_TOLERANCE, atol=FLOAT_TOLERANCE, err_msg=path,
            )
        else:
            np.testing.assert_array_equal(actual, expected, err_msg=path)
    elif isinstance(expected, dict):
        assert list(actual) == list(expected), f"{path}: keys {list(actual)} != {list(expected)}"
        for k in expected:
            assert_same(actual[k], expected[k], f"{path}[{k!r}]", approximate=approximate)
    elif isinstance(expected, (list, tuple)):
        assert len(actual) == len(expected), path
        for i, (a, e) in enumerate(zip(actual, expected, strict=True)):
            assert_same(a, e, f"{path}[{i}]", approximate=approximate)
    elif approximate and isinstance(expected, (float, np.floating)):
        assert actual == pytest.approx(expected, rel=FLOAT_TOLERANCE, abs=FLOAT_TOLERANCE, nan_ok=True), path
    elif isinstance(expected, float) and np.isnan(expected):
        assert np.isnan(actual), path
    else:
        assert actual == expected, f"{path}: {actual!r} != {expected!r}"


# --------------------------------------------------------------------------- #
def test_vardata(golden: Callable[[str], Any], pricing: PricingData, factors: dict[str, Factor]) -> None:
    """Verify price inputs, calculated returns, descriptions and factor IDs."""
    g = golden("vardata")
    for key, (tickers, weights) in PORTFOLIOS.items():
        v = VarData(tickers, weights, data=pricing)
        for attr, expected in g[key].items():
            if attr == "volatility_factor_id":
                continue
            assert_same(getattr(v, attr), expected, f"{key}.{attr}", approximate=attr != "price_matrix")
        assert v.volatility_factor_id is None
    pair_id = g["pair"]["volatility_factor_id"]
    assert VarData.from_id(pair_id, factors=factors, data=pricing).volatility_factor_id == pair_id


def test_garch_fit(golden: Callable[[str], Any], pricing: PricingData) -> None:
    """Verify fitted frames, coefficients, scales and convergence codes."""
    g = golden("garch_fit")
    for key, (tickers, weights) in PORTFOLIOS.items():
        model = GarchSim(tickers, weights, *SAMPLE, data=pricing)
        for attr, expected in g[key].items():
            assert_same(getattr(model, attr), expected, f"{key}.{attr}", approximate=True)
    model = GarchSim("M0A0", None, *SAMPLE, mean_model="Constant", data=pricing)
    for attr, expected in g["single_constant_mean"].items():
        assert_same(getattr(model, attr), expected, f"constant.{attr}", approximate=True)


def test_simulations(golden: Callable[[str], Any], pricing: PricingData) -> None:
    """Verify rounded VaR and sample paths for every shock type and starting rule."""
    g = golden("simulations")
    for key, (tickers, weights) in PORTFOLIOS.items():
        model = GarchSim(tickers, weights, *SAMPLE, data=pricing)
        for shock in ["normal", "custom_normal", "bootstrap", "custom_bootstrap"]:
            for sv in [None, START_VALS]:
                kwargs = {}
                if shock in ("bootstrap", "custom_bootstrap"):
                    kwargs = {"bootstrap_start": BOOT[0], "bootstrap_end": BOOT[1]}
                res = model.simulate(horizon1=63, horizon2=261, ndays=10, shock_type=shock,
                                     nsims=1000, start_vals=sv, **kwargs)
                expected = g[(key, shock, sv is not None)]
                reference_fields = {k: v for k, v in res.items() if k not in GARCH_AUDIT_COLUMNS}
                assert_same(reference_fields, expected["dict"], f"{key}/{shock}/{sv}")
                assert res.sim_paths.shape == expected["sim_paths_shape"]
                assert_same(res.sim_paths[PATH_SAMPLE], expected["path_sample"],
                            f"{key}/{shock}/{sv}/paths", approximate=True)

    res = GarchSim("M0A0", None, *SAMPLE, data=pricing).simulate(
        horizon1=63, horizon2=503, ndays=252, shock_type="custom_normal", nsims=10000,
        start_vals=["2024-01-01", 0.95], var_p=0.95)
    assert_same({k: v for k, v in res.items() if k not in GARCH_AUDIT_COLUMNS},
                g[("single", "custom_normal_10k_252")]["dict"])
    res = GarchSim("M0A0", None, *SAMPLE, mean_model="Constant", data=pricing).simulate(
        horizon1=63, horizon2=261, ndays=10, shock_type="normal", nsims=1000)
    assert_same({k: v for k, v in res.items() if k not in GARCH_AUDIT_COLUMNS},
                g[("single_constant_mean", "normal")]["dict"])


def test_bootstrap(golden: Callable[[str], Any], pricing: PricingData) -> None:
    """Circular block bootstrap results match exactly."""
    g = golden("bootstrap")
    for key, (tickers, weights) in PORTFOLIOS.items():
        model = NonParametricVar(tickers, weights, *SAMPLE, data=pricing)
        res = model.circular_block_bootstrap(10, nboot=500)
        assert_same(res, g[key], key)


def test_periods(golden: Callable[[str], Any], pricing: PricingData) -> None:
    """Sample/forecast windows and stress windows match exactly."""
    g = golden("periods")
    assert_same(list(create_periods("2024-12-31", 3, 12, 3, 9)), list(g["periods_a"]))
    assert_same(list(create_periods("2025-06-30", 5, 6, 1, 5)), list(g["periods_b"]))
    single = VarData("M0A0", data=pricing).log_return_matrix[SAMPLE[0]:SAMPLE[1]].copy()
    assert get_stress_range_single(single, *SAMPLE, ndays=126) == g["stress_single"]
    multi = VarData(["G1P0", "G2P0", "CMOS"], [0.5, 0.3, 0.2], data=pricing)
    returns = multi.log_return_matrix[SAMPLE[0]:SAMPLE[1]].copy()
    assert get_stress_range_multi(returns, *SAMPLE, weights=multi.weights, ndays=126) == g["stress_multi"]


def test_backtest(golden: Callable[[str], Any], pricing: PricingData) -> None:
    """Backtest return, exception and shortfall series match exactly."""
    g = golden("backtest")
    cases = {
        "single_log": dict(tickers="M0A0", n_liquidation=10, var=3.0, start_date="2020-01-01",
                           end_date="2022-09-30"),
        "single_pct_fwd": dict(tickers="M0A0", n_liquidation=10, var=2.5, start_date="2022-01-01",
                               end_date="2023-12-31", var_is_log=False, forward_shift=True),
        "pair_pct": dict(tickers=["G6P0", "G9P0"], weights=[0.5, 0.5], n_liquidation=5, var=1.0,
                         start_date="2022-01-01", end_date="2024-12-31", var_is_log=False),
        "three_log_fwd": dict(tickers=["G1P0", "G2P0", "CMOS"], weights=[0.5, 0.3, 0.2],
                              n_liquidation=1, var=0.5, start_date="2020-01-01",
                              end_date="2025-06-30", forward_shift=True),
        "open_dates": dict(tickers="CMOS", n_liquidation=10, var=2.0),
    }
    for key, kw in cases.items():
        bt = VarBacktest(**kw, data=pricing)
        expected = g[key]
        for attr in ["var_pct", "nday_price_return", "nday_log_return", "break_series",
                     "shortfall_series", "duration"]:
            approximate = attr in {"nday_price_return", "nday_log_return", "shortfall_series"}
            assert_same(getattr(bt, attr), expected[attr], f"{key}.{attr}", approximate=approximate)


# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def garch_run(run_inputs: RunInputs, pricing: PricingData) -> GarchRun:
    """Reproduce the original reference matrix with explicit period and quantile runs."""
    samples, forecasts = create_periods("2024-12-31", 3, 12, 3, 9)
    cases = []
    for sample, forecast in zip(samples, forecasts, strict=True):
        for quantile in (0.50, 0.95):
            start_point = (f"{sample[1][:4]}-01-01", sample[1])
            args = {
                **run_inputs.model_args, "start_point_window": start_point, "start_point_quantile": quantile,
            }
            cases.append(run_garch_var(
                run_inputs.factors, data=pricing, sample_window=tuple(sample),
                forecast_window=tuple(forecast), **args, verbose=False,
            ))
    results = pd.concat([case.results for case in cases], ignore_index=True)
    factor_order = {factor_id: index for index, factor_id in enumerate(run_inputs.factors)}
    results = results.assign(order=results["Volatility_Factor_ID"].map(factor_order))
    results = results.sort_values(
        ["order", "NDays", "SampleEnd", "StartingValueQ"], ascending=[True, True, False, True],
    ).drop(columns="order").reset_index(drop=True)
    qa = pd.DataFrame([row for case in cases for row in case.qa.to_dict("records")])
    if not qa.empty:
        qa = qa.drop_duplicates(ignore_index=True)
    return GarchRun(results, qa, cases[0].descriptions)


def test_pipeline_garch(golden: Callable[[str], Any], garch_run: GarchRun) -> None:
    """The GARCH run's wide results, long format and QA match exactly."""
    g = golden("pipeline")
    assert_same(garch_run.results.drop(columns=list(GARCH_AUDIT_COLUMNS)), g["wide"], "wide")
    assert_same(garch_run.long.drop(columns=list(GARCH_AUDIT_COLUMNS)), g["long"], "long")
    assert_same(garch_run.qa, g["qa"], "qa")


def test_pipeline_bootstrap(
    golden: Callable[[str], Any], run_inputs: RunInputs, pricing: PricingData,
) -> None:
    """The configured bootstrap run matches exactly."""
    g = golden("pipeline")
    actual = run_circular_bootstrap(
        run_inputs.factors, data=pricing, sample_window=run_inputs.sample_window, nboot=500,
    )
    assert_same(actual, g["bootstrap"])


def test_pipeline_backtest(golden: Callable[[str], Any], garch_run: GarchRun, pricing: PricingData) -> None:
    """Verify return details and the observation counts behind the statistical tests."""
    g = golden("pipeline")["backtest"]
    run = run_backtests(garch_run.results, data=pricing)
    calculated = ["Price", "Pct_Change_Actual", "ShortfallPct"]
    detail = run.detail.drop(columns="RejectNullIndependence")
    assert_same(detail.drop(columns=calculated), g["detail"].drop(columns=calculated), "detail")
    assert_same(detail[calculated], g["detail"][calculated], "calculated values", approximate=True)
    keys = ["Volatility_Factor_ID", "ForecastStart", "ForecastEnd", "Method", "NDays", "VaRQ"]
    counts = run.detail.groupby(keys)["Breaks"].agg(["count", "sum"])
    tests = run.independence.set_index(keys).sort_index()
    assert_same(tests["Observations"].to_numpy(), counts["count"].to_numpy())
    assert_same(tests["Exceptions"].to_numpy(), counts["sum"].to_numpy())
    assert tests.loc[tests["Observations"].eq(0), ["LR_uc", "Independence"]].isna().all().all()


# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def periods() -> MonitoringPeriods:
    """Monitoring windows for a 2024-12-31 sample end."""
    return MonitoringPeriods.from_sample_end("2024-12-31", sample_years=9)


def test_monitoring_periods(periods: MonitoringPeriods) -> None:
    """Monitoring windows are the expected full sample, last year and quarters."""
    assert periods.full == ("2016-01-01", "2024-12-31")
    assert periods.start == ("2024-01-01", "2024-12-31")
    assert periods.quarters == (
        ("2025-01-01", "2025-03-31"), ("2025-04-01", "2025-06-30"),
        ("2025-07-01", "2025-09-30"), ("2025-10-01", "2025-12-31"),
        ("2026-01-01", "2026-03-31"),
    )


def test_monitoring_ftest(
    golden: Callable[[str], Any], periods: MonitoringPeriods, factors: dict[str, Factor], pricing: PricingData
) -> None:
    """F-test report matches; configured weights change only the unequal-weight factor."""
    expected = golden("monitoring")["fstats"]
    unweighted = monitoring.f_test_report(periods, factors=factors, data=pricing, use_factor_weights=False)
    assert_same(unweighted, expected, approximate=True)
    weighted = monitoring.f_test_report(periods, factors=factors, data=pricing)
    equal_weight_ids = [i for i in expected.index if i != "three_way"]
    assert_same(weighted.loc[equal_weight_ids], expected.loc[equal_weight_ids], approximate=True)
    assert not weighted.loc["three_way"].equals(expected.loc["three_way"])


def test_monitoring_exceptions(
    golden: Callable[[str], Any], periods: MonitoringPeriods, run_inputs: RunInputs, pricing: PricingData
) -> None:
    """One-day and n-day exception reports and shortfalls match exactly."""
    g = golden("monitoring")
    quarters = range(1, 5)
    windows = [periods.quarter(quarter) for quarter in quarters]
    start_vals = (periods.start[0], run_inputs.model_args["start_point_quantile"])
    inputs = {
        "factors": run_inputs.factors, "data": pricing,
        **{key: run_inputs.model_args[key] for key in ("horizon1", "horizon2", "nsims", "shocks")},
    }
    report = monitoring.exception_report(
        windows, ndays=1, sample_window=periods.full, start_vals=start_vals,
        use_factor_weights=False, **inputs,
    )
    expected = g["one_day_exceptions"]
    for quarter, (start, _) in zip(quarters, windows, strict=True):
        rows = report.loc[report["ForecastStart"].eq(start)]
        assert rows["Volatility_Factor_ID"].tolist() == expected["ID"].tolist()
        assert rows["NDayVaR"].tolist() == expected["1-Day_VaR"].tolist()
        assert rows["TotalExceptions"].tolist() == expected[f"Exception_Q{quarter}"].tolist()
    multidate_window = (periods.quarter(2)[0], periods.quarter(3)[1])
    assert_same(
        monitoring.exception_report(
            [multidate_window], ndays=[10, 252], sample_window=periods.full,
            start_vals=start_vals, use_factor_weights=False, **inputs,
        ),
        g["nday_exceptions"].reset_index(drop=True),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        shortfall = monitoring.shortfall_report(
            multidate_window, tickers="G0BA", sample_window=periods.full,
            start_vals=("2022-01-01", 0.50), **inputs,
        )
    assert_same(shortfall, g["shortfall"])
