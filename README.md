# volatility-factor

GARCH(1,1) simulation, Historical VaR, and circular block bootstrap VaR for volatility factors, with
backtesting (Kupiec / Christoffersen) and quarterly performance monitoring.

Use Python 3.10–3.13. The package pins the numerical dependencies for reproducible analyses.

## Run the notebooks

Start Jupyter from the repository root. [The main VaR notebook](notebooks/volatility_factor_main.ipynb)
uses [var_specs.yaml](configs/var_specs.yaml). The `runs` mapping gives every run an ID. Runs
share `pricing_data` and `factors`, and each specifies its model, period, settings, and output
paths. The notebook runs every ID by default. Set `RUN_IDS` to run a subset.

`volatility_factor.yaml_parser.load_runs(path)` validates the whole file and returns a mapping
by ID. Use `load_run(path, run_id=...)` for one ID. Both functions accept `yaml_text` for ad hoc
changes, and paths are relative to the YAML file. GARCH and circular bootstrap both write
sample-coverage QA to `outputs.qa` before the notebook saves VaR. GARCH requires a CSV or Parquet
VaR output under `outputs.var`. Circular bootstrap can omit that output and the forecast settings
for Excel-only results.

[Project Overview](docs/ProjectOverview.html) walks through the model options, named runs,
pricing updates, and reporting. Run its [source notebook](notebooks/ProjectOverview.ipynb) to
execute the ad hoc examples.

The installed package includes an example. Copy it to a working directory and point
`pricing_data` to your pricing file.

```python
from importlib.resources import files
from pathlib import Path

example = files("volatility_factor").joinpath("examples").joinpath("var_specs.yaml")
Path("var_specs.yaml").write_bytes(example.read_bytes())
```

## Python API

Use `Factor` to supply a portfolio by ID, or pass tickers and weights for an ad hoc analysis.
Pricing data can be a CSV or Parquet path, a DataFrame, or a `PricingData` instance.
Use long-format rows with `Date, Ticker, Source, Description, Price`. Files loaded by path are
cached until the file changes.

```python
import volatility_factor as vf

data = vf.get_data("data/pricing_data_combined.csv")
factors = {
    "agy_cmo": vf.Factor(("CMOS",), (10, 252), description="ICE BofA US Agency CMO Index"),
    "G6P0[50];G9P0[50]": vf.Factor(("G6P0", "G9P0"), (10, 252), (0.5, 0.5)),
}
sample = ("2016-01-01", "2024-12-31")
forecast = ("2025-04-01", "2026-03-31")
model = vf.GarchSim.from_id(
    "agy_cmo", factors=factors, data=data, sample_start=sample[0], sample_end=sample[1],
)
res = model.simulate(
    horizon1=63, horizon2=261, ndays=10, nsims=10_000,
    shock_type="custom_normal", start_vals=("2024-01-01", "2024-12-31", 0.50),
)
res["VaR_99"]
res.plot_distribution()

run = vf.run_garch_var(
    factors, data=data, sample_window=sample, forecast_window=forecast,
    horizon1=63, horizon2=252, nsims=10_000,
    start_point_window=("2024-01-01", "2024-12-31"), start_point_quantile=0.50,
)
vf.save_results(run.qa, "output/QA1_combined_vars_2024-12-31.xlsx")
if not run.results.empty:
    vf.save_results(run.long, "output/combined_vars_2024-12-31.parquet")
```

`save_results(frame, path)` writes one table to an explicit `.xlsx`, `.parquet`, or `.csv` path.

### GARCH starting values and shocks

The [bundled example](src/volatility_factor/examples/var_specs.yaml) shows all four GARCH
shock types, both bootstrap window rules for each resampling type, and how to disable the
normal-shock uplift.

| GARCH setting | Required or default | Meaning |
|---|---|---|
| `model` | `garch` | Selects the GARCH model for this run ID. |
| `period_settings.last_sample_date` | Required | Month-end date that closes the estimation sample. |
| `period_settings.sample_years` | Required | Positive number of years in the estimation sample. |
| `period_settings.forecast_months` | Required | Positive number of months in the forecast window. |
| `period_settings.forecast_lag` | Required | Nonnegative number of calendar months between the sample end and forecast start. |
| `settings.horizon1` | Required | Nonnegative number of simulated days before the forecast. |
| `settings.horizon2` | Required | Positive number of simulated forecast days before adding the liquidation-horizon adjustment. |
| `settings.nsims` | Required | Positive number of simulated paths. |
| `settings.start_point_window` | Required | Inclusive `[start, end]` dates inside the estimation sample. |
| `settings.start_point_quantile` | Required | One value from 0 to 1 for ranking fitted starting states. |
| `settings.shocks.type` | `custom_normal` | Shock method from the table below. |
| `settings.shocks.random_seed` | `1` | Integer from 0 through 4294967295. |
| `settings.shocks.uplift_days` | `5` | Number of post-lag days to scale for `custom_normal`. Set to 0 to disable it. |
| `settings.shocks.uplift_multiplier` | √2 | Positive multiplier for the scaled shocks. |
| `settings.shocks.bootstrap_window` | Required for fixed-window resampling | Inclusive `[start, end]` dates inside the estimation sample. |
| `settings.shocks.bootstrap_window_days` | Required for volatility-ranked resampling | Rolling window length, at least two observations. |
| `settings.shocks.bootstrap_volatility_quantile` | Required for volatility-ranked resampling | Quantile from 0 to 1 of rolling realized volatility. |
| `settings.shocks.bootstrap_search_window` | Full estimation sample | Inclusive search dates for volatility-ranked resampling. |
| `outputs.excel`, `outputs.var`, `outputs.qa` | Required | Excel results, a CSV or Parquet threshold file, and an Excel coverage report. |

| Shock type | During the lag | During the forecast |
|---|---|---|
| `normal` | Normal draws | Normal draws |
| `custom_normal` | Normal draws | Normal draws with the configured initial uplift |
| `bootstrap` | Resampled shocks | Resampled shocks |
| `custom_bootstrap` | Resampled shocks | Normal draws |

For resampling, use either a fixed `bootstrap_window` or the volatility-ranked settings.
The ranking uses weighted daily log returns for a portfolio, and resampling keeps constituent
shocks together.

GARCH ranks starting states by their one-day variance forecast for an index or one-day
volatility forecast for a portfolio. Direct simulations accept `start_vals=(start, end, quantile)`
or `(start, quantile)` to rank through the sample end. Omitting it uses the final fitted state.

The GARCH Excel workbook includes arithmetic and log VaR at the 50th, 75th, 95th, and 99th
percentiles, along with factor descriptions, bootstrap dates, and starting-state audit fields.
`StartingValueStart` and `StartingValueEnd` bound the selection window. `StartingValueSelectedDate` is the
date used to initialize the simulation. The Parquet export also records the seed and
applied uplift. Read the JSON in `StartingValues` by ticker. The fields `residual_log_return`
and `volatility_log_return` are in daily log-return units. `return_scale` records the fitting
scale. For a portfolio, the model restores each constituent's forecast volatility to daily
log-return units before applying portfolio weights to rank starting dates.

```python
import json

row = run.results.iloc[0]
starting_values = json.loads(row["StartingValues"])
for ticker, state in starting_values.items():
    print(ticker, row["StartingValueSelectedDate"], state["volatility_log_return"])
```

### Refresh pricing data

The [pricing refresh notebook](notebooks/update_pricing_data.ipynb) shows the latest valid
observation for each vendor and ticker, writes review copies, and publishes the combined CSV
from local Windows Jupyter.

Set `ice_file` to one ICE workbook and `jpm_file` to one JPM CSV in
[the pricing YAML](configs/index_pricing.yml). Leave an unused vendor as `null`. The ICE
header follows the title row. The JPM import reads `Jumbo2.0`.

The required [holiday CSV](configs/index_holiday_list.csv) has `Year,Holiday,Date` columns.
It contains sample rows. Before publishing, point `holidays` to the team's network calendar.
The refresh fails if the file is missing. Columbus Day and Veterans Day are retained for the
four CPI tickers, and the CMO history cutoff still applies to incoming files.

The update adds new date/ticker pairs and keeps existing observations on overlap.
Set `override: true` to apply a historical revision with a vendor price. Blank prices
can be included for a new date and ticker. An existing row takes precedence over a
blank. Invalid nonblank prices and conflicting vendor rows raise an error.

After reviewing the proposal, set `publish = True`. If the first new valid observation for
any vendor and ticker is more than three calendar days after its last saved valid observation,
a Windows dialog asks for approval before replacing the combined CSV.

## Package layout

```
src/volatility_factor/
  data.py           Factor definitions and VarData index and portfolio prices and returns
  _pricing_data.py  PricingData loading, storage and caching
  _coverage.py      Vendor-calendar, gap and portfolio coverage calculations
  pricing.py        Vendor imports, in-memory merges and pricing gap checks
  garch.py          GarchSim, GarchFit (wraps the full arch result)
  _kernels.py       Compiled GARCH simulation kernel
  nonparametric.py  Historical VaR and circular block bootstrap
  periods.py        create_periods, stress-window selection
  pipeline.py       Single-period model runs and GARCH result tables
  results.py        VaRResult, to_long, save_results
  _var_inputs.py    Thresholds from published CSV and Parquet files
  backtesting.py    VarBacktest, log_likelihood_test, run_backtests
  monitoring.py     Quarterly F-tests, drawdowns, exception counts and shortfalls
  plotting.py       Plotly charts (every function returns a go.Figure)
  yaml_parser.py    Public loaders for named VaR runs and pricing refresh
  examples/         Example VaR specifications bundled in the package
notebooks/          pricing, VaR, backtesting, and monitoring workflows
configs/            shared VaR specifications, pricing refresh YAML and sample holiday CSV
data/               combined pricing input
output/             configured destination for model outputs
docs/               ProjectOverview.html (executed export of the overview notebook)
tests/              calculation and workflow tests organized by feature
```

### GARCH fits

Each constituent's fit is a `GarchFit` holding the full `arch` result, so nothing has to
be copied out by hand:

```python
fit = model.fits["CMOS"]
fit.aic, fit.params, fit.summary(), fit.forecast(horizon=5)   # any arch attribute
fit.yscale, fit.attempts                                       # how it was fitted
model.summary()                                                    # one row per constituent
model.residuals, model.conditional_vol, model.std_residuals                # DataFrames
```

### Price-observation QA

`coverage_report()` flags missing vendor dates, long gaps, stale prices, duplicate or
invalid dates, missing vendor sources, missing or invalid prices, and indices that stop
early. Vendor pricing activity determines the expected dates.

```python
data.coverage_report(start="2016-01-01").query("Status == 'Review'")
data.gaps("G0BA")                         # each gap for one index
data.plot_observation_counts(freq="YE")   # coverage heatmap by index and year
vf.VarData.from_id("G6P0[50];G9P0[50]", factors=factors, data=data).coverage_report()  # + dates only one constituent has
```

Portfolio coverage also flags a lack of consecutive aligned prices. Both batch models
log and record one QA row per failed factor and sample window. For CBS, read the tables
from `BootstrapRun.results` and `BootstrapRun.qa`. If every factor fails, the main notebook
writes sample-coverage QA and stops before publishing VaR results.

### Backtesting and monitoring

The [backtesting notebook](notebooks/backtesting.ipynb) and
[monitoring notebook](notebooks/monitoring_main.ipynb) read the same CSV or Parquet VaR file.
Each row supplies one threshold and its portfolio. Separate tickers and weights with semicolons.
An empty `Weights` field gives equal weights. Use `95Q` for 95% confidence and arithmetic
percent for `VaR`, so `3.50` means a 3.50% loss threshold.
GARCH exports also include `LogVaR` in log percent for the confidence on each row.

```csv
Volatility_Factor_ID,Tickers,Weights,NDays,ForecastStart,ForecastEnd,Method,VaRQ,VaR
agy_cmo,CMOS,1,1,2025-04-01,2026-03-31,Published,95Q,1.25
agy_cmo,CMOS,1,10,2025-04-01,2026-03-31,Published,95Q,3.50
```

```python
import volatility_factor as vf
from volatility_factor import monitoring

window = ("2025-04-01", "2025-06-30")
options = {"var_file": "published_var.csv", "data": data}
backtests = vf.run_backtests(**options)
exceptions = monitoring.exception_report([window], **options)
shortfalls = monitoring.shortfall_report(window, factor_id="agy_cmo", ndays=10, **options)
drawdowns = monitoring.drawdown_report({2: window}, **options)
```

Backtesting uses the forecast dates and confidence on each row. The notebook includes a recipe
that generates the VaR files and backtests them in a loop. Monitoring uses its own observation
windows and selects one confidence through `var_level`. Include 1 in `ndays` when you want
one-day exceptions. `drawdown_report()` compares ten-day drawdowns with the selected thresholds.

The single-factor `VarBacktest` and `VarData.backtest()` APIs are also available.
Use `NonParametricVar.historical_var()` for one factor or `run_historical_var()` for a batch.

```python
historical = monitoring.exception_report(
    [window], sample_window=sample, method="historical", factors=factors, data=data,
)
thresholds = vf.run_historical_var(factors, data=data, sample_window=sample, forecast_window=forecast)
var_file = vf.save_results(vf.to_long(thresholds), "output/historical_var.parquet")
historical_backtests = vf.run_backtests(var_file, data=data)
```

Plotly charts use the FHLBank Topeka color palette. Negative returns and backtest breaks
are highlighted in red. Omit `title` to generate a title from the chart data.
Set `width` and `height` in pixels, or omit `width` to fit the chart to its container.

```python
portfolio = vf.VarData.from_id("G6P0[50];G9P0[50]", factors=factors, data=data)
portfolio.plot_price(title="U.S. agency portfolio prices", width=950, height=500)
```

## Tests

```bash
pytest
ruff check src tests
```

Tests use hand-calculated cases for volatility, VaR, and backtesting statistics. The workflow
tests use the pricing extract in `tests/fixtures/pricing_sample.csv` to estimate thresholds,
write VaR files, and read them back through the reporting APIs.

To re-run and re-export the overview notebook (needs the `dev` extras):

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/ProjectOverview.ipynb
jupyter nbconvert --to html notebooks/ProjectOverview.ipynb --output-dir docs
```
