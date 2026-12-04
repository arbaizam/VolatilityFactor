# volatility-factor

GARCH(1,1) simulation, Historical VaR, and circular block bootstrap VaR for volatility factors, with
backtesting (Kupiec / Christoffersen) and quarterly performance monitoring. Charts use Plotly.

## Install

```bash
pip install -e ".[dev]"      # from a clone, for development
pip install volatility-factor  # once published
```

Use Python 3.10–3.13. The package installs the numerical dependencies at the versions used
for the reference VaR results.

## Run the notebooks

Start Jupyter from the repository root. [The main VaR notebook](notebooks/volatility_factor_main.ipynb)
uses [var_specs.yaml](configs/var_specs.yaml) for both GARCH and circular bootstrap. Both models
share the pricing file, factor IDs, and the `last_sample_date` and `sample_years` in
`period_settings`. Each model has its own settings and output filenames. Forecast timing belongs
to the `garch` section.

Set `MODEL` in the notebook and run all cells. The YAML can contain just the selected model
section or both. The notebook's `yaml_parser` validates all supplied sections and returns inputs
for `load_run(path, model=...)`. Relative paths are resolved from the YAML file's directory. The
notebook's multi-period recipe changes dates and output paths for each run through `yaml_text`.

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

GARCH ranks starting states using the one-day variance forecast for an index
or the one-day portfolio volatility forecast for a portfolio. The run's `start_point_window`
sets the ranking dates. The default `custom_normal` shocks are multiplied
by √2 for the first five simulated days after the lag. Set `uplift_days: 0` to disable
the adjustment.

```yaml
garch:
  start_point_window: ["2024-01-01", "2024-12-31"]
  start_point_quantile: 0.50
  shocks:
    type: custom_normal
    random_seed: 1
    uplift_days: 5
    uplift_multiplier: 1.4142135623730951
```

Use `start_point_window: [start, end]` for a fixed, inclusive starting-state window
within each estimation sample. For direct simulations and monitoring, pass
`start_vals=(start, end, quantile)` to select both dates or `(start, quantile)` to
rank through the estimation sample end. Omitting `start_vals` uses the final fitted state.

Set `type: bootstrap` to resample shocks for the whole path or `type: custom_bootstrap`
to resample during the lag and draw normal shocks afterward. This example searches 2024
for a 30-observation window at the 95th percentile of realized volatility.
Merge these settings into the existing `garch` section for an estimation
sample that covers 2024.

```yaml
garch:
  start_point_window: ["2024-10-01", "2024-12-31"]
  start_point_quantile: 0.50
  shocks:
    type: bootstrap
    random_seed: 1
    bootstrap_window_days: 30
    bootstrap_volatility_quantile: 0.95
    bootstrap_search_window: ["2024-01-01", "2024-12-31"]
```

Omit `bootstrap_search_window` to search the entire estimation sample. The ranking
uses weighted daily log returns for a portfolio, and resampling keeps the constituents'
shocks together. For a fixed bootstrap window, replace the three `bootstrap_` settings
above with `bootstrap_window: ["2024-07-01", "2024-12-31"]`. Monitoring uses the
configured shock settings when it calculates GARCH VaR.

The GARCH Excel workbook includes the configured factor description, arithmetic VaR,
bootstrap dates, and the starting-state audit fields. `StartingValueStart` and
`StartingValueEnd` bound the selection window. `StartingValueSelectedDate` is the
date used to initialize the simulation. The Parquet export also records the seed and
applied uplift. Read the JSON in `StartingValues` by ticker. Divide the residual or
volatility by `return_scale` to express it in daily log-return units.

```python
import json

row = run.results.iloc[0]
starting_values = json.loads(row["StartingValues"])
for ticker, state in starting_values.items():
    print(ticker, row["StartingValueSelectedDate"], state["volatility"] / state["return_scale"])
```

See section 4 and appendices A and B for the dated model specification. The
[original PDF](docs/GARCH%20Simulation%20-%20Technical%20Documentation%20-%202024-03-06.pdf)
and its [Word transcription](docs/GARCH%20Simulation%20-%20Technical%20Documentation%20-%202024-03-06.docx)
document the methodology underlying the package defaults.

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
  _var_inputs.py    Thresholds from model results and published CSV files
  backtesting.py    VarBacktest, log_likelihood_test, run_backtests
  monitoring.py     Quarterly F-tests, drawdowns, exception counts and shortfalls
  plotting.py       Plotly charts (every function returns a go.Figure)
notebooks/          workflows and their shared YAML parser
configs/            shared VaR specifications, pricing refresh YAML and sample holiday CSV
data/               combined pricing input
output/             configured destination for model outputs
docs/               ProjectOverview.html (executed export of the overview notebook)
tests/              unit tests, numerical regression tests and their fixtures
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

Portfolio coverage also flags a lack of consecutive aligned prices. The GARCH batch
records one QA row per failed factor and sample window. If every model is skipped,
the main notebook writes sample-coverage QA and stops before publishing VaR results.

### Backtesting and monitoring

Set the dates in the [backtesting notebook](notebooks/backtesting.ipynb) or
[monitoring notebook](notebooks/monitoring_main.ipynb). Both can calculate VaR
using GARCH or Historical VaR, or use a CSV with one threshold per factor and
liquidation horizon.

```csv
ID,NDays,VaR
agy_cmo,1,1.25
agy_cmo,10,3.50
```

All three columns are required. Use IDs from the factor mapping to resolve the tickers and weights. VaR is in arithmetic percent, so
`3.50` means 3.50%. Duplicate ID and horizon pairs raise an error.

```python
import volatility_factor as vf
from volatility_factor import monitoring

window = ("2025-04-01", "2025-06-30")
options = {"var_file": "published_var.csv", "factors": factors, "data": data}
backtests = vf.run_backtests(forecast_window=window, **options)
exceptions = monitoring.exception_report([window], **options)
shortfalls = monitoring.shortfall_report(window, factor_id="agy_cmo", ndays=10, **options)
drawdowns = monitoring.drawdown_report({2: window}, **options)
```

`exception_report()` accepts one or more observation windows. It reports
unadjusted counts for one day and includes the independence test and clustering
adjustment for longer horizons. With a CSV, `drawdown_report()` uses its 10-day
rows and compares the worst realized arithmetic drawdown to the supplied VaR.

For calculated thresholds, specify the estimation window for monitoring. `shortfall_report()`
also accepts `tickers=` for an ad hoc calculation.
Historical VaR uses overlapping observed returns within that window and the
requested empirical lower-tail quantile. Use `NonParametricVar.historical_var()` for
one factor or `run_historical_var()` for the configured batch. Batch backtesting also accepts
previously saved wide results. CSV thresholds default to a 95% confidence
level for the expected exception rate, adjustable with `var_level`.

```python
historical = monitoring.exception_report(
    [window], sample_window=sample, method="historical", factors=factors, data=data,
)
thresholds = vf.run_historical_var(factors, data=data, sample_window=sample, forecast_window=forecast)
historical_backtests = vf.run_backtests(thresholds, data=data)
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
pytest -m "not regression"   # fast unit tests
pytest -m regression         # checks against reference outputs
ruff check src tests notebooks/yaml_parser.py  # lint and docstring checks
```

The regression suite uses the reference outputs in `tests/fixtures/golden` and the
price extract in `tests/fixtures/pricing_sample.csv`. Reported VaR must match exactly.
Unrounded calculations use tight tolerances for differences between numerical libraries.

To re-run and re-export the overview notebook (needs the `dev` extras):

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/ProjectOverview.ipynb
jupyter nbconvert --to html notebooks/ProjectOverview.ipynb --output-dir docs
```
