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

## Quick start

```python
import volatility_factor as vf

# A configured factor, by ID
model = vf.GarchSim.from_id("agy_cmo", sample_start="2016-01-01", sample_end="2024-12-31")
res = model.simulate(
    horizon1=63, horizon2=261, ndays=10, nsims=10_000,
    shock_type="custom_normal", start_vals=("2024-01-01", 0.5),
)
res["VaR_99"]           # read a VaR result by column name
res.plot_distribution() # Plotly figure

# Everything in the config, saved to the output folder
run = vf.run_garch_var()
run.save()
backtest = run.backtest()
backtest.save()
bootstrap = vf.run_circular_bootstrap()
bootstrap.save()
```

## Configuration and data

### GARCH starting values and shocks

The batch defaults rank starting states using the one-day variance forecast for an index
or the one-day portfolio volatility forecast for a portfolio. The ranking covers the last
12 months of each estimation sample. The default `custom_normal` shocks are multiplied
by √2 for the first five simulated days after the lag. Set `uplift_days: 0` to disable
the adjustment.

```yaml
garch_settings:
  # Add these to the existing GARCH settings.
  start_point_lookback_months: 12
  start_point_quantiles: [0.50]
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
Merge these settings into the existing `garch_settings` section for an estimation
sample that covers 2024.

```yaml
garch_settings:
  number_of_periods: 1
  start_point_window: ["2024-10-01", "2024-12-31"]
  start_point_quantiles: [0.50]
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

row = run.results.iloc[0]  # run from the quick start
starting_values = json.loads(row["StartingValues"])
for ticker, state in starting_values.items():
    print(ticker, row["StartingValueSelectedDate"], state["volatility"] / state["return_scale"])
```

See section 4 and appendices A and B for the dated model specification. The
[original PDF](docs/GARCH%20Simulation%20-%20Technical%20Documentation%20-%202024-03-06.pdf)
and its [Word transcription](docs/GARCH%20Simulation%20-%20Technical%20Documentation%20-%202024-03-06.docx)
document the methodology underlying the package defaults.

### Config and data lookup

Nothing is read at import time.

| What | Lookup order |
|---|---|
| Config | `config=` argument → `vf.set_config()` / `vf.use_config()` → `$VOLFACTOR_CONFIG` → `configs/var_config_volfactor.yml` in the working directory or a parent |
| Pricing data | `data=` argument → `vf.set_data()` / `vf.use_data()` → `$VOLFACTOR_DATA` → `data_settings.pricing_data` in the config |

Pricing data can be a CSV or parquet path, a DataFrame, or a `PricingData` instance.
Use long-format rows with `Date, Ticker, Source, Description, Price`.
Files loaded by path are cached and shared until the file changes.

```python
with vf.use_data("tests/fixtures/pricing_sample.csv"):
    vf.VarData("CMOS").plot_rolling_volatility()

cfg = vf.Config.load("configs/var_config_volfactor.yml")
vf.run_garch_var(cfg, data="other_prices.parquet")
```

Relative paths in the config file (`pricing_data`, `loc_output`) are relative to the config
file itself.

Set `description` directly on an index or portfolio entry in `var_settings`. Charts use
that description when available and otherwise use the vendor descriptions in the pricing file.

```yaml
var_settings:
  G1P0:
    tickers: [G1P0]
    ndays: [10, 252]
    weights: None
    description: ICE BofA 1-3 Year US Agency Index
```

Use `from_id()` to load a configured factor and its weights. Pass tickers and weights
directly for an ad hoc analysis. Ad hoc portfolios use vendor labels and have no factor ID.

```python
configured = vf.VarData.from_id("agy_cmo")
ad_hoc = vf.VarData("CMOS")
```

Use `garch_settings` and `var_settings` in the YAML to change simulation settings and factor
selection. For programmatic configuration, pass a settings mapping to `Config.from_dict()`.

### Refresh pricing data

The [pricing refresh notebook](notebooks/update_pricing_data.ipynb) walks through downloading,
reviewing and publishing an update to the combined CSV.

Use the latest-observation report to see how far the current CSV goes for each ticker
and source. `LastObservation` is blank for a series without a dated, finite, positive price.

```python
current_csv = "data/pricing_data_combined.csv"
report = vf.PricingData.from_csv(current_csv).latest_observations()
report.to_csv("pricing_observations.csv", index=False)
```

The ICE import reads the workbook header after the title row. The JPM import reads
`Jumbo2.0` from the CSV. Each argument accepts one file or a list of files. Pass your
pricing calendar YAML with its top-level `holidays` mapping to filter holiday rows. Columbus Day
and Veterans Day are retained for the four CPI tickers, and the CMO history cutoff
applies to the incoming files.

```python
vendor_files = {
    "ice": ["incoming/ice_prices.xlsx"],
    "jpm": "incoming/jpm_prices.csv",
    "holidays": "configs/configs_index_pricing.yaml",
}
incoming = vf.prepare_pricing_update(**vendor_files)
preview = vf.update_pricing_data(current_csv, **vendor_files)
qa = preview.coverage_report().query("Status == 'Review'")

vf.update_pricing_data(
    current_csv, **vendor_files, output_file="review/pricing_data_combined.csv"
)
```

The update adds new date/ticker pairs and keeps existing observations on overlap.
Use `override=True` to apply historical revisions with a vendor price. A blank price
in a vendor file can be included for a new date and ticker, and an existing row takes
precedence over a blank. Invalid nonblank prices and conflicting vendor rows raise an error.
Pass the current CSV as `output_file` to publish the update in place.

## Package layout

```
src/volatility_factor/
  config.py         Config, FactorConfig, GarchSettings; set_config / use_config
  data.py           VarData factor prices and returns, plus the public PricingData imports
  _pricing_data.py  PricingData loading, storage and default source resolution
  _coverage.py      Vendor-calendar, gap and portfolio coverage calculations
  pricing.py        Vendor file import and publishing of combined price updates
  garch.py          GarchSim, GarchFit (wraps the full arch result)
  _kernels.py       Compiled GARCH simulation kernel
  nonparametric.py  Historical VaR and circular block bootstrap
  periods.py        create_periods, stress-window selection
  pipeline.py       Config-driven model runs and GARCH exports
  results.py        VaRResult, to_long
  _var_inputs.py    Thresholds from model results and published CSV files
  backtesting.py    VarBacktest, log_likelihood_test, run_backtests
  monitoring.py     Quarterly F-tests, drawdowns, exception counts and shortfalls
  plotting.py       Plotly charts (every function returns a go.Figure)
notebooks/          pricing refresh, main run, backtesting, monitoring, ACE factors and overview
configs/            var_config_volfactor.yml
data/               combined pricing input
output/             configured destination for model outputs
docs/               ProjectOverview.html (executed export of the overview notebook)
tests/              unit tests, numerical regression tests and their fixtures
```

### GARCH fits

Each constituent's fit is a `GarchFit` holding the full `arch` result, so nothing has to
be copied out by hand:

```python
g = vf.GarchSim.from_id("agy_cmo", sample_start="2016-01-01", sample_end="2024-12-31")
fit = g.fits["CMOS"]
fit.aic, fit.params, fit.summary(), fit.forecast(horizon=5)   # any arch attribute
fit.yscale, fit.attempts                                       # how it was fitted
g.summary()                                                    # one row per constituent
g.residuals, g.conditional_vol, g.std_residuals                # DataFrames
```

### Price-observation QA

`coverage_report()` flags missing vendor dates, long gaps, stale prices, duplicate or
invalid dates, missing vendor sources, missing or invalid prices, and indices that stop
early. Vendor pricing activity determines the expected dates.

```python
data = vf.get_data()
data.coverage_report(start="2016-01-01").query("Status == 'Review'")
data.gaps("G0BA")                         # each gap for one index
data.plot_observation_counts(freq="YE")   # coverage heatmap by index and year
vf.VarData.from_id("G6P0[50];G9P0[50]").coverage_report()  # + dates only one constituent has
```

Portfolio coverage also flags a lack of consecutive aligned prices. The GARCH batch
records one QA row per failed factor and sample window. If every model is skipped,
it writes the sample-coverage workbook and raises an error before publishing new VaR results.

### Backtesting and monitoring

Set the dates in the [backtesting notebook](notebooks/backtesting.ipynb) or
[monitoring notebook](notebooks/monitoring_main.ipynb). Both can calculate VaR
using GARCH or Historical VaR, or use a CSV with one threshold per factor and
liquidation horizon.

```csv
ID,NDays,VaR
G1P0,1,1.25
G1P0,10,3.50
```

All three columns are required. Use IDs from `var_settings` so the config can
resolve the tickers and portfolio weights. VaR is in arithmetic percent, so
`3.50` means 3.50%. Duplicate ID and horizon pairs raise an error.

```python
import volatility_factor as vf
from volatility_factor import monitoring

window = ("2025-04-01", "2025-06-30")
backtests = vf.run_backtests(var_file="published_var.csv", forecast_window=window)
exceptions = monitoring.exception_report([window], var_file="published_var.csv")
shortfalls = monitoring.shortfall_report(window, factor_id="G1P0", ndays=10, var_file="published_var.csv")
drawdowns = monitoring.drawdown_report({2: window}, var_file="published_var.csv")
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
sample = ("2016-01-01", "2024-12-31")
historical = monitoring.exception_report([window], sample_window=sample, method="historical")
historical_backtests = vf.run_backtests(method="historical")
```

Plotly charts use the FHLBank Topeka color palette. Negative returns and backtest breaks
are highlighted in red. Omit `title` to generate a title from the chart data.
Set `width` and `height` in pixels, or omit `width` to fit the chart to its container.

```python
portfolio = vf.VarData.from_id("G6P0[50];G9P0[50]")
portfolio.plot_price(title="U.S. agency portfolio prices", width=950, height=500)
```

## Tests

```bash
pytest -m "not regression"   # fast unit tests
pytest -m regression         # checks against reference outputs
ruff check src tests         # lint and docstring checks
```

The regression suite uses the reference outputs in `tests/fixtures/golden` and the
price extract in `tests/fixtures/pricing_sample.csv`. Reported VaR must match exactly.
Unrounded calculations use tight tolerances for differences between numerical libraries.

To re-run and re-export the overview notebook (needs the `dev` extras):

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/ProjectOverview.ipynb
jupyter nbconvert --to html notebooks/ProjectOverview.ipynb --output-dir docs
```
