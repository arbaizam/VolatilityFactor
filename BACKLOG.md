# VolatilityFactor backlog

## Implemented

### Support named GARCH and circular bootstrap runs

Add a `runs` mapping to `configs/var_specs.yaml` so one file can define multiple runs for either model.

- Keep `pricing_data` and `factors` shared across runs.
- Require a unique run ID. Each run specifies its model, sample period, model settings, and output paths.
- Let the notebook select one ID or loop over a list of IDs. Keep `yaml_text` available for ad hoc variations.
- Reject duplicate IDs and conflicting output paths. Pass one run's validated inputs at a time to the package.

### Select the notebook model from YAML

In `volatility_factor_main.ipynb`, derive the model from the selected run in `var_specs.yaml`. Replace the hard-coded `MODEL` value so a circular bootstrap run can execute with only its own settings.

### Run notebook examples by default

Remove `RUN_EXAMPLES` from `volatility_factor_main.ipynb` and let the examples execute during the normal notebook run.

### Remove the batch audit review cells

Remove the “Review the batch audit fields” Markdown cell and the entire code cell immediately below it in `volatility_factor_main.ipynb`. Keep the GARCH exports intact.

### Publish the YAML parser as a package module

- Move the parser to `volatility_factor.yaml_parser` and make its loaders and YAML schema part of the supported package interface.
- Include PyYAML as a regular package dependency. Update the notebooks to import the parser from the package.
- Keep loading explicit. The notebooks select the run and decide when to write outputs. Model functions continue to take validated inputs directly.

### Bundle an example VaR config

Include an example `var_specs.yaml` in the installed package. Show named GARCH and circular bootstrap runs, shared pricing and factor settings, and explicit output paths. Cover all GARCH shock options and document the available settings in a Markdown table. Verify that the packaged example passes the public parser.

### Use one file-based batch backtesting method

- Have `run_backtests` accept a VaR CSV or Parquet file and an explicit pricing input. Keep the single-factor backtesting API.
- Use the same layout in both formats, with one row per VaR threshold and columns for factor ID, tickers, weights, liquidation horizon, forecast dates, confidence level, method, and VaR.
- Add a recipe to the backtesting notebook that loops over run IDs from `var_specs.yaml`, generates and saves the VaR thresholds for each run, and passes each file to `run_backtests`.
- Use the same VaR files in the monitoring notebook. Include a recipe for monitoring multiple saved runs.
