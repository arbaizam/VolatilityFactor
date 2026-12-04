# VolatilityFactor backlog

## Implemented in this update

### Apply GARCH sample coverage QA to circular bootstrap

Share the GARCH sample coverage check with CBS. Use the same per-factor logging and QA report, and skip factors that fail the check. Save QA to the configured path before exporting VaR. If every factor fails, save the QA report and stop before writing VaR files.

### Expand the Project Overview notebook

- Cover GARCH, circular bootstrap, and historical VaR, including single-factor analysis and named batch runs.
- Show every supported model-parameter combination in the overview. Use a matrix to show which settings can be combined, with the defaults and valid ranges for each parameter. Include worked examples for the supported configurations.
- Move the ad hoc recipes from Markdown blocks in the workflow notebooks to executable code cells in Project Overview. Link to the relocated examples from the workflow notebooks.
- Walk through index pricing updates from vendor inputs and holiday filtering through QA, review, and publish. Show how batch VaR outputs feed backtesting and monitoring.
- Regenerate the Project Overview HTML from the expanded notebook.

### Put notebook imports in a standalone cell

- Give each notebook a dedicated imports cell. Put config and data paths and run settings in a separate cell.
- Try the regular `volatility_factor` import first. Fall back only when Python reports that `volatility_factor` itself is missing. Search upward from the working directory for a checkout, print the resolved `src` path being added to `sys.path`, then retry.
- Let dependency and initialization errors surface directly. If the checkout is unavailable, show how to install the package into the active kernel.

### Undo GARCH fitting scales for reporting and portfolio ranking

- Report residuals and conditional volatility in daily log-return units in `StartingValues`. Use explicit names such as `residual_log_return` and `volatility_log_return` and retain `return_scale` as audit metadata.
- Divide each ticker's forecast volatility by its own fitting scale before combining it with the other constituents to rank portfolio starting dates.
- Keep fitted-scale values for the simulation recurrence and leave standardized residuals unitless. Update the exported-field documentation and Project Overview examples to use the converted values directly.

## Previously implemented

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
