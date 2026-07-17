# Time Series Forecasting Benchmark

A benchmark for comparing forecasting methods on time series with the main goal of testing on numerical and categorical multivariate series. 

Built on top of [darts](https://unit8co.github.io/darts/) (that has a wide selection of models already implemented).

You give it CSV file datasets and a config file, it backtests every model on every dataset and writes the scores (with tables and plots).

## Setup

```
pip install -r requirements.txt
```

GPU is optional, set `use_gpu: false` to turn off.

## Quick test

```
cd bench
python benchmark.py --config configs/simple_test_config.yaml
```

Is loaded with some fast models. It prints one line per model in cmd:

```
| dataset: bike (len=1000, num=2, cat=2) |
  NaiveSeasonal          h=10  count/MASE=3.068  temp/MASE=4.312  count/sMAPE=108.365 ...
  NaiveMean              h=10  count/MASE=1.900  temp/MASE=6.224  count/sMAPE=77.562 ...
```

and creates a run folder `bench/runs/simple_test/`. Open `results_mixed.md` to view the results table. 

## Running your own experiment

`python benchmark.py` runs the default `configs/config.yaml`. To make your own
experiment, copy a config, change it, and run it:

```
python benchmark.py --config configs/my_config.yaml --name my_run
```

The config looks like this:

```yaml
run_name: test        # run folder name (bench/runs/<name>)
data_dir: ../data
seed: 1
split: 0.8            # train/test split point
stride: 8             # step between backtest windows
horizons: [10]        # forecast horizons to test

use_gpu: true
n_epochs: 30          # for neural models

metrics:              # names from configs/metrics_config.yaml
  - MASE
  - sMAPE
  - accuracy
  - MCC

models:               # names from configs/methods_config.yaml
  - NaiveSeasonal
  - LSTM
  - FirstOrderMarkov

table_scripts:        # from bench/table_scripts/
  - mixed_table.py

plotting_scripts:     # from bench/plotting_scripts/
  - plotting_mixed.py
  - plotting_full.py

datasets:             # see "Adding a dataset" below
  ...
```

Every run saves the exact config it used in its `run_config.yaml` and the raw log `runs_log.csv` with detailed entries of the run.

## Adding a dataset

A dataset is one CSV file, containing one multivariate time series:

- one row per time step, in time order
- a header row with column names
- numerical columns: no missing values (the bench does not fill them)
- categorical columns: any strings or ints. 
- Missing values (empty cells, NA,  NaN, null, None - anything pandas reads as missing) are replaced with a `BENCH_TS_NONE_VALUE` class (with a warning)

Then declare it in the config:

```yaml
datasets:
  my_data:
    file: myfolder/my_data.csv   # relative to data_dir
    time: date
    limit: 1000                  # use only the first N rows
    header: false                # if csv has no headers
    columns:                     # which columns the bench should see
      sales: num
      temp: num
      event: cat
    targets: [sales, event]      # which columns the bench should fit and predict on
    evaluate: [sales]            # which columns the bench should score on
```

Notes:

- the CSV can have extra columns, anything not in `columns:` is ignored
- no `targets:` -> every column in `columns:` is backtested
- no `evaluate:` -> every target is scored and averaged
- unique categorical classes are collected over the whole loaded window (including the
  test part)

## Reading the results

Each run creates `bench/runs/<name>/` with:

- `run_config.yaml` - the config as used
- `runs_log.csv` - every score, one row per dataset/model/horizon/target/metric
- `results_mixed.md`
- `results_horizons.md`
- `plots/` - (`plotting_mixed` = actual vs the h-step-ahead points, `plotting_full` = some full 1..h trajectory of each forecast window)

If you want a different table or plot, make a script in `table_scripts/` or `plotting_scripts/` and add its filename to `table_scripts:` / `plotting_scripts:` in your config.

## Adding a method

**A darts model:** add an entry to `configs/methods_config.yaml` and put its name in
your config's `models:` list. That's it.

```yaml
Theta:
  class: Theta          # class name in darts.models
  kind: statistical     # how it gets fit/backtested, see below
  params:
    theta: 2
```

`kind` picks how the model is fit/backtested:

- `naive` / `statistical` / `categorical` - refit on every backtest window
- `neural` - scaled to [0,1], trained once on the train split 
- `foundation` - pretrained model, zero-shot or few-shot

Two kinds of settings per entry: `params:` go to the model's constructor,
`handler_args:` go to the handler (mostly variables that need to be obtained during runtime).

`type_supports` says which column types the model natively takes (default:
`[numerical]`), and `encode_categorical` (default true) whether the categorical
columns get one-hot encoded into a numerical model's input. A model is scored on
whatever it ends up forecasting:

- `[numerical]` + `encode_categorical: true` (default) - cats are one-hot encoded in, scored on everything
- `[numerical]` + `encode_categorical: false` - numeric columns only
  (e.g. VARIMA, where one-hot doesn't work)
- `[categorical]` - gets the raw integer codes, scored on the categorical
  targets
- `[numerical, categorical]` - gets numeric + raw cat channels (no real models are implemented with this one)

```yaml
VARIMA:
  class: VARIMA
  kind: statistical
  type_supports: [numerical]
  encode_categorical: false
```

**Your own model:** write a class in `custom/custom_models.py` (copy `MajorityClass`,
it's the smallest one - you need `fit`, `predict` and `supports_multivariate`), add it
to the `REGISTRY` dict at the bottom of that file, then add the yaml entry like above
with your class name.

**Hybrid - one model for the numeric columns, another for the categorical ones:**

```yaml
Hybrid_LSTM_Markov:
  hybrid: true
  components:
    numeric: LSTM                  # any models from this methods-config
    categorical: FirstOrderMarkov
```

Numeric columns go to the numeric model, categorical columns to the categorical
model, and the forecasts are merged and scored together. Without a hybrid, normal
models see the categorical columns one-hot encoded instead.

**If a model needs special fit/backtest logic:** write a `handle_<YourClass>`
function in `method_handlers.py` and it is picked up automatically. Or set `handler: <function name>` in the yaml entry. Also add any runtime variables needed to `BUILD_DEFAULTS` (most models don't/won't need this). 
## Adding a metric

Write the function in `custom/custom_metrics.py` and add it to the `REGISTRY` at the
bottom of that file:

- numeric metrics get darts TimeSeries: `def my_metric(actual, pred, **kwargs)`
  (functions from `darts.metrics` also work directly)
- categorical metrics get integer label arrays: `def my_metric(y_true, y_pred, **kwargs)`

Then add an entry to `configs/metrics_config.yaml`:

```yaml
MyMetric:
  fn: my_metric           # name in the registry (or a darts.metrics function)
  applies_to: categorical # numeric | categorical
  direction: max          # which direction the metric is better (min / max)
  params: {}
```

(`needs_insample: true` if the metric also needs the training part of the series,
like MASE does)

Finally put `MyMetric` in the `metrics:` list of your config.
