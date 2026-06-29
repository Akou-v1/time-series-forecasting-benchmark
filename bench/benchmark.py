import argparse
import datetime
import json
import os
import subprocess
import sys
import time
import warnings

import numpy as np
import pandas as pd
import yaml

from darts import concatenate
from darts.dataprocessing.transformers import Scaler

from data_loading import load_datasets
from models import build_models
from metrics import build_metrics
from plotting import plot_point, plot_full

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.abspath(__file__))


# load configs
def load_config():
    with open(os.path.join(ROOT, "configs/config.yaml")) as f:
        cfg = yaml.safe_load(f)
    with open(os.path.join(ROOT, "configs/methods_config.yaml")) as f:
        methods_cfg = yaml.safe_load(f)
    with open(os.path.join(ROOT, "configs/metrics_config.yaml")) as f:
        metrics_cfg = yaml.safe_load(f)
    return cfg, methods_cfg, metrics_cfg


# runs folder mkdir
def make_run_dir(name):
    base = os.path.join(ROOT, "runs", name)
    run_dir, i = base, 1
    while os.path.exists(run_dir):
        run_dir, i = f"{base}_{i}", i + 1
    os.makedirs(os.path.join(run_dir, "plots"))
    return run_dir

def write_run_config(run_dir, name, cfg):
    """System printed params for run"""
    info = {
        "run_name": name,
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "data_dir": cfg["data_dir"],
        "seed": cfg["seed"],
        "split": cfg["split"],
        "stride": cfg.get("stride", 1),
        "horizons": cfg["horizons"],
        "use_gpu": cfg["use_gpu"],
        "n_epochs": cfg["n_epochs"],
        "models": cfg["models"],
        "metrics": cfg["metrics"],
        "table_scripts": cfg.get("table_scripts"),
    }
    with open(os.path.join(run_dir, "run_config.yaml"), "w") as f:
        yaml.safe_dump(info, f, sort_keys=False, default_flow_style=False)

# backtest
def _backtest_single(model, kind, series, split, horizon, stride, opts):
    """Fit + historical_forecasts for each model kind (might be better to just have a per model config)"""
    if kind == "naive":
        return model.historical_forecasts(
            series,
            start=split,
            forecast_horizon=horizon,
            stride=stride,
            last_points_only=False,
            verbose=False,
        )

    elif kind == "statistical":
        return model.historical_forecasts(
            series,
            start=split,
            forecast_horizon=horizon,
            stride=stride,
            last_points_only=False,
            verbose=False,
        )

    elif kind == "neural":
        n = int(split * len(series))
        train = series[:n]
        # scale to [0, 1] (TODO - scaling assumption discussed) - maybe add some wiggle room on scaler +-20%
        scaler = Scaler()
        scaler.fit(train)
        scaled = scaler.transform(series)
        # train model (once) on the scaled training portion
        model.fit(scaled[:n])

        fc = model.historical_forecasts(
            scaled,
            start=split,
            forecast_horizon=horizon,
            stride=stride,
            retrain=False,
            last_points_only=False,
            verbose=False,
        )
        # re-scale to original units
        return [scaler.inverse_transform(f) for f in fc]

    elif kind == "foundation":
        # get options
        epochs = opts.get("fit_epochs", 0)
        if epochs > 0: # few-shot
            frac = opts.get("finetune_frac") or split
            # finetune the model for n points
            n = int(frac * len(series))
            model.fit(series[:n], epochs=epochs)
        else: # zero-shot
            # just use pretrained model (epochs = 0)
            model.fit(series, epochs=0)
        
        return model.historical_forecasts(
            series,
            start=split,
            forecast_horizon=horizon,
            stride=stride,
            retrain=False,
            last_points_only=False,
            verbose=False,
        )
    else:
        raise ValueError(f"unknown kind: {kind}")


def backtest(model, kind, series, split, horizon, stride, opts):
    """Backtest, 1. multivariate 2. univariate per component"""

    # per_component override wins; otherwise loop when the model can't do multivariate itself
    per_comp = opts.get("per_component") # explicit per componet (even for mv_support ones)
    if per_comp is not None:
        needs_loop = per_comp
    else:
        needs_loop = not opts.get("supports_mv", True)

    # 1. multivariate
    if not (needs_loop and series.n_components > 1):
        return _backtest_single(model, kind, series, split, horizon, stride, opts)

    # 2. univariate per component
    per_component_fc = []
    for c in range(series.n_components):
        component = series.univariate_component(c)
        component_fc = _backtest_single(model, kind, component, split, horizon, stride, opts)
        per_component_fc.append(component_fc)

    # recombine components into a multivariate series
    n_windows = len(per_component_fc[0])
    merged_windows = []
    for w in range(n_windows):
        window_per_component = []
        for c in range(series.n_components):
            window_per_component.append(per_component_fc[c][w])
        merged_windows.append(concatenate(window_per_component, axis="component"))
    return merged_windows


def score(series, fc, metric_specs):
    """Average each metric over all windows"""

    def metric_on_window(fn, forecast, needs_insample, params):
        # helper that applies the metric function 
        # some metrics (ex. MASE) need the history before the window
        if needs_insample:
            insample = series[: int(forecast.start_time())]  # series before this window
            return float(fn(series, forecast, insample, **params))
        return float(fn(series, forecast, **params))

    # calculate value per window per metric
    values_per_metric = {name: [] for name, *_ in metric_specs}
    for forecast in fc:
        for name, fn, needs_insample, params in metric_specs:
            try:
                values_per_metric[name].append(metric_on_window(fn, forecast, needs_insample, params))
            except Exception:
                values_per_metric[name].append(np.nan)

    # average across windows (ignoring nans)
    averaged = {}
    for name, values in values_per_metric.items():
        averaged[name] = float(np.nanmean(values)) if values else float("nan") # case for empty
    return averaged


def run_table_scripts(run_dir, scripts):
    """Runs custom table scripts from log"""
    for script in scripts or []:
        path = os.path.join(ROOT, "table_scripts", script)
        if not os.path.exists(path):
            print(f"[table skip] {script}: not found in table_scripts/")
            continue
        try:
            subprocess.run([sys.executable, path, run_dir], check=True)
        except subprocess.CalledProcessError as e:
            print(f"[table skip] {script}: failed ({e})")



def main():
    # parse args
    parser = argparse.ArgumentParser(description="Forecasting benchmark")
    parser.add_argument("--name", default=None, help="run name")
    args = parser.parse_args()

    # config read
    cfg, methods_cfg, metrics_cfg = load_config()
    name = args.name or cfg.get("run_name", "test")
    run_dir = make_run_dir(name)
    write_run_config(run_dir, name, cfg)
    print(f"Run folder: {run_dir}")

    # basic setup
    np.random.seed(cfg["seed"])
    datasets = load_datasets(os.path.join(ROOT, cfg["data_dir"]), cfg["datasets"])
    metric_specs = build_metrics(cfg["metrics"], metrics_cfg)
    metric_names = [name for name, *_ in metric_specs] # drives result columns + tables
    horizons = cfg["horizons"]
    stride = cfg.get("stride", 1) # backtest window step (larger -> fewer, faster windows)
    plot_horizon = horizons[0] # plotting horizon (set to first)
    plots_dir = os.path.join(run_dir, "plots")

    log_rows = []
    # for dataset, for model, for horizon
    for ds_name, series in datasets.items():
        print(f"\n| dataset: {ds_name} (len={len(series)}) |")

        # build models (for neural and foundational)
        models = build_models(
            cfg["models"],
            methods_cfg,
            cfg["n_epochs"],
            cfg["seed"],
            cfg["use_gpu"],
            max(horizons), # uses max of horizons for output (which might not be totally "fair" for smaller horizon tests for certain models)
        )

        for m_name, model, kind, opts in models:
            # static row data
            meta = {
                "run_id": os.path.basename(run_dir),
                "dataset": ds_name,
                "n_components": series.n_components,
                "n_series": len(series),
                "model": m_name,
                "model_class": opts.get("class", type(model).__name__),
                "kind": kind,
                "supports_mv": opts.get("supports_mv"),
                "per_component": opts.get("per_component"),
                "params": json.dumps(opts.get("params", {})),
                "params_hash": opts.get("params_hash", ""),
                "split": cfg["split"],
            }
            for h in horizons:
                t0 = time.perf_counter()
                try:
                    # fit + predict handling for each model
                    fc = backtest(model, kind, series, cfg["split"], h, stride, opts)
                    # score the predictions (one val per metric)
                    metric_vals = score(series, fc, metric_specs)
                    seconds = time.perf_counter() - t0
                    status, error_msg, n_windows = "ok", "", len(fc)
                except Exception as e:
                    seconds = time.perf_counter() - t0
                    status, error_msg, n_windows, metric_vals = "failed", str(e), 0, None
                    print(f"  {m_name:22s} h={h:<3d} FAILED: {e}")

                # add the dynamic row data 
                # failed runs log every metric as NaN
                row = {**meta,
                       "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
                       "horizon": h, "n_windows": n_windows, "seconds": round(seconds, 3),
                       "status": status, "error_msg": error_msg}
                for n in metric_names:
                    log_rows.append({**row, "metric": n,
                                     "value": (metric_vals[n] if metric_vals else np.nan)})

                if status == "ok":
                    metric_str = "  ".join(f"{n}={metric_vals[n]:.4f}" for n in metric_names)
                    print(f"  {m_name:22s} h={h:<3d} {metric_str}  ({seconds:.1f}s)")

                    # plots
                    if h == plot_horizon and fc:
                        try:
                            plot_point(plots_dir, ds_name, m_name, series, fc, cfg["split"])
                            plot_full(plots_dir, ds_name, m_name, series, fc, cfg["split"])
                        except Exception as e:
                            print(f"[plot skip] {m_name} h={h}: {e}")

    # long run log headers
    log_columns = ["run_id", 
                   "timestamp", 
                   "dataset", 
                   "n_components", 
                   "n_series", 
                   "model",
                   "model_class", 
                   "kind",
                   "supports_mv",
                   "per_component",
                   "params",
                   "params_hash", 
                   "split",
                   "horizon", 
                   "n_windows", 
                   "seconds", 
                   "status", 
                   "error_msg", 
                   "metric", 
                   "value"]
    results = pd.DataFrame(log_rows, columns=log_columns)
    results.to_csv(os.path.join(run_dir, "runs_log.csv"), index=False)

    run_table_scripts(run_dir, cfg.get("table_scripts"))
    print(f"\nSaved to {run_dir}/ (run_config.yaml, runs_log.csv, plots/ + table outputs)")


if __name__ == "__main__":
    main()
