import argparse
import datetime
import os
import warnings

import numpy as np
import pandas as pd
import yaml

from darts.dataprocessing.transformers import Scaler
from darts.metrics import mase, smape, rmse

from data_loading import load_datasets
from models import build_models
from plotting import plot_point, plot_full

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.abspath(__file__))


# load config
def load_config():
    with open(os.path.join(ROOT, "configs/config.yaml")) as f:
        cfg = yaml.safe_load(f)
    with open(os.path.join(ROOT, "configs/methods_config.yaml")) as f:
        methods_cfg = yaml.safe_load(f)
    return cfg, methods_cfg


# run folder mkdir
def make_run_dir(name):
    base = os.path.join(ROOT, "runs", name)
    run_dir, i = base, 1
    while os.path.exists(run_dir):
        run_dir, i = f"{base}_{i}", i + 1
    os.makedirs(os.path.join(run_dir, "plots"))
    return run_dir


def device_str(use_gpu):
    """'gpu' if available else cpu"""
    if use_gpu:
        try:
            import torch

            if torch.cuda.is_available():
                return f"gpu ({torch.cuda.get_device_name(0)})"
        except Exception:
            pass
    return "cpu"


def write_run_config(run_dir, name, cfg):
    """System printed params for run"""
    info = {
        "run_name": name,
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "device": device_str(cfg["use_gpu"]),
        "data_dir": cfg["data_dir"],
        "seed": cfg["seed"],
        "split": cfg["split"],
        "stride": cfg.get("stride", 1),
        "horizons": cfg["horizons"],
        "use_gpu": cfg["use_gpu"],
        "n_epochs": cfg["n_epochs"],
        "models": cfg["models"],
    }
    with open(os.path.join(run_dir, "run_config.yaml"), "w") as f:
        yaml.safe_dump(info, f, sort_keys=False, default_flow_style=False)


# backtest
def backtest(model, kind, series, split, horizon, stride, opts):
    """Fit + historical_forecasts for each model kind (might be better to just have a per model config)"""
    if kind == "naive":
        # retrain each step
        return model.historical_forecasts(
            series, 
            start=split, 
            forecast_horizon=horizon, 
            stride=stride,
            last_points_only=False, 
            verbose=False,
        )

    elif kind == "statistical":
        # retrain each step
        return model.historical_forecasts(
            series, 
            start=split, 
            forecast_horizon=horizon, 
            stride=stride,
            last_points_only=False, 
            verbose=False,
        )

    elif kind == "neural":
        # scale series to [0, 1]
        scaler = Scaler()
        scaled = scaler.fit_transform(series)
        # train model (once)
        model.fit(scaled)
        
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


def score(series, fc):
    """Average MASE / sMAPE / RMSE over all backtest windows"""
    mases, smapes, rmses = [], [], []
    for f in fc:
        try:
            insample = series[: int(f.start_time())] # series before this window
            mases.append(mase(series, f, insample, m=1))
        except Exception:
            mases.append(np.nan)

        try:
            smapes.append(smape(series, f))
        except Exception:
            smapes.append(np.nan)

        try:
            rmses.append(rmse(series, f))
        except Exception:
            rmses.append(np.nan)

    nanmean = lambda xs: float(np.nanmean(xs)) if len(xs) else float("nan")
    return nanmean(mases), nanmean(smapes), nanmean(rmses)


# results tables 
def _pivot_to_md(pivot):
    """x: models, y: datasets md flie"""
    cols = [str(c) for c in pivot.columns]
    header = "| model | " + " | ".join(cols) + " |"
    sep = "|" + "---|" * (len(cols) + 1)
    lines = [header, sep]
    for model, row in pivot.iterrows():
        cells = [f"{row[c]:.4f}" if pd.notna(row[c]) else "" for c in pivot.columns]
        lines.append(f"| {model} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_results(run_dir, results, horizons):
    """write results.csv and results.md (per horizon)."""
    results.to_csv(os.path.join(run_dir, "results.csv"), index=False)

    lines = ["# Benchmark results", ""]
    for h in horizons:
        sub = results[results["horizon"] == h]
        for metric in ("MASE", "sMAPE", "RMSE"):
            pivot = sub.pivot(index="model", columns="dataset", values=metric)
            lines.append(f"## {metric} (horizon = {h})")
            lines.append("")
            lines.append(_pivot_to_md(pivot))
            lines.append("")
    with open(os.path.join(run_dir, "results.md"), "w") as f:
        f.write("\n".join(lines))




def main():
    # parse args
    parser = argparse.ArgumentParser(description="Forecasting benchmark")
    parser.add_argument("--name", default=None, help="run name")
    args = parser.parse_args()

    # config read
    cfg, methods_cfg = load_config()
    name = args.name or cfg.get("run_name", "test")
    run_dir = make_run_dir(name)
    write_run_config(run_dir, name, cfg)
    print(f"Run folder: {run_dir}")

    # basic setup
    np.random.seed(cfg["seed"])
    datasets = load_datasets(os.path.join(ROOT, cfg["data_dir"]), cfg["datasets"])
    horizons = cfg["horizons"]
    stride = cfg.get("stride", 1)  # backtest window step (larger -> fewer, faster windows)
    plot_horizon = horizons[0]  # plotting horizon (set to first)
    plots_dir = os.path.join(run_dir, "plots")

    rows = []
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
            for h in horizons:
                try:
                    # fit + predict handling for each model
                    fc = backtest(model, kind, series, cfg["split"], h, stride, opts)
                    # score the predictions
                    m_mase, m_smape, m_rmse = score(series, fc)
                except Exception as e:
                    print(f"  {m_name:22s} h={h:<3d} FAILED: {e}")
                    rows.append({
                        "dataset": ds_name,
                        "model": m_name,
                        "horizon": h,
                        "MASE": np.nan,
                        "sMAPE": np.nan,
                        "RMSE": np.nan,
                    })
                    continue

                # append to results (exactly one row per dataset/model/horizon)
                rows.append({
                    "dataset": ds_name,
                    "model": m_name,
                    "horizon": h,
                    "MASE": m_mase,
                    "sMAPE": m_smape,
                    "RMSE": m_rmse,
                })
                print(f"  {m_name:22s} h={h:<3d} MASE={m_mase:8.4f} sMAPE={m_smape:8.2f} RMSE={m_rmse:10.4f}")

                # plots (a plotting failure must not drop the scored result)
                if h == plot_horizon and fc:
                    try:
                        plot_point(plots_dir, ds_name, m_name, series, fc, cfg["split"])
                        plot_full(plots_dir, ds_name, m_name, series, fc, cfg["split"])
                    except Exception as e:
                        print(f"  [plot skip] {m_name} h={h}: {e}")

    # results table (console + md)
    results = pd.DataFrame(rows)
    for h in horizons:
        sub = results[results["horizon"] == h]
        for metric in ("MASE", "sMAPE", "RMSE"): # make dynamic in config (TODO)
            print(f"\n| {metric} (horizon={h}) |")
            print(sub.pivot(index="model", columns="dataset", values=metric))

    write_results(run_dir, results, horizons)
    print(f"\nSaved to {run_dir}/ (run_config.yaml, results.csv, results.md, plots/)")


if __name__ == "__main__":
    main()
