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
from encoding import encode
from models import build_models
from metrics import build_metrics
from plotting import plot_point, plot_full, plot_mixed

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
    """Fit + historical_forecasts for each model kind."""
    if kind == "naive":
        return model.historical_forecasts(
            series, 
            start=split, 
            forecast_horizon=horizon, 
            stride=stride,
            last_points_only=False, 
            verbose=False,
        )
    elif kind  == "categorical":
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
        # scale to [0, 1] - maybe a +-20% (or wtvr) margin here (user set)
        scaler = Scaler()
        scaler.fit(train)
        scaled = scaler.transform(series)
        model.fit(scaled[:n])
        fc = model.historical_forecasts(
            scaled, start=split, forecast_horizon=horizon, stride=stride,
            retrain=False, last_points_only=False, verbose=False,
        )
        return [scaler.inverse_transform(f) for f in fc]

    elif kind == "foundation":
        epochs = opts.get("fit_epochs", 0)
        if epochs > 0: # few-shot
            frac = opts.get("finetune_frac") or split
            n = int(frac * len(series))
            model.fit(series[:n], epochs=epochs)
        else: # zero-shot
            model.fit(series, epochs=0)
        return model.historical_forecasts(
            series, start=split, forecast_horizon=horizon, stride=stride,
            retrain=False, last_points_only=False, verbose=False,
        )
    else:
        raise ValueError(f"unknown kind: {kind}")


def _forecast(model, kind, series, split, horizon, stride, opts):
    """Run forecasts, looping (per component) when no mv support"""
    per_comp = opts.get("per_component")
    needs_loop = per_comp if per_comp is not None else not opts.get("supports_mv", True)

    if not (needs_loop and series.n_components > 1):
        return _backtest_single(model, kind, series, split, horizon, stride, opts)

    per_component_fc = []
    for c in range(series.n_components):
        component = series.univariate_component(c)
        per_component_fc.append(_backtest_single(model, kind, component, split, horizon, stride, opts))

    n_windows = len(per_component_fc[0])
    merged = []
    for w in range(n_windows):
        merged.append(concatenate([per_component_fc[c][w] for c in range(series.n_components)], axis="component"))
    return merged


def backtest(model, kind, bench_ts, split, horizon, stride, opts):
    ts_metadata = bench_ts.ts_metadata

    # if categorical use raw cats
    if kind == "categorical":
        categorical_targets = ts_metadata.categorical()
        if not categorical_targets:
            return None

        # Put categorical channels into a single multivariate series
        channels = []
        for target in categorical_targets:
            channels.append(bench_ts.series.univariate_component(target.channel))
        categorical_series = concatenate(channels, axis="component")

        forecast = _forecast(model, kind, categorical_series, split, horizon, stride, opts)

        # "var": {"type": "num/cat", "cols": [0, 1, 2], "classes": [A, B, C]}
        groups = {}
        for i, target in enumerate(categorical_targets):
            groups[target.name] = {"type": "catcode", "cols": [i], "classes": target.classes}

        return forecast, groups, categorical_series

    # for the rest one-hot encode and fc
    wide_series, groups = encode(bench_ts.series, ts_metadata)
    forecast = _forecast(model, kind, wide_series, split, horizon, stride, opts)
    return forecast, groups, wide_series


def _decode_codes(values, group):
    """Decode one window's predicted/actual values for a categorical target -> int codes."""
    if group["type"] == "cat": # one-hot block -> argmax
        return np.argmax(values[:, group["cols"]], axis=1)
    return np.rint(values[:, group["cols"][0]]).astype(int) # catcode -> round


def score(fc, groups, actual, ts_metadata, metric_specs):
    """Returns {(target, metric): value}
    num: per-window darts metric averaged over windows
    cat: predicted/actual codes pooled across all windows
    """
    results = {}
    num_targets = [n for n, g in groups.items() if g["type"] == "num"]
    cat_targets = [n for n, g in groups.items() if g["type"] in ("cat", "catcode")]

    num_vals = {n: {} for n in num_targets}
    cat_true = {n: [] for n in cat_targets}
    cat_pred = {n: [] for n in cat_targets}

    for w in fc:
        wv = w.values()
        av = actual.slice_intersect(w).values()
        for n in cat_targets:
            cat_pred[n].extend(_decode_codes(wv, groups[n]).tolist())
            cat_true[n].extend(_decode_codes(av, groups[n]).tolist())
        for n in num_targets:
            col = groups[n]["cols"][0]
            pred_ts = w.univariate_component(col)
            actual_uni = actual.univariate_component(col)
            for mname, fn, applies, needs_insample, direction, params in metric_specs:
                if applies != "numeric":
                    continue
                try:
                    if needs_insample:
                        insample = actual_uni[: int(pred_ts.start_time())]
                        val = float(fn(actual_uni, pred_ts, insample, **params))
                    else:
                        val = float(fn(actual_uni, pred_ts, **params))
                except Exception:
                    val = np.nan
                num_vals[n].setdefault(mname, []).append(val)

    for n in num_targets:
        for mname, vals in num_vals[n].items():
            results[(n, mname)] = float(np.nanmean(vals)) if vals else float("nan")

    for n in cat_targets:
        yt, yp = np.array(cat_true[n]), np.array(cat_pred[n])
        for mname, fn, applies, needs_insample, direction, params in metric_specs:
            if applies != "categorical":
                continue
            try:
                results[(n, mname)] = float(fn(yt, yp, **params))
            except Exception:
                results[(n, mname)] = float("nan")
    return results


def covered_pairs(kind, ts_metadata, metric_specs):
    """(target, metric, target_type, direction) pairs a model of this kind produces
        aka produce all pairs of ("col_n", "metric_a", "num/cat", "min/max")
    """
    pairs = []
    for mname, fn, applies, needs_insample, direction, params in metric_specs:
        if kind == "categorical" and applies != "categorical":
            continue # skip categorical if metric not applies
        targets = ts_metadata.numeric() if applies == "numeric" else ts_metadata.categorical()
        for t in targets:
            ttype = "categorical" if t.type == "cat" else "numeric"
            pairs.append((t.name, mname, ttype, direction))
    return pairs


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
    parser = argparse.ArgumentParser(description="Forecasting benchmark")
    parser.add_argument("--name", default=None, help="run name")
    args = parser.parse_args()

    cfg, methods_cfg, metrics_cfg = load_config()
    name = args.name or cfg.get("run_name", "test")
    run_dir = make_run_dir(name)
    write_run_config(run_dir, name, cfg)
    print(f"Run folder: {run_dir}")

    np.random.seed(cfg["seed"])
    datasets = load_datasets(os.path.join(ROOT, cfg["data_dir"]), cfg["datasets"])
    metric_specs = build_metrics(cfg["metrics"], metrics_cfg)
    horizons = cfg["horizons"]
    stride = cfg.get("stride", 1)
    plot_horizon = horizons[0]
    plots_dir = os.path.join(run_dir, "plots")

    log_rows = []
    for ds_name, bench_ts in datasets.items():
        series = bench_ts.series
        ts_metadata = bench_ts.ts_metadata
        print(f"\n| dataset: {ds_name} (len={len(series)}, num={ts_metadata.n_num}, cat={ts_metadata.n_cat}) |")

        models = build_models(cfg["models"], methods_cfg, cfg["n_epochs"], cfg["seed"],
                              cfg["use_gpu"], max(horizons))

        for m_name, model, kind, opts in models:
            pairs = covered_pairs(kind, ts_metadata, metric_specs)
            if not pairs:
                continue # model covers no target type on this dataset
            meta = {
                "run_id": os.path.basename(run_dir),
                "dataset": ds_name,
                "n_num": ts_metadata.n_num,
                "n_cat": ts_metadata.n_cat,
                "n_series": len(series),
                "model": m_name,
                "model_class": opts.get("class", type(model).__name__),
                "kind": kind,
                "supports_mv": opts.get("supports_mv"),
                "params": json.dumps(opts.get("params", {})),
                "params_hash": opts.get("params_hash", ""),
                "split": cfg["split"],
            }
            for h in horizons:
                t0 = time.perf_counter()
                try:
                    res = backtest(model, kind, bench_ts, cfg["split"], h, stride, opts)
                    if res is None:
                        continue
                    fc, groups, actual = res
                    metric_results = score(fc, groups, actual, ts_metadata, metric_specs)
                    seconds = time.perf_counter() - t0
                    status, error_msg, n_windows = "ok", "", len(fc)
                except Exception as e:
                    seconds = time.perf_counter() - t0
                    status, error_msg, n_windows, metric_results = "failed", str(e), 0, {}
                    print(f"  {m_name:22s} h={h:<3d} FAILED: {e}")

                row = {**meta,
                       "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
                       "horizon": h, "n_windows": n_windows, "seconds": round(seconds, 3),
                       "status": status, "error_msg": error_msg}
                for tname, mname, ttype, direction in pairs:
                    log_rows.append({**row, "target": tname, "target_type": ttype,
                                     "metric": mname, "direction": direction,
                                     "value": metric_results.get((tname, mname), np.nan)})

                if status == "ok":
                    shown = "  ".join(
                        f"{tn}/{mn}={metric_results.get((tn, mn), float('nan')):.3f}"
                        for tn, mn, *_ in pairs[:4])
                    print(f"  {m_name:22s} h={h:<3d} {shown}  ({seconds:.1f}s)")

                    # plots: numeric-only -> line plots; mixed -> per-target (line + class-timeline)
                    if h == plot_horizon and fc:
                        try:
                            if ts_metadata.n_cat == 0:
                                plot_point(plots_dir, ds_name, m_name, series, fc, cfg["split"])
                                plot_full(plots_dir, ds_name, m_name, series, fc, cfg["split"])
                            else:
                                plot_mixed(plots_dir, ds_name, m_name, actual, fc, groups, cfg["split"])
                        except Exception as e:
                            print(f"[plot skip] {m_name} h={h}: {e}")

    log_columns = ["run_id", 
                   "timestamp", 
                   "dataset", 
                   "n_num", 
                   "n_cat", 
                   "n_series",
                   "model", 
                   "model_class", 
                   "kind", 
                   "supports_mv", 
                   "params", 
                   "params_hash",
                   "split", 
                   "horizon", 
                   "n_windows", 
                   "seconds", 
                   "status", 
                   "error_msg",
                   "target", 
                   "target_type", 
                   "metric", 
                   "direction", 
                   "value"]
    results = pd.DataFrame(log_rows, columns=log_columns)
    results.to_csv(os.path.join(run_dir, "runs_log.csv"), index=False)

    run_table_scripts(run_dir, cfg.get("table_scripts"))
    print(f"\nSaved to {run_dir}/ (run_config.yaml, runs_log.csv, plots/ + table outputs)")


if __name__ == "__main__":
    main()
