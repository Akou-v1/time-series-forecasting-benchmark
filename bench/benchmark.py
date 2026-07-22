import argparse
import copy
import datetime
import importlib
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

from data_loading import load_datasets
from encoding import encode
from models import build_models
from metrics import build_metrics

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.abspath(__file__))


# load configs
def load_config(config_path, methods_path, metrics_path):
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    with open(methods_path) as f:
        methods_cfg = yaml.safe_load(f)
    with open(metrics_path) as f:
        metrics_cfg = yaml.safe_load(f)
    return cfg, methods_cfg, metrics_cfg

def make_run_dir(name):
    """ makes folder {name}_{number if already exists} """
    base = os.path.join(ROOT, "runs", name)
    run_dir, i = base, 1
    while os.path.exists(run_dir):
        run_dir, i = f"{base}_{i}", i + 1
    os.makedirs(os.path.join(run_dir, "plots"))
    return run_dir


def write_run_config(run_dir, name, cfg, config_files):
    """The full config as used, plus run name / time / config file paths"""
    info = {**cfg,
            "run_name": name,
            "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
            "config_files": config_files}
    with open(os.path.join(run_dir, "run_config.yaml"), "w") as f:
        yaml.safe_dump(info, f, sort_keys=False, default_flow_style=False)


# backtest
def _forecast(model, series, split, horizon, stride, opts):
    """Run the model's handler (see method_handlers.py), looping per component when no mv support"""
    handler = opts["handler"]

    if opts.get("supports_mv", True) or series.n_components == 1:
        return handler(model, series, split, horizon, stride, opts)

    per_component_fc = []
    for c in range(series.n_components):
        component = series.univariate_component(c)
        # fresh copy per component (deepcopy) so they don't carry trained weights from other models 
        per_component_fc.append(handler(copy.deepcopy(model), component, split, horizon, stride, opts))

    n_windows = len(per_component_fc[0])
    merged = []
    for w in range(n_windows):
        merged.append(concatenate([per_component_fc[c][w] for c in range(series.n_components)], axis="component"))
    return merged


def _channels(series, specs):
    """Sub-series with just these targets' channels"""
    parts = [series.univariate_component(t.channel) for t in specs]
    return parts[0] if len(parts) == 1 else concatenate(parts, axis="component")

# backtest single for numeric and categorical
def _backtest_numeric(model, bench_ts, split, horizon, stride, opts):
    """Backtest on the numeric channels only (targets + context) -> (fc, groups, series)"""
    num_specs = [t for t in bench_ts.ts_metadata.targets if t.type == "num"]
    if not num_specs:
        return None
    series = _channels(bench_ts.series, num_specs)
    fc = _forecast(model, series, split, horizon, stride, opts)
    groups = {t.name: {"type": "num", "cols": [i], "classes": None}
              for i, t in enumerate(num_specs)}
    return fc, groups, series


def _backtest_categorical(model, bench_ts, split, horizon, stride, opts):
    """Backtest on the categorical target channels as raw codes -> (fc, groups, series)"""
    cat_specs = bench_ts.ts_metadata.categorical() # scored targets only
    if not cat_specs:
        return None
    series = _channels(bench_ts.series, cat_specs)
    fc = _forecast(model, series, split, horizon, stride, opts)
    groups = {t.name: {"type": "catcode", "cols": [i], "classes": t.classes}
              for i, t in enumerate(cat_specs)}
    return fc, groups, series

# backtest hybrid
def _backtest_hybrid(bench_ts, split, horizon, stride, opts):
    """
    numeric channels -> numeric sub-model (_backtest_numeric),

    categorical target channels (raw codes) -> categorical sub-model (_backtest_categorical),

    (forecasts merged back into one series per window at the end)
    """
    num_model, _, num_opts = opts["components"]["numeric"]
    cat_model, _, cat_opts = opts["components"]["categorical"]

    num = _backtest_numeric(num_model, bench_ts, split, horizon, stride, num_opts)
    cat = _backtest_categorical(cat_model, bench_ts, split, horizon, stride, cat_opts)
    if num is None and cat is None:
        return None
    if cat is None:
        return num
    if num is None:
        return cat

    # stitch: cat group cols shift behind the numeric ones, windows merge per index
    num_fc, num_groups, num_series = num
    cat_fc, cat_groups, cat_series = cat
    base = num_series.n_components

    groups = dict(num_groups) # numeric cols stay
    for name, g in cat_groups.items():
        g = dict(g) # copy
        g["cols"] = [c + base for c in g["cols"]]
        groups[name] = g

    merged = [concatenate([num_fc[w], cat_fc[w]], axis="component") for w in range(len(num_fc))]
    
    return merged, groups, concatenate([num_series, cat_series], axis="component")


def backtest(model, kind, bench_ts, split, horizon, stride, opts):
    ts_metadata = bench_ts.ts_metadata
    supports = opts.get("type_supports", ["numerical"])

    # 0. hybrid -> "special" backtesting
    if kind == "hybrid":
        return _backtest_hybrid(bench_ts, split, horizon, stride, opts)

    # 1. [categorical] (raw integer code channels)
    if "numerical" not in supports:
        return _backtest_categorical(model, bench_ts, split, horizon, stride, opts)

    # 2. [numerical, categorical]
    if "categorical" in supports:
        num_specs = [t for t in ts_metadata.targets if t.type == "num"] # targets + context
        cat_specs = ts_metadata.categorical() # scored targets only
        if not num_specs and not cat_specs:
            return None

        mixed_series = _channels(bench_ts.series, num_specs + cat_specs)
        forecast = _forecast(model, mixed_series, split, horizon, stride, opts)
        
        # ex.
        # "temp":    {"type": "num", "cols": [1], "classes": None},
        # "weather": {"type": "cat", "cols": [2, 3, 4], "classes": ["clear","rain","snow"]},
        # numerical
        groups = {t.name: {"type": "num", 
                           "cols": [i], 
                           "classes": None} 
                           for i, t in enumerate(num_specs)}
        # categorical
        for j, t in enumerate(cat_specs):
            groups[t.name] = {"type": "catcode", 
                              "cols": [len(num_specs) + j],
                              "classes": t.classes
                              }
        return forecast, groups, mixed_series

    # 3. [numerical] | encode_categorical: True
    if opts.get("encode_categorical", True):
        wide_series, groups = encode(bench_ts.series, ts_metadata)
        forecast = _forecast(model, wide_series, split, horizon, stride, opts)
        return forecast, groups, wide_series

    # 4. [numerical] | encode_categorical: False
    return _backtest_numeric(model, bench_ts, split, horizon, stride, opts)


def _decode_codes(values, group):
    """Decode one window's predicted/actual values for a categorical target -> int codes."""
    if group["type"] == "cat": # one-hot block -> argmax
        return np.argmax(values[:, group["cols"]], axis=1)
    return np.rint(values[:, group["cols"][0]]).astype(int) # catcode -> round


def _num_metric(fn, actual_uni, pred_ts, insample, needs_insample, params):
    """One numeric metric call (over pred_ts, whatever its length), nan on failure."""
    try:
        if needs_insample:
            return float(fn(actual_uni, pred_ts, insample, **params))
        return float(fn(actual_uni, pred_ts, **params))
    except Exception:
        return np.nan


def score(fc, groups, actual, ts_metadata, metric_specs):
    """Returns (results, per_step):
      results   {(target, metric): value}     - aggregate over the whole horizon
      per_step  {(target, metric): [v1..vh]}  - the metric at each lead time 1..h
    num: per-window darts metric averaged over windows
    cat: predicted/actual codes pooled across windows
    """
    results, per_step = {}, {}
    # only score role="target" columns ("extra" ones are context, still in groups)
    scored = {t.name for t in ts_metadata.targets if t.role == "target"}
    num_targets = [n for n, g in groups.items() if g["type"] == "num" and n in scored]
    cat_targets = [n for n, g in groups.items() if g["type"] in ("cat", "catcode") and n in scored]
    h = len(fc[0]) if fc else 0

    num_vals = {n: {} for n in num_targets} # metric -> [per-window aggregate]
    num_step = {n: {} for n in num_targets} # metric -> [ [per-window] * h ]
    cat_true = {n: [] for n in cat_targets}
    cat_pred = {n: [] for n in cat_targets}
    cat_true_step = {n: [[] for _ in range(h)] for n in cat_targets}
    cat_pred_step = {n: [[] for _ in range(h)] for n in cat_targets}

    for w in fc:
        wv = w.values()
        av = actual.slice_intersect(w).values()
        for n in cat_targets:
            pc, tc = _decode_codes(wv, groups[n]), _decode_codes(av, groups[n])
            cat_pred[n].extend(pc.tolist())
            cat_true[n].extend(tc.tolist())
            for k in range(h):
                cat_pred_step[n][k].append(int(pc[k]))
                cat_true_step[n][k].append(int(tc[k]))
        for n in num_targets:
            col = groups[n]["cols"][0]
            pred_ts = w.univariate_component(col)
            actual_uni = actual.univariate_component(col)
            insample = actual_uni[: int(pred_ts.start_time())]
            for mname, fn, applies, needs_insample, direction, params in metric_specs:
                if applies != "numeric":
                    continue
                # aggregate: metric over the whole window
                num_vals[n].setdefault(mname, []).append(
                    _num_metric(fn, actual_uni, pred_ts, insample, needs_insample, params))
                # per step k: metric at that single forecast point (marginal).
                # in-sample metrics (MASE) need the in-sample up to that point (darts contiguity)
                steps = num_step[n].setdefault(mname, [[] for _ in range(h)])
                for k in range(h):
                    pk = pred_ts[k:k + 1]
                    ins_k = actual_uni[: int(pk.start_time())] if needs_insample else insample
                    steps[k].append(_num_metric(fn, actual_uni, pk, ins_k, needs_insample, params))

    for n in num_targets:
        for mname, vals in num_vals[n].items():
            results[(n, mname)] = float(np.nanmean(vals)) if vals else float("nan")
            per_step[(n, mname)] = [float(np.nanmean(s)) if s else float("nan")
                                    for s in num_step[n][mname]]

    for n in cat_targets:
        yt, yp = np.array(cat_true[n]), np.array(cat_pred[n])
        for mname, fn, applies, needs_insample, direction, params in metric_specs:
            if applies != "categorical":
                continue
            try:
                results[(n, mname)] = float(fn(yt, yp, **params))
            except Exception:
                results[(n, mname)] = float("nan")
            # per step: metric pooled at each lead time
            step_vals = []
            for k in range(h):
                try:
                    step_vals.append(float(fn(np.array(cat_true_step[n][k]),
                                              np.array(cat_pred_step[n][k]), **params)))
                except Exception:
                    step_vals.append(float("nan"))
            per_step[(n, mname)] = step_vals

    return results, per_step


# raw forecasts dump-----------------------------
FC_COLUMNS = ["dataset", "model", "run_id", "horizon", "target", "target_type",
              "window", "origin_idx",
              "y_true", "y_pred", "y_true_full", "y_pred_full",
              "y_true_code", "y_pred_code", "y_true_code_full", "y_pred_code_full"]


def _label(classes, code):
    """Integer code -> class label, or "" if the code is out of range."""
    return classes[code] if 0 <= code < len(classes) else ""


def raw_forecasts(fc, groups, actual, meta, scored):
    """Makes forecasts.csv, raw forecasts for 1..h and h value"""
    rows = []
    for window_idx, window in enumerate(fc):
        pred = window.values()
        true = actual.slice_intersect(window).values()
        origin_idx = int(window.start_time()) - 1 # last observed point before the window

        for name, group in groups.items():
            if name not in scored: # skip context ("extra") channels
                continue
            base = {**meta, "target": name, "window": window_idx, "origin_idx": origin_idx}

            if group["type"] == "num":
                col = group["cols"][0]
                y_pred_full = pred[:, col].tolist()
                y_true_full = true[:, col].tolist()
                rows.append({**base, "target_type": "num",
                             "y_pred": y_pred_full[-1], "y_true": y_true_full[-1],
                             "y_pred_full": json.dumps(y_pred_full),
                             "y_true_full": json.dumps(y_true_full)})
            else: # "cat" (one-hot block) or "catcode" (raw code channel)
                classes = group["classes"]
                pred_codes = [int(c) for c in _decode_codes(pred, group)]
                true_codes = [int(c) for c in _decode_codes(true, group)]
                pred_labels = [_label(classes, c) for c in pred_codes]
                true_labels = [_label(classes, c) for c in true_codes]
                rows.append({**base, "target_type": "cat",
                             "y_pred": pred_labels[-1], "y_true": true_labels[-1],
                             "y_pred_code": pred_codes[-1], "y_true_code": true_codes[-1],
                             "y_pred_full": json.dumps(pred_labels),
                             "y_true_full": json.dumps(true_labels),
                             "y_pred_code_full": json.dumps(pred_codes),
                             "y_true_code_full": json.dumps(true_codes)})
    return rows


def covered_pairs(type_supports, encode_categorical, ts_metadata, metric_specs):
    """
    (target, metric, target_type, direction) pairs a model produces.

    Creates all the possible/applicable (column, metric) pairs - simplified
    
    ex.
    LSTM  (type_supports=[numerical], encode_categorical=True) ->
        [("count",   "MASE",     "numeric",     "min"),
         ("temp",    "MASE",     "numeric",     "min"),
         ("weather", "accuracy", "categorical", "max")]

    FirstOrderMarkov  (type_supports=[categorical], encode_categorical=True) ->
        [("weather", "accuracy", "categorical", "max")]

    """
    # define covers types based on options 
    covers_num = "numerical" in type_supports
    covers_cat = "categorical" in type_supports or (covers_num and encode_categorical)

    pairs = []
    # loop over metric, over target columns
    for mname, fn, applies, needs_insample, direction, params in metric_specs:
        if applies == "numeric" and not covers_num:
            continue
        if applies == "categorical" and not covers_cat:
            continue
        targets = ts_metadata.numeric() if applies == "numeric" else ts_metadata.categorical()
        for t in targets:
            ttype = "categorical" if t.type == "cat" else "numeric"
            pairs.append((t.name, mname, ttype, direction))
    return pairs


def build_plot_scripts(names):
    """plot() functions from plotting_scripts/{name} from table_scripts"""
    fns = []
    for fname in names or []:
        mod_name = fname[:-3] if fname.endswith(".py") else fname
        try:
            mod = importlib.import_module(f"plotting_scripts.{mod_name}")
            fns.append(mod.plot)
        except Exception as e:
            print(f"[plot skip] {fname}: {e}")
    return fns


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
    parser.add_argument("--config", default=os.path.join(ROOT, "configs/config.yaml"),
                        help="run config yaml")
    parser.add_argument("--methods_config", default=os.path.join(ROOT, "configs/methods_config.yaml"),
                        help="methods config yaml")
    parser.add_argument("--metrics_config", default=os.path.join(ROOT, "configs/metrics_config.yaml"),
                        help="metrics config yaml")
    args = parser.parse_args()

    cfg, methods_cfg, metrics_cfg = load_config(args.config, args.methods_config, args.metrics_config)
    config_files = {
        "config": os.path.abspath(args.config),
        "methods_config": os.path.abspath(args.methods_config),
        "metrics_config": os.path.abspath(args.metrics_config),
    }
    name = args.name or cfg.get("run_name", "test")
    run_dir = make_run_dir(name)
    write_run_config(run_dir, name, cfg, config_files)
    print(f"Run folder: {run_dir}")

    np.random.seed(cfg["seed"])
    datasets = load_datasets(os.path.join(ROOT, cfg["data_dir"]), cfg["datasets"])
    metric_specs = build_metrics(cfg["metrics"], metrics_cfg)
    plot_scripts = build_plot_scripts(cfg.get("plotting_scripts"))
    horizons = cfg["horizons"]
    stride = cfg.get("stride", 1)
    plot_horizon = horizons[0] # plot only for the first horizon (TODO maybe change)
    plots_dir = os.path.join(run_dir, "plots")
    save_fc = cfg.get("save_forecasts", False) # dump raw historical forecasts -> forecasts.csv

    log_rows = []
    fc_rows = []
    for ds_name, bench_ts in datasets.items():
        series = bench_ts.series
        ts_metadata = bench_ts.ts_metadata
        print(f"\n| dataset: {ds_name} (len={len(series)}, num={ts_metadata.n_num}, cat={ts_metadata.n_cat}) |")

        # models are rebuilt for every horizon (kinda wasteful on some models TODO)
        for h in horizons:
            models = build_models(cfg["models"],
                                  methods_cfg,
                                  cfg["n_epochs"],
                                  cfg["seed"],
                                  cfg["use_gpu"],
                                  max(horizons) # put out_len as max(horizons) - could lead to some worse results for methods that have different values predicted at horizon k using out_len = k or h (where h > k)
                                  )

            for m_name, model, kind, opts in models:
                # get type vars
                type_supports = opts.get("type_supports", ["numerical"])
                encode_categorical = opts.get("encode_categorical", True)
                
                # get pairs 
                pairs = covered_pairs(type_supports, encode_categorical, ts_metadata, metric_specs)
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
                    "type_supports": "+".join(type_supports),
                    "encode_categorical": opts.get("encode_categorical"),
                    "handler_args": json.dumps(opts.get("handler_args", {})),
                    "supports_mv": opts.get("supports_mv"),
                    "params": json.dumps(opts.get("params", {})),
                    "split": cfg["split"],
                }

                # Backtest Area 
                t0 = time.perf_counter()
                try:
                    res = backtest(model, kind, bench_ts, cfg["split"], h, stride, opts)
                    if res is None:
                        continue
                    fc, groups, actual = res
                    metric_results, per_step_results = score(fc, groups, actual, ts_metadata, metric_specs)
                    seconds = time.perf_counter() - t0
                    status, error_msg, n_windows = "ok", "", len(fc)
                except Exception as e:
                    seconds = time.perf_counter() - t0
                    status, error_msg, n_windows = "failed", str(e), 0
                    metric_results, per_step_results = {}, {}
                    print(f"  {m_name:22s} h={h:<3d} FAILED: {e}")

                row = {**meta,
                       "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
                       "horizon": h, 
                       "n_windows": n_windows, ""
                       "seconds": round(seconds, 3),
                       "status": status, 
                       "error_msg": error_msg}
                
                evaluated = {t.name for t in ts_metadata.targets if t.evaluate}

                for tname, mname, ttype, direction in pairs:
                    log_rows.append({**row,
                                     "target": tname,
                                     "target_type": ttype,
                                     "metric": mname,
                                     "direction": direction,
                                     "evaluated": tname in evaluated,
                                     "value": metric_results.get((tname, mname), np.nan),
                                     "values_per_step": json.dumps(per_step_results.get((tname, mname), []))})

                if status == "ok":
                    shown = "  ".join(
                        f"{tn}/{mn}={metric_results.get((tn, mn), float('nan')):.3f}"
                        for tn, mn, *_ in pairs[:4])
                    print(f"  {m_name:22s} h={h:<3d} {shown}  ({seconds:.1f}s)")

                    # raw forecasts dump: one row per (target, window), scored targets only
                    if save_fc and fc:
                        scored = {t.name for t in ts_metadata.targets if t.role == "target"}
                        fc_meta = {"dataset": ds_name, "model": m_name,
                                   "run_id": os.path.basename(run_dir), "horizon": h}
                        fc_rows.extend(raw_forecasts(fc, groups, actual, fc_meta, scored))

                    # plots: every plotting script from the config, on the scored targets only
                    if h == plot_horizon and fc and plot_scripts:
                        target_names = {t.name for t in ts_metadata.targets if t.role == "target"}
                        plot_groups = {n: g for n, g in groups.items() if n in target_names}
                        for plot_fn in plot_scripts:
                            try:
                                plot_fn(plots_dir, ds_name, m_name, actual, fc, plot_groups, cfg["split"])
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
                   "type_supports",
                   "encode_categorical",
                   "handler_args",
                   "supports_mv",
                   "params",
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
                   "evaluated",
                   "value",
                   "values_per_step"]
    results = pd.DataFrame(log_rows, columns=log_columns)
    results.to_csv(os.path.join(run_dir, "runs_log.csv"), index=False)

    if save_fc:
        forecasts = pd.DataFrame(fc_rows, columns=FC_COLUMNS)
        forecasts.to_csv(os.path.join(run_dir, "forecasts.csv"), index=False)
        print(f"Saved {len(forecasts)} forecast rows to forecasts.csv")

    run_table_scripts(run_dir, cfg.get("table_scripts"))
    print(f"\nSaved to {run_dir}/ (run_config.yaml, runs_log.csv, plots/ + table outputs)")


if __name__ == "__main__":
    main()
