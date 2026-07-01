import os

import numpy as np
import pandas as pd
from darts import TimeSeries

from metadata_ts import TargetSpec, MetadataTS, BenchTS

def _old_numeric(df, spec):
    """Old behaviour: select numeric columns, build a univariate/multivariate series."""
    if spec.get("columns") is not None:
        df = df[spec["columns"]] # select by name or integer index
    df = df.select_dtypes("number") # numeric components only
    if spec.get("limit"):
        df = df.iloc[: spec["limit"]]
    series = TimeSeries.from_values(df.values.astype(np.float32))
    targets = [TargetSpec(name=str(c), type="num", channel=i)
               for i, c in enumerate(series.components)]
    return BenchTS(name="", series=series, ts_metadata=MetadataTS(targets))


def _mixed(df, spec):
    """Mixed path cols are {name: 'num'|'cat'} dict"""
    cols = spec["columns"]

    # keep timestamps in case
    time_col = spec.get("time")
    time_index = df[time_col].to_numpy() if time_col and time_col in df.columns else None

    df = df[list(cols)]
    if spec.get("limit"):
        df = df.iloc[: spec["limit"]]
        if time_index is not None:
            time_index = time_index[: spec["limit"]]

    # [ numerical | categorical ]
    order = [c for c in cols if cols[c] == "num"] + [c for c in cols if cols[c] == "cat"]

    columns, targets = [], []
    for ch, c in enumerate(order):
        if cols[c] == "num":
            columns.append(df[c].to_numpy(dtype=np.float32))
            targets.append(TargetSpec(name=c, type="num", channel=ch))
        else:
            codes, uniques = pd.factorize(df[c]) # int codes (-1 for NaN)
            columns.append(codes.astype(np.float32))
            targets.append(TargetSpec(name=c, type="cat", channel=ch, classes=[str(u) for u in uniques]))

    values = np.stack(columns, axis=1)
    series = TimeSeries.from_values(values, columns=order)
    return BenchTS(name="", series=series, ts_metadata=MetadataTS(targets), time_index=time_index)


def load_datasets(data_dir, datasets):
    out = {}
    for name, spec in datasets.items():
        path = os.path.join(data_dir, spec["file"])
        if not os.path.exists(path):
            print(f"[skip] dataset {name}: {path} not found")
            continue

        df = pd.read_csv(path, header=0 if spec.get("header", True) else None)
        mixed = isinstance(spec.get("columns"), dict)
        bench_ts = _mixed(df, spec) if mixed else _old_numeric(df, spec)
        bench_ts.name = name
        out[name] = bench_ts

    return out
