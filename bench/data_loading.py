import os

import numpy as np
import pandas as pd
from darts import TimeSeries

from metadata_ts import TargetSpec, MetadataTS, BenchTS

CAT_NONE = "BENCH_TS_NONE_VALUE" # what missing categorical cells are replaced with


def _roles(spec, available):
    """
    targets: ... -> which columns get scored
    used -> 'target' | unused -> 'extra'
    No targets key -> all of them.
    """
    wanted = spec.get("targets")
    if wanted is None:
        return {c: "target" for c in available}
    unknown = [t for t in wanted if t not in available]
    if unknown:
        raise ValueError(f"targets {unknown} not in columns {list(available)}")
    return {c: ("target" if c in wanted else "extra") for c in available}


def _mixed(df, spec):
    """Main datapath: cols are a {name: 'num'|'cat'} dict"""
    cols = spec["columns"]

    # keep timestamps in case
    time_col = spec.get("time")
    time_index = df[time_col].to_numpy() if time_col and time_col in df.columns else None

    # get rows[:limit]
    df = df[list(cols)]
    if spec.get("limit"):
        df = df.iloc[: spec["limit"]]
        if time_index is not None:
            time_index = time_index[: spec["limit"]]

    # [ numerical | categorical ]
    order = [c for c in cols if cols[c] == "num"] + [c for c in cols if cols[c] == "cat"]
    roles = _roles(spec, order) # tag them

    # evaluate: which targets enter the table averages (no key -> all targets)
    wanted_eval = spec.get("evaluate")
    if wanted_eval is not None:
        not_targets = [t for t in wanted_eval if roles.get(t) != "target"]
        if not_targets:
            raise ValueError(f"evaluate {not_targets} must be target columns")

    columns, targets = [], []
    for ch, c in enumerate(order):
        evaluate = roles[c] == "target" and (wanted_eval is None or c in wanted_eval)
        if cols[c] == "num":
            columns.append(df[c].to_numpy(dtype=np.float32))
            targets.append(TargetSpec(name=c, type="num", channel=ch, role=roles[c],
                                      evaluate=evaluate))
        else:
            col = df[c]
            if (col == CAT_NONE).any(): # the sentinel must never be a real value
                raise ValueError(f"column '{c}' already contains {CAT_NONE!r}")
            n_missing = int(col.isna().sum())
            if n_missing:
                print(f"[warn] {c}: {n_missing} missing values -> {CAT_NONE}")
                col = col.fillna(CAT_NONE) # becomes a normal class, same for every model
            codes, uniques = pd.factorize(col)
            columns.append(codes.astype(np.float32))
            targets.append(TargetSpec(name=c, type="cat", channel=ch, role=roles[c],
                                      evaluate=evaluate,
                                      classes=[str(u) for u in uniques])) # extra for cat, put unique labels

    values = np.stack(columns, axis=1)
    series = TimeSeries.from_values(values, columns=order)
    return BenchTS(series=series, ts_metadata=MetadataTS(targets), time_index=time_index) # final benchmark Time Series data format 


def _numeric_only(df, spec):
    """
    kept for old format (don't need to name all columns num: ...)
    and then calls _mixed()
    """
    if spec.get("columns") is not None:
        df = df[spec["columns"]] # select by name or integer index
    df = df.select_dtypes("number")
    df.columns = [str(c) for c in df.columns]

    spec = {**spec, "columns": {c: "num" for c in df.columns}}
    if spec.get("targets") is not None:
        spec["targets"] = [str(t) for t in spec["targets"]]
    if spec.get("evaluate") is not None:
        spec["evaluate"] = [str(t) for t in spec["evaluate"]]
    return _mixed(df, spec)


def load_datasets(data_dir, datasets):
    out = {}
    for name, spec in datasets.items():
        path = os.path.join(data_dir, spec["file"])
        if not os.path.exists(path):
            print(f"[skip] dataset {name}: {path} not found")
            continue

        df = pd.read_csv(path, header=0 if spec.get("header", True) else None)
        mixed = isinstance(spec.get("columns"), dict)
        out[name] = _mixed(df, spec) if mixed else _numeric_only(df, spec)

    return out
