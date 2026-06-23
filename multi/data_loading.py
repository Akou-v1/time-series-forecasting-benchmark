import os

import numpy as np
import pandas as pd
from darts import TimeSeries


def load_datasets(data_dir, datasets):
    out = {}
    for name, spec in datasets.items():
        path = os.path.join(data_dir, spec["file"])
        if not os.path.exists(path):
            print(f"  [skip] dataset {name}: {path} not found")
            continue

        df = pd.read_csv(path, header=0 if spec.get("header", True) else None)
        if spec.get("columns") is not None:
            df = df[spec["columns"]] # select by name or integer index
        df = df.select_dtypes("number") # numeric components only
        if spec.get("limit"): # limit the ts if needed
            df = df.iloc[: spec["limit"]]

        series = TimeSeries.from_values(df.values.astype(np.float32))
        # multivariate track: skip anything that didn't resolve to >= 2 components
        if series.n_components < 2:
            print(f"  [skip] dataset {name}: only {series.n_components} numeric "
                  f"component(s) -- the multi track needs multivariate series")
            continue

        out[name] = series

    return out
