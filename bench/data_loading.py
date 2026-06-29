import os

import numpy as np
import pandas as pd
from darts import TimeSeries

# TODO - this needs to be more general and the config setup is too manual (acceptable for now)
# TODO - expand to handle categorical vars
def load_datasets(data_dir, datasets):
    out = {}
    for name, spec in datasets.items():
        path = os.path.join(data_dir, spec["file"])
        if not os.path.exists(path):
            print(f"[skip] dataset {name}: {path} not found")
            continue

        df = pd.read_csv(path, header=0 if spec.get("header", True) else None)
        if spec.get("columns") is not None:
            df = df[spec["columns"]] # select by name or integer index
        df = df.select_dtypes("number") # numeric components only - fix
        if spec.get("limit"): # limit the ts if needed
            df = df.iloc[: spec["limit"]]

        # (n, 1) -> univariate, (n, k) -> multivariate
        out[name] = TimeSeries.from_values(df.values.astype(np.float32))

    return out
