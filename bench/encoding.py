import numpy as np
from darts import TimeSeries

# One-hot encoding (only encoding for now - TODO)
def encode(series, ts_metadata):
    """Return (wide_series, groups). Categorical channels -> one-hot | numerics unchanged"""
    vals = series.values()
    n = vals.shape[0]
    cols, names, groups = [], [], {}

    for t in ts_metadata.targets:
        if t.type == "num":
            groups[t.name] = {"type": "num", 
                              "cols": [len(cols)], 
                              "classes": None}
            cols.append(vals[:, t.channel])
            names.append(t.name)
        else:
            K = len(t.classes)
            start = len(cols)
            codes = vals[:, t.channel].astype(int)
            onehot = np.zeros((n, K), dtype=np.float32)
            valid = codes >= 0 # -1 == unknown/NaN -> all-zero row
            onehot[np.arange(n)[valid], codes[valid]] = 1.0
            for k in range(K):
                cols.append(onehot[:, k])
                names.append(f"{t.name}={t.classes[k]}")
            groups[t.name] = {"type": "cat", 
                              "cols": list(range(start, start + K)),
                              "classes": t.classes}

    wide = np.stack(cols, axis=1)
    return TimeSeries.from_values(wide, columns=names), groups
