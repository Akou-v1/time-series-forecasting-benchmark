import os

import numpy as np
import pandas as pd

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "synthetic")
N = 1000        # number of points
PERIOD = 50     # cycle length
AMPLITUDE = 1.0
SLOPE = 0.01    # trend for sin + x

t = np.arange(N)

series = {
    "sin": AMPLITUDE * np.sin(2 * np.pi * t / PERIOD),
    "triangle": AMPLITUDE * (2 * np.abs(2 * ((t / PERIOD) % 1) - 1) - 1),
    "sin_trend": AMPLITUDE * np.sin(2 * np.pi * t / PERIOD) + SLOPE * t,
}

os.makedirs(OUT_DIR, exist_ok=True)
dates = pd.date_range("2000-01-01", periods=N, freq="D")
for name, values in series.items():
    path = os.path.join(OUT_DIR, f"{name}.csv")
    pd.DataFrame({"date": dates, "value": values}).to_csv(path, index=False, float_format="%.6f")
    print(f"wrote {path}")
