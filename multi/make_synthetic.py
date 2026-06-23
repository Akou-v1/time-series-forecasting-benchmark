import os

import numpy as np
import pandas as pd

# write into the shared data/ dir regardless of the current working directory
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "synthetic_multi")
N = 1000        # number of points
PERIOD = 50     # cycle length
AMPLITUDE = 1.0
NOISE = 0.05    # observation noise std (keeps it realistic + numerically well-posed)
SEED = 1
PHASES = [0.0, 2 * np.pi / 3, 4 * np.pi / 3]  # phase-shifted cosines (k components)

t = np.arange(N)
rng = np.random.default_rng(SEED)

# one multivariate dataset: k cosines sharing a period, offset in phase, + light noise.
# (a noiseless series is degenerate for MLE-based models like VARIMA.)
cosines = {
    f"cos_{i}": AMPLITUDE * np.cos(2 * np.pi * t / PERIOD + phi) + rng.normal(0, NOISE, N)
    for i, phi in enumerate(PHASES)
}

os.makedirs(OUT_DIR, exist_ok=True)
dates = pd.date_range("2000-01-01", periods=N, freq="D")
path = os.path.join(OUT_DIR, "cosines.csv")
pd.DataFrame({"date": dates, **cosines}).to_csv(path, index=False, float_format="%.6f")
print(f"wrote {path} ({len(cosines)} components)")
