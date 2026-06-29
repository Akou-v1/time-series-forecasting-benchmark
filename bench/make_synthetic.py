import argparse
import os

import numpy as np
import pandas as pd

# default: write into data/ dir (override with -o)
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "synthetic_multi")

parser = argparse.ArgumentParser(description="Generate synthetic")
parser.add_argument("-o", default=OUT_DIR, help="output folder")
args = parser.parse_args()
out_dir = args.o

t = np.arange(1000)
rng = np.random.default_rng(1)
dates = pd.date_range("2000-01-01", periods=1000, freq="D")
os.makedirs(out_dir, exist_ok=True)


def write(name, components):
    path = os.path.join(out_dir, name)
    pd.DataFrame({"date": dates, **components}).to_csv(path, index=False, float_format="%.6f")
    print(f"wrote {path} ({len(components)} components)")


# cosines
cosines = {
    f"cos_{i}": 1.0 * np.cos(2 * np.pi * t / 50 + phi) + rng.normal(0, 0.05, 1000)
    for i, phi in enumerate([0.0, 2 * np.pi / 3, 4 * np.pi / 3])
}
write("cosines.csv", cosines)

# triangle
triangle = (2 / np.pi) * np.arcsin(np.sin(2 * np.pi * t / 50))
shapes = {
    "x": triangle,
    "y": triangle + np.sin(2 * np.pi * t / 50) + rng.normal(0, 0.05, 1000),
    "z": triangle + np.sign(np.sin(2 * np.pi * t / 50)),
}
write("triangle.csv", shapes)
