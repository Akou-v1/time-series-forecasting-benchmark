import argparse
import os

import numpy as np
import pandas as pd

# synthetic sanity-check data with KNOWN generating processes, so we can verify
# models recover the structure. default out: data/synthetic_multi (override with -o)
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "synthetic_multi")

parser = argparse.ArgumentParser(description="Generate synthetic")
parser.add_argument("-o", default=OUT_DIR, help="output folder")
parser.add_argument("-n", type=int, default=6000, help="length of each series")
args = parser.parse_args()
out_dir = args.o

L = args.n
rng = np.random.default_rng(1)
dates = pd.date_range("2000-01-01", periods=L, freq="D")
os.makedirs(out_dir, exist_ok=True)


def noise(sigma=0.1):
    return rng.normal(0, sigma, L)


def triangle(period):
    return (2 / np.pi) * np.arcsin(np.sin(2 * np.pi * np.arange(L) / period))


def write(name, components):
    path = os.path.join(out_dir, name)
    pd.DataFrame({"date": dates, **components}).to_csv(path, index=False, float_format="%.6f")
    print(f"wrote {path} ({len(components)} components, {L} rows)")


# 1. three phase-shifted cosines (independent-ish, all periodic)
t = np.arange(L)
write("cosines.csv", {
    f"cos_{i}": np.cos(2 * np.pi * t / 50 + phi) + noise(0.05)
    for i, phi in enumerate([0.0, 2 * np.pi / 3, 4 * np.pi / 3])
})

# 2. linear autoregressive system with cross-dependencies
#    x1 = 0.8*x1[t-1] + e1 ; x2 = 2*x1 + e2 ; x3 = x1[t-1] + x2[t-1] + e3
n1, n2, n3 = noise(), noise(), noise()
x1 = np.zeros(L)
for i in range(1, L):
    x1[i] = 0.8 * x1[i - 1] + n1[i]
x2 = 2 * x1 + n2
x3 = np.zeros(L)
x3[1:] = x1[:-1] + x2[:-1] + n3[1:]
write("var_linear.csv", {"x1": x1, "x2": x2, "x3": x3})

# 3. sine-driven chain of dependencies (with noise)
#    x1 = sin(2pi t/24)+e1 ; x2 = 2*x1+e2 ; x3 = x2[t-1]+e3 ; x4 = x1 + x3 + e4
def sine_chain(noisy):
    e = noise if noisy else (lambda: np.zeros(L))
    x1 = np.sin(2 * np.pi * t / 24) + e()
    x2 = 2 * x1 + e()
    x3 = np.zeros(L)
    x3[1:] = x2[:-1] + e()[1:]
    x4 = x1 + x3 + e()
    return {"x1": x1, "x2": x2, "x3": x3, "x4": x4}

write("sine_chain.csv", sine_chain(noisy=True))

# 4. same generating process, no noise (perfectly deterministic)
write("sine_chain_clean.csv", sine_chain(noisy=False))

# 5. numerical <-> categorical feedback system
#    num1 = triangle + e1
#    category1 = UP if num1 >= 0 else DOWN
#    num2 moves up when UP, down when DOWN (i.e. accumulates num1) -> bounded wave
#    category2 = High if num2 >= midpoint else Low
num1 = triangle(50) + noise()
category1 = np.where(num1 >= 0, "UP", "DOWN")
num2 = np.cumsum(num1)
thr = (num2.min() + num2.max()) / 2
category2 = np.where(num2 >= thr, "High", "Low")
write("feedback_mixed.csv", {
    "num1": num1, "category1": category1, "num2": num2, "category2": category2,
})
