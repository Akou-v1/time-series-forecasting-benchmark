import os
import sys
import json

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

def _curve(arrs, H):
    """mean over rows of the length-H marginal arrays"""
    good = [a for a in arrs if len(a) == H]
    if not good:
        return None
    return np.nanmean(np.array(good, dtype=float), axis=0)


def build(df, out_dir):
    df = df[df["status"] == "ok"].copy()
    if "evaluated" in df.columns:
        df = df[df["evaluated"]]
    if df.empty or "values_per_step" not in df.columns:
        return
    df["ps"] = df["values_per_step"].apply(lambda s: json.loads(s) if isinstance(s, str) and s else [])
    os.makedirs(out_dir, exist_ok=True)

    for metric in dict.fromkeys(df["metric"]):
        sub = df[df["metric"] == metric]
        H = int(sub["horizon"].max()) # use the longest curves
        sub = sub[sub["horizon"] == H]
        if sub.empty:
            continue

        fig, ax = plt.subplots(figsize=(8, 5))
        for model in dict.fromkeys(sub["model"]):
            curve = _curve(list(sub[sub["model"] == model]["ps"]), H)
            if curve is not None:
                ax.plot(range(1, H + 1), curve, marker="o", ms=3, lw=1.3, label=model)
        ax.set_xlabel("forecast horizon (step)")
        ax.set_ylabel(metric)
        ax.set_title(f"{metric} vs forecast horizon (per-step, avg over datasets/targets)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7, loc="best")
        fig.tight_layout()
        out = os.path.join(out_dir, f"{metric}.png")
        fig.savefig(out, dpi=120)
        plt.close(fig)
        print(f"wrote {out}")


def main():
    run_dir = sys.argv[1]
    df = pd.read_csv(os.path.join(run_dir, "runs_log.csv"))
    build(df, os.path.join(run_dir, "plots", "horizons"))


if __name__ == "__main__":
    main()
