import os
import sys
import json
import math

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


def _grid(n):
    """(nrows, ncols) for n subplots: 2 columns up to 4 targets, else 3"""
    ncols = 2 if n <= 4 else 3
    nrows = math.ceil(n / ncols)
    return nrows, ncols


def build(df, out_dir):
    df = df[df["status"] == "ok"].copy()
    if "evaluated" in df.columns:
        df = df[df["evaluated"]]
    if df.empty or "values_per_step" not in df.columns:
        return
    df["ps"] = df["values_per_step"].apply(lambda s: json.loads(s) if isinstance(s, str) and s else [])

    # one png per (dataset, metric): a subplot per column (target), a line per model
    for dataset in dict.fromkeys(df["dataset"]):
        dsub = df[df["dataset"] == dataset]
        # stable colour per model so a model looks the same across all subplots
        models = list(dict.fromkeys(dsub["model"]))
        colors = {m: c for m, c in zip(models, plt.cm.tab20(np.linspace(0, 1, max(len(models), 1))))}
        ds_dir = os.path.join(out_dir, dataset)

        for metric in dict.fromkeys(dsub["metric"]):
            msub = dsub[dsub["metric"] == metric]
            H = int(msub["horizon"].max())  # use the longest curves
            msub = msub[msub["horizon"] == H]
            targets = [t for t in dict.fromkeys(msub["target"])
                       if _curve(list(msub[msub["target"] == t]["ps"]), H) is not None]
            if not targets:
                continue

            nrows, ncols = _grid(len(targets))
            fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 3.6 * nrows),
                                     squeeze=False)
            axes = axes.ravel()
            handles = {}  # label -> handle, deduped for one shared legend
            for ax, target in zip(axes, targets):
                tsub = msub[msub["target"] == target]
                for model in dict.fromkeys(tsub["model"]):
                    curve = _curve(list(tsub[tsub["model"] == model]["ps"]), H)
                    if curve is None:
                        continue
                    (line,) = ax.plot(range(1, H + 1), curve, marker="o", ms=3, lw=1.3,
                                      color=colors[model], label=model)
                    handles.setdefault(model, line)
                ax.set_title(target, fontsize=10)
                ax.set_xlabel("forecast horizon (step)")
                ax.set_ylabel(metric)
                ax.grid(True, alpha=0.3)
            for ax in axes[len(targets):]:  # hide unused cells
                ax.set_visible(False)

            fig.suptitle(f"{dataset} - {metric} (per-step, per column)", fontsize=12)
            fig.legend(handles.values(), handles.keys(), fontsize=7,
                       loc="lower center", ncol=min(len(handles), 6))
            fig.tight_layout(rect=(0, 0.06, 1, 0.97))
            os.makedirs(ds_dir, exist_ok=True)
            out = os.path.join(ds_dir, f"{metric}.png")
            fig.savefig(out, dpi=120)
            plt.close(fig)
            print(f"wrote {out}")


def main():
    run_dir = sys.argv[1]
    df = pd.read_csv(os.path.join(run_dir, "runs_log.csv"))
    build(df, os.path.join(run_dir, "plots", "horizons_per_col"))


if __name__ == "__main__":
    main()
