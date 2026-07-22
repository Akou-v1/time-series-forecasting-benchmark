import os
import sys
import json

import numpy as np
import pandas as pd

def _rows(sub, H):
    """{model: [m1..mH, cumul]} averaged over datasets/targets"""
    out = {}
    for model in dict.fromkeys(sub["model"]):
        ms = sub[sub["model"] == model]
        arrs = [a for a in ms["ps"] if len(a) == H]
        curve = list(np.nanmean(np.array(arrs, dtype=float), axis=0)) if arrs else [np.nan] * H
        cumul = float(np.nanmean(ms["value"]))
        out[model] = curve + [cumul]
    return out


def _table(rows, cols, direction):
    best = {}
    for j in range(len(cols)):
        vals = [r[j] for r in rows.values() if not (isinstance(r[j], float) and np.isnan(r[j]))]
        if vals:
            best[j] = max(vals) if direction == "max" else min(vals)
    lines = ["| model | " + " | ".join(cols) + " |", "|" + "---|" * (len(cols) + 1)]
    for model, vals in rows.items():
        cells = []
        for j, v in enumerate(vals):
            if isinstance(v, float) and np.isnan(v):
                cells.append("")
            elif j in best and v == best[j]:
                cells.append(f"**{v:.3f}**")
            else:
                cells.append(f"{v:.3f}")
        lines.append(f"| {model} | " + " | ".join(cells) + " |")
    return lines


def build_md(df):
    df = df[df["status"] == "ok"].copy()
    if "evaluated" in df.columns:
        df = df[df["evaluated"]]
    if df.empty or "values_per_step" not in df.columns:
        return "# Results per horizon\n\n(no successful runs)\n"
    df["ps"] = df["values_per_step"].apply(lambda s: json.loads(s) if isinstance(s, str) and s else [])

    lines = ["# Results per horizon", "",
             "Marginal error at each lead time (h=1..H), plus the cumulative aggregate (cumul).", ""]
    for metric in dict.fromkeys(df["metric"]):
        msub = df[df["metric"] == metric]
        direction = msub["direction"].iloc[0]
        for H in sorted(msub["horizon"].unique()):
            sub = msub[msub["horizon"] == H]
            rows = _rows(sub, int(H))
            cols = [f"h={k}" for k in range(1, int(H) + 1)] + ["cumul"]
            lines.append(f"## {metric} (horizon {H})")
            lines.append("")
            lines.extend(_table(rows, cols, direction))
            lines.append("")
    return "\n".join(lines)


def main():
    run_dir = sys.argv[1]
    df = pd.read_csv(os.path.join(run_dir, "runs_log.csv"))
    out = os.path.join(run_dir, "results_horizons.md")
    with open(out, "w") as f:
        f.write(build_md(df))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
