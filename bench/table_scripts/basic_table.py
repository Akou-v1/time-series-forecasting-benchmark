import os
import sys

import pandas as pd


# x: models | y: datasets
def _pivot_to_md(pivot):
    cols = [str(c) for c in pivot.columns]
    header = "| model | " + " | ".join(cols) + " |"
    sep = "|" + "---|" * (len(cols) + 1)
    lines = [header, sep]
    best = {c: pivot[c].min(skipna=True) for c in pivot.columns} # assume lower is better (leave as is for now )
    for model, row in pivot.iterrows():
        cells = []
        for c in pivot.columns:
            v = row[c]
            if pd.isna(v):
                cells.append("")
            elif pd.notna(best[c]) and v == best[c]:
                cells.append(f"**{v:.4f}**") # best value
            else:
                cells.append(f"{v:.4f}")
        lines.append(f"| {model} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def build_md(df):
    metrics = list(dict.fromkeys(df["metric"]))
    horizons = list(dict.fromkeys(df["horizon"]))

    lines = ["# Benchmark results", ""]
    for h in horizons:
        for metric in metrics:
            sub = df[(df["horizon"] == h) & (df["metric"] == metric)]
            pivot = sub.pivot(index="model", columns="dataset", values="value")
            lines.append(f"## {metric} (horizon = {h})")
            lines.append("")
            lines.append(_pivot_to_md(pivot))
            lines.append("")
    return "\n".join(lines)


def main():
    # python table_scripts/basic_table.py {run_dir}
    run_dir = sys.argv[1]
    df = pd.read_csv(os.path.join(run_dir, "runs_log.csv"))
    out = os.path.join(run_dir, "results.md")
    with open(out, "w") as f:
        f.write(build_md(df))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
