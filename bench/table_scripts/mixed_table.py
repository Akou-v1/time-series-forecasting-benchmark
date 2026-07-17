import os
import sys

import pandas as pd


def _table(sub):
    pivot = sub.pivot_table(index="model", columns=["dataset", "metric"], values="value")
    dirs = {(r.dataset, r.metric): r.direction for r in sub.itertuples()}
    cols = list(pivot.columns)
    best = {c: (pivot[c].max(skipna=True) if dirs.get(c, "min") == "max"
                else pivot[c].min(skipna=True)) for c in cols}

    lines = ["| model | " + " | ".join(f"{d} · {m}" for d, m in cols) + " |",
             "|" + "---|" * (len(cols) + 1)]
    for model, row in pivot.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            if pd.isna(v):
                cells.append("")
            elif pd.notna(best[c]) and v == best[c]:
                cells.append(f"**{v:.3f}**")
            else:
                cells.append(f"{v:.3f}")
        lines.append(f"| {model} | " + " | ".join(cells) + " |")
    return lines


def build_md(df):
    df = df[df["status"] == "ok"].copy()
    if "evaluated" in df.columns:
        df = df[df["evaluated"]] # evaluate: [...] in the dataset spec picks these
    if df.empty:
        return "# Benchmark results\n\n(no successful runs)\n"

    g = df.groupby(["horizon", "dataset", "metric", "model", "target_type"], as_index=False).agg(
        value=("value", "mean"), direction=("direction", "first"))

    lines = ["# Benchmark results", ""]
    for h in sorted(g["horizon"].unique()):
        sub_h = g[g["horizon"] == h]
        lines.append(f"## horizon = {h}")
        lines.append("")
        for ttype, title in [("numeric", "Numeric targets"), ("categorical", "Categorical targets")]:
            sub = sub_h[sub_h["target_type"] == ttype]
            if sub.empty:
                continue
            lines.append(f"### {title}")
            lines.append("")
            lines.extend(_table(sub))
            lines.append("")
    return "\n".join(lines)


def main():
    run_dir = sys.argv[1]
    df = pd.read_csv(os.path.join(run_dir, "runs_log.csv"))
    out = os.path.join(run_dir, "results_mixed.md")
    with open(out, "w") as f:
        f.write(build_md(df))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
