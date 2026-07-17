import os
import sys

import pandas as pd


# one table per metric: rows = models, columns = the run's horizons,
# cell = mean over datasets and (evaluated) targets at that horizon
def _table(sub, direction):
    pivot = sub.pivot_table(index="model", columns="horizon", values="value")
    cols = list(pivot.columns)
    best = {c: (pivot[c].max(skipna=True) if direction == "max"
                else pivot[c].min(skipna=True)) for c in cols}

    lines = ["| model | " + " | ".join(f"h={c}" for c in cols) + " |",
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
        df = df[df["evaluated"]]
    if df.empty:
        return "# Results per horizon\n\n(no successful runs)\n"

    lines = ["# Results per horizon (averaged over datasets and targets)", ""]
    for metric in dict.fromkeys(df["metric"]):
        sub = df[df["metric"] == metric]
        direction = sub["direction"].iloc[0]
        lines.append(f"## {metric}")
        lines.append("")
        lines.extend(_table(sub, direction))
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
