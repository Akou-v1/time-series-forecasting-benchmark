import os

import numpy as np
import matplotlib

matplotlib.use("Agg") # save files
import matplotlib.pyplot as plt

# One panel per target, showing the full 1..h trajectory of (roughly non-overlapping)
# backtest windows instead of just the h-point. Works for numeric and categorical targets.

FORECAST_COLOR = "C1"
SHOW_POINTS = 200 # how many of the last points to show, keeps the trajectories visible


def _decode_codes(values, g):
    """Window values -> integer codes for a categorical target (argmax one-hot / round catcode)."""
    if g["type"] == "cat":
        return np.argmax(values[:, g["cols"]], axis=1)
    return np.rint(values[:, g["cols"][0]]).astype(int)


def plot(plots_dir, ds_name, m_name, actual, fc, groups, split):
    out_dir = os.path.join(plots_dir, "full", ds_name)
    os.makedirs(out_dir, exist_ok=True)

    targets = list(groups.items())
    n = len(actual)
    # show only the forecast region, at most SHOW_POINTS points
    start = max(int(fc[0].time_index[0]), n - SHOW_POINTS)

    # pick non-overlapping windows inside the shown range (skip any that would overlap)
    h = len(fc[0])
    chosen, last_end = [], start - 1
    for f in fc:
        t0, t1 = int(f.time_index[0]), int(f.time_index[-1])
        if t0 >= start and t0 > last_end:
            chosen.append(f)
            last_end = t1

    fig, axes = plt.subplots(len(targets), 1, figsize=(11, 2.1 * len(targets)),
                             sharex=True, squeeze=False)
    axes = [axes[i][0] for i in range(len(targets))]

    for ax, (name, g) in zip(axes, targets):
        first = True # label the legend only once per panel
        if g["type"] == "num":
            col = g["cols"][0]
            av = actual.univariate_component(col).values().ravel()
            ax.plot(range(start, n), av[start:], color="C0", lw=1, label="actual")
            for f in chosen:
                times = [int(t) for t in f.time_index]
                vals = f.univariate_component(col).values().ravel()
                ax.plot(times, vals, color=FORECAST_COLOR, lw=1.2,
                        label=(f"forecast (1..{h})" if first else None))
                ax.scatter(times[0], vals[0], color=FORECAST_COLOR, s=14, zorder=3)
                ax.scatter(times[-1], vals[-1], color="red", s=14, zorder=3,
                           label=(f"end (h={h})" if first else None))
                first = False
        else:
            classes = g["classes"]
            true_all = _decode_codes(actual.values(), g)
            ax.step(range(start, n), true_all[start:], where="post", color="C0",
                    lw=1, label="actual")
            for f in chosen:
                times = [int(t) for t in f.time_index]
                codes = _decode_codes(f.values(), g)
                ax.step(times, codes, where="post", color=FORECAST_COLOR, lw=1.4,
                        label=(f"forecast (1..{h})" if first else None))
                ax.scatter(times[0], codes[0], color=FORECAST_COLOR, s=14, zorder=3)
                first = False
            ax.set_yticks(range(len(classes)))
            ax.set_yticklabels(classes, fontsize=6)
        ax.set_ylabel(name, fontsize="small")
        ax.legend(loc="upper left", fontsize=6)

    axes[-1].set_xlabel("t")
    fig.suptitle(f"{ds_name} -- {m_name} (full h={h} trajectories)")
    fig.tight_layout()
    out = os.path.join(out_dir, f"{m_name}.png")
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out
