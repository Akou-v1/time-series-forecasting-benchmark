import os

import numpy as np
import matplotlib

matplotlib.use("Agg") # save files
import matplotlib.pyplot as plt

# One panel per target. Numeric -> actual line + the h-point of each backtest window.
# Categorical -> actual class timeline + green/red dots for correct/wrong predictions.

FORECAST_COLOR = "C1"
CONTEXT_POINTS = 30 # points shown before the backtest region starts


def _decode_codes(values, g):
    """Window values -> integer codes for a categorical target (argmax one-hot / round catcode)."""
    if g["type"] == "cat":
        return np.argmax(values[:, g["cols"]], axis=1)
    return np.rint(values[:, g["cols"][0]]).astype(int)


def plot(plots_dir, ds_name, m_name, actual, fc, groups, split):
    out_dir = os.path.join(plots_dir, "mixed", ds_name)
    os.makedirs(out_dir, exist_ok=True)

    targets = list(groups.items())
    n = len(actual)
    start = max(0, int(split * n) - CONTEXT_POINTS) # zoom to just before the backtest region
    t_pred = np.array([int(f.time_index[-1]) for f in fc]) # h-point of each window

    fig, axes = plt.subplots(len(targets), 1, figsize=(11, 2.1 * len(targets)),
                             sharex=True, squeeze=False)
    axes = [axes[i][0] for i in range(len(targets))]

    for ax, (name, g) in zip(axes, targets):
        if g["type"] == "num":
            col = g["cols"][0]
            av = actual.univariate_component(col).values().ravel()
            ax.plot(range(start, n), av[start:], color="C0", lw=1, label="actual")
            pv = [float(f.univariate_component(col).values().ravel()[-1]) for f in fc]
            ax.plot(t_pred, pv, color=FORECAST_COLOR, marker="o", ms=3, mfc="none",
                    lw=0.7, label="forecast")
        else:
            classes = g["classes"]
            true_all = _decode_codes(actual.values(), g)
            ax.step(range(start, n), true_all[start:], where="post", color="C0",
                    lw=1, label="actual")
            pred = np.array([_decode_codes(f.values(), g)[-1] for f in fc])
            true_at = true_all[t_pred]
            ok = pred == true_at
            ax.scatter(t_pred[ok], pred[ok], color="green", s=12, zorder=3, label="pred OK")
            ax.scatter(t_pred[~ok], pred[~ok], color="red", s=12, zorder=3, label="pred X")
            ax.set_yticks(range(len(classes)))
            ax.set_yticklabels(classes, fontsize=6)
        ax.set_ylabel(name, fontsize="small")
        ax.legend(loc="upper left", fontsize=6)

    axes[-1].set_xlabel("t")
    fig.suptitle(f"{ds_name} -- {m_name} (mixed)")
    fig.tight_layout()
    out = os.path.join(out_dir, f"{m_name}.png")
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out
