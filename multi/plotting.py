import os

import numpy as np
import matplotlib

matplotlib.use("Agg") # save files
import matplotlib.pyplot as plt

FORECAST_COLOR = "C1"


def _zoomed_actual(series, split):
    """The actual series, zoomed to ~20 points before the backtest start."""
    start_idx = max(0, int(split * len(series)) - 20)
    return series[start_idx:]


def _make_axes(series):
    """One stacked subplot per component (multivariate plots)."""
    k = series.n_components
    comps = [str(c) for c in series.components]
    fig, axes = plt.subplots(k, 1, figsize=(11, 2.6 * k), sharex=True, squeeze=False)
    return fig, [axes[c][0] for c in range(k)], comps


def plot_point(plots_dir, ds_name, m_name, series, fc, split):
    """h_point: one line from the last (h=H) point of each backtest window, per component."""
    out_dir = os.path.join(plots_dir, "h_point", ds_name)
    os.makedirs(out_dir, exist_ok=True)

    # one point (the h=H step) per window -> a line, per component. Collect raw
    # (time, value) points instead of concatenating: with stride>1 the points aren't
    # contiguous, which a TimeSeries can't represent.
    p_times = [int(f.time_index[-1]) for f in fc]
    p_vals = np.array([f.values()[-1] for f in fc])  # (n_windows, n_components)
    actual = _zoomed_actual(series, split)

    fig, axes, comps = _make_axes(series)
    a_times, a_vals = actual.time_index, actual.values()
    for c, ax in enumerate(axes):
        ax.plot(a_times, a_vals[:, c], label="actual")
        ax.plot(p_times, p_vals[:, c], color=FORECAST_COLOR, label=f"{m_name} forecast")
        ax.set_ylabel(comps[c], fontsize="small")
        if c == 0:
            ax.legend(loc="best", fontsize="small")

    fig.suptitle(f"{ds_name} -- {m_name} (h_point)")
    fig.tight_layout()
    out = os.path.join(out_dir, f"{m_name}.png")
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out


def plot_full(plots_dir, ds_name, m_name, series, fc, split):
    """h_full: a few non-overlapping windows as disconnected 1->H lines, per component.

    Same windowing as the univariate track (step through `fc` by the horizon length so
    drawn segments sit back-to-back), but each component gets its own axis. Each segment
    gets a dot (line colour) at its first step and a red dot at its last (h=H) step.
    """
    out_dir = os.path.join(plots_dir, "h_full", ds_name)
    os.makedirs(out_dir, exist_ok=True)

    h = len(fc[0])  # forecast horizon
    # space drawn segments ~back-to-back regardless of backtest stride:
    # consecutive windows are `win_step` apart in time, so step every h/win_step windows.
    win_step = int(fc[1].start_time() - fc[0].start_time()) if len(fc) > 1 else 1
    chosen = fc[:: max(1, round(h / win_step))]
    actual = _zoomed_actual(series, split)

    fig, axes, comps = _make_axes(series)
    a_times, a_vals = actual.time_index, actual.values()
    for c, ax in enumerate(axes):
        ax.plot(a_times, a_vals[:, c], label="actual")
        for i, f in enumerate(chosen):
            times = f.time_index
            vals = f.values()[:, c]
            first = (i == 0 and c == 0)  # label once, on the top axis
            plt_kw = dict(color=FORECAST_COLOR, linewidth=1.2)
            ax.plot(times, vals, label=(f"forecast (h=1..{h})" if first else None), **plt_kw)
            ax.scatter(times[0], vals[0], color=FORECAST_COLOR, s=18, zorder=3,
                       label=("start (h=1)" if first else None))
            ax.scatter(times[-1], vals[-1], color="red", s=18, zorder=3,
                       label=(f"end (h={h})" if first else None))
        ax.set_ylabel(comps[c], fontsize="small")
        if c == 0:
            ax.legend(loc="best", fontsize="small")

    fig.suptitle(f"{ds_name} -- {m_name} (h_full)")
    fig.tight_layout()
    out = os.path.join(out_dir, f"{m_name}.png")
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out
