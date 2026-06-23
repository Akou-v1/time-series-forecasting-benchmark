import os

import matplotlib

matplotlib.use("Agg") # save files
import matplotlib.pyplot as plt

FORECAST_COLOR = "C1"

def _zoomed_actual(series, split):
    """The actual series, zoomed to ~20 points before the backtest start."""
    start_idx = max(0, int(split * len(series)) - 20)
    return series[start_idx:]


def plot_point(plots_dir, ds_name, m_name, series, fc, split):
    """h_point: one line from the last (h=10) point of each backtest window."""
    out_dir = os.path.join(plots_dir, "h_point", ds_name)
    os.makedirs(out_dir, exist_ok=True)

    # one point (the h=H step) per window -> a line. Collect raw (time, value)
    # points instead of concatenating: with stride>1 the points aren't contiguous,
    # which a TimeSeries can't represent.
    times = [int(f.time_index[-1]) for f in fc]
    vals = [float(f.values()[-1, 0]) for f in fc]

    plt.figure(figsize=(11, 4))
    _zoomed_actual(series, split).plot(label="actual")
    plt.plot(times, vals, color=FORECAST_COLOR, label=f"{m_name} forecast")
    plt.title(f"{ds_name} -- {m_name} (h_point)")
    plt.legend(loc="best", fontsize="small")
    plt.tight_layout()
    out = os.path.join(out_dir, f"{m_name}.png")
    plt.savefig(out, dpi=110)
    plt.close()
    return out


def plot_full(plots_dir, ds_name, m_name, series, fc, split):
    """h_full: a few non-overlapping windows as disconnected 1->H lines.

    Just a visual sketch -- not every backtest window. We step through `fc` by
    the horizon length so the drawn segments sit back-to-back (e.g. one starting
    at 800, the next at 810, ...). Each gets a dot (line colour) at its first
    step and a red dot at its last (h=H) step; segments are not connected.
    """
    out_dir = os.path.join(plots_dir, "h_full", ds_name)
    os.makedirs(out_dir, exist_ok=True)

    h = len(fc[0])  # forecast horizon
    # space drawn segments ~back-to-back regardless of backtest stride:
    # consecutive windows are `win_step` apart in time, so step every h/win_step windows.
    win_step = int(fc[1].start_time() - fc[0].start_time()) if len(fc) > 1 else 1
    chosen = fc[:: max(1, round(h / win_step))]

    plt.figure(figsize=(11, 4))
    _zoomed_actual(series, split).plot(label="actual")

    for i, f in enumerate(chosen):
        times = f.time_index
        vals = f.values().flatten()
        # the forecast segment for this window (disconnected from the others)
        plt.plot(times, vals, color=FORECAST_COLOR, linewidth=1.2,
                 label=(f"forecast (h=1..{h})" if i == 0 else None))
        # start dot (line colour) and end dot (red)
        plt.scatter(times[0], vals[0], color=FORECAST_COLOR, s=18, zorder=3,
                    label=("start (h=1)" if i == 0 else None))
        plt.scatter(times[-1], vals[-1], color="red", s=18, zorder=3,
                    label=(f"end (h={h})" if i == 0 else None))

    plt.title(f"{ds_name} -- {m_name} (h_full)")
    plt.legend(loc="best", fontsize="small")
    plt.tight_layout()
    out = os.path.join(out_dir, f"{m_name}.png")
    plt.savefig(out, dpi=110)
    plt.close()
    return out
