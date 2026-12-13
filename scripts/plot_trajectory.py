"""Plot the matched screen, the duration comparison and fixed-lag controls."""

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

INK = "#14293D"
GRAY = "#465E73"
PF = "#007671"
LINE = "#9B4D13"


def draw(root):
    main = pd.read_csv(root/"primary.csv").set_index("task")
    duration = pd.read_csv(root/"duration.csv")
    lags = pd.read_csv(root/"lag_animals.csv")
    mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "svg.fonttype": "none",
                         "svg.hashsalt": "trajectory-replay-20261213", "axes.spines.top": False,
                         "axes.spines.right": False, "axes.spines.left": False, "axes.spines.bottom": False,
                         "xtick.color": GRAY, "ytick.color": GRAY, "axes.labelcolor": GRAY,
                         "xtick.major.size": 0, "ytick.major.size": 0, "axes.labelpad": 9})
    fig, ((a, b), (c, d)) = plt.subplots(2, 2, figsize=(12.4, 8.5))
    fig.subplots_adjust(left=.084, right=.977, top=.855, bottom=.1, wspace=.235, hspace=.69)
    for ax, title, caption in [
        (a, "A   Trajectory candidates and controls", "96 ms model vs fresh heading, ripples ≥80 ms"),
        (b, "B   Does a changing heading help?", "96 ms model vs one heading per ripple"),
        (c, "C   Open field  ·  4 rats", "Direction agreement across 32 ms windows"),
        (d, "D   Linear track  ·  6 rats", "Direction agreement across 32 ms windows")]:
        ax.text(0, 1.216, title, fontsize=13, weight="bold", color=INK, transform=ax.transAxes)
        ax.text(0, 1.104, caption, fontsize=10.7, color=GRAY, transform=ax.transAxes)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dce5ec", linewidth=.8)
        ax.axhline(0, color="#678399", lw=.85)
        ax.tick_params(pad=6)
    tasks = ["pf", "cheese", "figure8", "linear"]
    x = np.arange(4)
    for offset, col, label, color in [(-.17, "high", "Candidate", "#2962A8"), (.17, "control", "Matched control", "#A9BDCF")]:
        vals = main.loc[tasks, col].to_numpy()*1000
        a.bar(x+offset, vals, color=color, width=.315, label=label)
        for j, v in enumerate(vals):
            a.text(j+offset, v+.63, f"{v:.2f}", color=INK, ha="center", fontsize=9)
    a.set_xticks(x, ["Open field", "Cheeseboard", "Figure-eight", "Linear track"])
    a.set_ylim(-.4, 31)
    a.legend(loc="upper right", frameon=False, labelcolor=GRAY)
    a.set_ylabel("Gain (millibits/spike)")
    b.set_ylabel("Gain (millibits/spike)")
    for task, name, color, marker, ax in [("pf", "Open field", PF, "o", c), ("linear", "Linear track", LINE, "s", d)]:
        sub = duration[duration.task.eq(task) & duration.min_ms.between(120, 320)]
        df = sub.pivot(index="min_ms", columns="animal", values="vs_fixed")*1000
        lag = lags[lags.task == task].pivot(index="lag_ms", columns="animal", values="adjusted")*1000
        for chart, xx, frame in [(b, x, df), (ax, lag.index, lag)]:
            chart.plot(xx, frame, lw=1.05, color=color, alpha=.31)
            chart.plot(xx, frame.mean(axis=1), lw=2.45, marker=marker, markersize=6.5,
                       label=name, color=color, markeredgecolor="white", markeredgewidth=.7)
        ax.set_xticks(lag.index)
        ax.set_xlabel("Delay between window centers (ms)")
        ax.set_ylabel("Adjusted dot product × 1,000")
    b.set_xticks(x, ["120–159", "160–239", "240–319", "320–499"])
    b.set_xlabel("Ripple duration (ms)")
    b.legend(frameon=False, labelcolor=GRAY, loc="upper left")
    fig.text(.528, .012, "Heavy lines show equal-animal means. Faint lines show individual rats. Vertical scales differ between panels.",
             color=GRAY, fontsize=10.2, ha="center")
    fig.savefig(root/"trajectory.svg", metadata={"Date": None})
    fig.savefig(root/"trajectory.png", dpi=125)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("summary", type=Path)
    draw(p.parse_args().summary)
