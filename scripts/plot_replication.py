"""Compare paired animal effects on a separate linear scale for each maze."""
import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def draw(root):
    df = pd.read_csv(root/"by_animal.csv")
    df = df[df.panel == "full"]
    ink, sub = "#14293D", "#425b70"
    mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "svg.fonttype": "none",
                         "svg.hashsalt": "external-replay-20261213", "axes.spines.top": False,
                         "axes.spines.right": False, "axes.spines.left": False, "axes.spines.bottom": False,
                         "xtick.color": sub, "ytick.color": sub, "xtick.major.size": 0, "ytick.major.size": 0})
    fig, axes = plt.subplots(1, 3, figsize=(12.1, 5.2))
    fig.subplots_adjust(left=.185, right=.98, top=.71, bottom=.21, wspace=.18)
    panels = [
        ("cheese", "Cheeseboard", "mice", "#007876", (-3.5, 1.7), [-3, -2, -1, 0, 1]),
        ("figure8", "Figure-eight", "mice", "#90477E", (-1.25, 2.75), [-1, 0, 1, 2]),
        ("linear", "Linear track", "rats", "#2865B1", (-3.8, 9.8), [-3, 0, 3, 6, 9]),
    ]
    names = ["ms96_redraw", "ms96_mobile", "ms96_signed"]
    fig.text(.016, .923, "Does the 96 ms heading model improve prediction?", color=ink, weight="bold", fontsize=16)
    fig.text(.017, .853, "Each circle is one animal. Diamonds show equal-animal means. Values to the right of zero favor 96 ms.", color=sub, fontsize=11)
    for j, (ax, (task, title, species, color, limits, ticks)) in enumerate(zip(axes, panels, strict=True)):
        g = df[df.task == task]
        ax.text(0, 1.10, title, color=ink, weight="bold", transform=ax.transAxes, fontsize=12)
        ax.text(0, 1.005, f"{len(g)} {species}  ·  {g.events.sum():,} ripples", color=sub, transform=ax.transAxes)
        ax.set_xlim(*limits)
        ax.set_ylim(-.53, 2.45)
        ax.set_xticks(ticks)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#dae5ed", lw=.75)
        ax.axvline(0, lw=1.2, color="#758ca0")
        ax.hlines([.5, 1.5], *limits, color="#e6edf2", lw=.8)
        for i, name in enumerate(names):
            v = np.sort(g[name].values * 1e3)
            # Deterministic vertical offsets separate animals with similar gains.
            y = 2-i+.08+np.random.default_rng(42).permutation(np.linspace(-.30, .30, len(v)))
            ax.scatter(v, y, s=23, color=color, edgecolors="white", linewidths=.6, zorder=3)
            ax.scatter(v.mean(), 2-i-.36, s=48, marker="D", color=ink, edgecolors="white", linewidths=.65, zorder=4)
        ax.set_yticks([2, 1, 0], ["Fresh heading", "Tuned diffusion", "One fixed heading"] if j == 0 else [""]*3)
        ax.tick_params(axis="y", pad=16, labelsize=11)
        ax.tick_params(axis="x", pad=5)
    fig.text(.016, .762, "Comparator", color=ink, fontsize=11, weight="bold")
    fig.text(.58, .058, "Gain in millibits per held-out spike   ·   Axis ranges differ by task", color=sub, fontsize=11, ha="center")
    fig.savefig(root/"replication.svg", metadata={"Date": None})
    fig.savefig(root/"replication.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    draw(parser.parse_args().summary)
