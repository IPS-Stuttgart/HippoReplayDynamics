"""Plot directional continuity, speed sensitivity and parameter recovery."""

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

INK = "#172F43"
MUTED = "#476071"
SEA = "#00746C"
RUST = "#B55620"
BLUE = "#3469A5"


def draw(root):
    a = pd.read_csv(root/"orders_animals.csv").query("task == 'pf'")
    b = pd.read_csv(root/"trend_animals.csv").query("task == 'pf' and panel == 'center160' and lag_ms > 0")
    walk = pd.read_csv(root/"walk_animals.csv").query("task == 'pf' and truth == 'all' and lag_ms > 0")
    calibration = pd.read_csv(root/"trend_panels.csv").query("task == 'pf'")
    speed = pd.read_csv(root/"speed.csv")
    rec = pd.read_csv(root/"recovery.csv")
    mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.4, "svg.fonttype": "none",
                         "svg.hashsalt": "replay-dec-13", "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.labelcolor": MUTED, "axes.labelpad": 8, "xtick.major.size": 0, "ytick.major.size": 0})
    fig, axes = plt.subplots(3, 2, figsize=(12.4, 12.3))
    fig.subplots_adjust(left=.083, right=.98, bottom=.064, top=.923, hspace=.66, wspace=.235)
    for ax, title, subtitle in [
        (axes[0, 0], "A   Heading decoder", "Open field   /   1,545 ripples   /   four rats"),
        (axes[0, 1], "B   Random-walk displacement", "Positions linked inside each window   /   no heading state"),
        (axes[1, 0], "C   Independent position estimates", "Same ripples and neuron splits   /   no motion prior"),
        (axes[1, 1], "D   Can independent bins detect persistence?", "Simulated open field   /   32 repeats per setting"),
        (axes[2, 0], "E   Tuning speed and heading memory", "Open field   /   438 ripples   /   common 8 m/s fresh baseline"),
        (axes[2, 1], "F   Recovering a known setting", "Rats whose best prediction identified the simulated setting")]:
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.tick_params(pad=5)
        ax.text(0, 1.225, title, transform=ax.transAxes, fontsize=13.6, fontweight="bold", color=INK)
        ax.text(0, 1.101, subtitle, transform=ax.transAxes, fontsize=10.25, color=MUTED)
        ax.grid(axis="y", color="#e0e7ec", lw=.8)
        ax.axhline(0, color="#8799A7", lw=.85)
    for ax, data, color in zip([*axes[0], axes[1, 0]], [a, walk, b], [SEA, RUST, BLUE], strict=True):
        is_walk = ax is axes[0, 1]
        mat = data.pivot(index="lag_ms", columns="animal", values="adjusted")*(1 if is_walk else 1000)
        x = np.arange(len(mat))
        for i, (_, y) in enumerate(mat.items()):
            ax.scatter(x+(i-1.5)*.065, y, marker="o", s=38, edgecolors=color, facecolors="white",
                       lw=1.3, zorder=3, label="Rat" if i == 0 else None)
        ax.plot(x, mat.mean(axis=1), "D-", color=INK, markersize=5.6, lw=1.6, label="Mean", zorder=4)
        ax.set_xlim(-.42, 3.42)
        ax.set_xticks(x, mat.index)
        ax.set_xlabel("Delay between 32 ms windows (ms)")
        ax.set_ylabel("Adjusted dot product (cm²)" if is_walk else "Adjusted dot product × 1,000")
        ax.legend(loc="upper right", ncol=2, frameon=False, columnspacing=1.1, handletextpad=.4)
    axes[0, 0].set_ylim(-.5, 6.25)
    axes[1, 0].set_ylim(-2.1, 1.35)
    ax = axes[1, 1]
    for j, name in enumerate(["redraw", "ms96", "fixed"]):
        for lag, shift, color in [(32, -.17, SEA), (64, .17, RUST)]:
            values = calibration.loc[calibration.truth == name, f"dot{lag}"]*1000
            x = np.linspace(-.095, .095, len(values))
            ax.scatter(j+shift+x, values, s=13, alpha=.52, c=color, linewidths=0,
                       label=f"{lag} ms delay" if j == 0 else None)
            ax.plot([j+shift-.095, j+shift+.095], [values.mean()]*2, color=INK, lw=2.2)
    ax.set_ylabel("Raw dot product × 1,000")
    ax.set_xlim(-.5, 2.5)
    ax.set_xticks([0, 1, 2], ["Fresh", "96 ms", "Fixed"])
    ax.set_xlabel("Simulated heading memory")
    ax.set_ylim(top=ax.get_ylim()[1]+.58)
    ax.legend(loc="upper center", ncol=2, frameon=False, markerscale=2, handletextpad=.15)
    c, d = axes[2]
    for (v, g), color, marker in zip(speed.groupby("speed"), [RUST, SEA, BLUE], ["s", "o", "^"], strict=True):
        c.plot(np.arange(len(g)), g.gain_vs_8_redraw*1000, marker=marker, color=color, label=f"{v} m/s",
               lw=2, ms=5.8, clip_on=False)
    c.set_xticks(np.arange(9), ["Fresh", "24", "48", "64", "96", "128", "192", "384", "Fixed"])
    c.set_xlabel("Heading memory setting (ms)")
    c.set_ylabel("Millibits per held-out spike")
    c.set_ylim(top=c.get_ylim()[1]+6)
    c.legend(loc="upper center", ncol=3, frameon=False, columnspacing=1.25)
    names = ["redraw", "ms24", "ms48", "ms96", "ms192", "fixed"]
    for task, label, offset, color in [("pf", "Open field", -.19, SEA), ("linear", "Linear track", .19, RUST)]:
        g = rec[rec.task == task].set_index("truth").loc[names]
        bars = d.bar(np.arange(6)+offset, 100*g.exact_recoveries/g.animals, width=.355, color=color, label=label)
        d.bar_label(bars, [f"{int(n)}/{k}" for n, k in zip(g.exact_recoveries, g.animals, strict=True)],
                    fontsize=9.5, padding=3, color=INK)
    d.set_xticks(np.arange(6), ["Fresh", "24", "48", "96", "192", "Fixed"])
    d.set_xlabel("Simulated heading memory (ms)")
    d.set_ylim(0, 119)
    d.set_yticks([0, 25, 50, 75, 100])
    d.set_ylabel("Correct choice (%)")
    d.legend(loc="upper center", ncol=2, frameon=False)
    fig.savefig(root/"timescale.svg", metadata={"Date": None})
    fig.savefig(root/"timescale.png", dpi=135)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    draw(p.parse_args().out)
