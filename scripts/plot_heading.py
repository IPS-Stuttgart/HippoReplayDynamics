"""Render the directional transfer and heading memory figure from the frozen summary."""
import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def draw(root, *, panel="complement"):
    df = pd.read_csv(root/"by_animal.csv")
    mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "svg.fonttype": "none",
                         "svg.hashsalt": "replay-direction-20261213", "axes.spines.top": False,
                         "axes.spines.right": False, "axes.spines.left": False, "axes.spines.bottom": False,
                         "xtick.color": "#364f64", "ytick.color": "#364f64", "axes.labelcolor": "#364f64",
                         "xtick.major.size": 0, "ytick.major.size": 0})
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.8, 4.65))
    fig.subplots_adjust(left=.076, right=.98, top=.79, bottom=.23, wspace=.22)
    colors = ["#007876", "#90477E", "#2865B1", "#B45316", "#14293D"]
    marks = ["o", "s", "^", "v", "D"]
    sets = [(ax, "A   Benefit of a shared heading", "2,043 additional open-field ripples"),
            (bx, "B   How long does direction persist?", "2,405 ripples outside the scale comparison")]
    for a, title, subtitle in sets:
        a.text(0, 1.19, title, weight="bold", color=colors[-1], fontsize=13, transform=a.transAxes)
        a.text(0, 1.075, subtitle, color="#50677A", fontsize=10.5, transform=a.transAxes)
        a.set_axisbelow(True)
        a.grid(axis="y", color="#E1E9EE", linewidth=.8)
        a.axhline(0, color="#8499A9", lw=.9)
        a.set_xlim(-.5, 4.5)
        a.tick_params(pad=7)
    ref = ["redraw", "axis", "blind", "d90", "d60"]
    order = ["ms24", "ms48", "ms96", "ms192", "signed"]
    aa = df[(df.panel == "remaining") & (df.model == "signed")].pivot(index="reference", columns="animal", values="bits_per_spike").loc[ref]*1000
    bb = df[(df.panel == panel) & (df.reference == "redraw")].pivot(index="model", columns="animal", values="bits_per_spike").loc[order]*1000
    for frame in [aa, bb]:
        frame["Mean"] = frame.mean(axis=1)
    x = np.arange(5)
    for j, label in enumerate(aa):
        avg = label == "Mean"
        kwargs = {"marker": marks[j], "color": colors[j], "markersize": 7 if avg else 5, "markeredgecolor": "white", "markeredgewidth": .6}
        ax.plot(x+(j-2)*.092, aa[label], ls="", **kwargs)
        bx.plot(x, bb[label], label=label.replace("Rat", "Rat "), lw=2.7 if avg else 1.25, **kwargs)
    for a in (ax, bx):
        a.set_ylim(-2, np.ceil(max(aa.max().max(), bb.max().max())/5)*5+2)
    ax.set_ylabel("Gain in millibits per held-out spike", labelpad=11)
    ax.set_xticks(x, ["Redrawn\nheading", "Fixed\naxis", "Sign-blind\nweights", "Diffusion\n90", "Diffusion\n60"])
    bx.set_xticks(x, ["24 ms", "48 ms", "96 ms", "192 ms", "Whole\nevent"])
    ax.set_xlabel("Comparator", labelpad=8)
    bx.set_xlabel("Heading memory relative to redrawing every step", labelpad=8)
    fig.legend(loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(.53, .003),
               labelcolor="#364f64", handletextpad=.5, columnspacing=2.)
    fig.savefig(root/"direction.svg", metadata={"Date": None})
    fig.savefig(root/"direction.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("summary", type=Path)
    draw(p.parse_args().summary)
