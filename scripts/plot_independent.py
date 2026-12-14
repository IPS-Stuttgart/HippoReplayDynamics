"""Display every rat alongside the cohort mean for the independent validation."""

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def draw(root):
    task = json.loads((root/"inputs.json").read_text())["primary_task"]
    a = pd.read_csv(root/"validation_animals.csv")
    pred = pd.read_csv(root/"validation_predictions.csv")
    a = a[a.task == task]
    pred = pred[pred.task == task]
    mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5, "svg.fonttype": "none",
                         "svg.hashsalt": "independent-rats-20261214", "xtick.major.size": 0, "ytick.major.size": 0,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
                         "axes.spines.bottom": False, "axes.labelcolor": "#435e70", "xtick.color": "#435e70", "ytick.color": "#435e70"})
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 8.4))
    fig.subplots_adjust(left=.085, right=.985, bottom=.105, top=.83, wspace=.26, hspace=.70)
    specs = [("heading", "A   Heading decoder", 1000., "Adjusted product × 1,000"),
             ("walk", "B   Random-walk displacement", 1., "Adjusted product (cm²)"),
             ("trend", "C   Independent position estimates", 1000., "Adjusted product × 1,000")]
    palette = ["#006f68", "#b55b25", "#3e6ba2", "#ad4771", "#74659e", "#629847", "#6e6554", "#db8e22", "#6a8594"]
    animal_names = sorted(a.animal.unique())
    colors = dict(zip(animal_names, palette, strict=False))
    for ax, (decoder, title, scale, label) in zip(axes.ravel()[:3], specs, strict=True):
        g = a[a.decoder == decoder]
        for animal, x in g.groupby("animal"):
            ax.plot(x.lag_ms, x.adjusted*scale, color=colors[animal], alpha=.48, lw=1.15, marker="o", ms=3)
        avg = g.groupby("lag_ms").adjusted.mean()*scale
        ax.plot(avg.index, avg, "D-", color="#18334a", lw=2.5, ms=6, label="Equal-rat mean", zorder=5)
        ax.text(0, 1.22, title, transform=ax.transAxes, fontsize=14, fontweight="bold", color="#18334a")
        ax.text(0, 1.10, f"{len(animal_names)} rats   /   independent 32 ms decoding windows", transform=ax.transAxes, color="#435e70")
        ax.set_xticks([0, 32, 64, 96, 128])
        ax.set_xlabel("Delay between windows (ms)", labelpad=9)
        ax.set_ylabel(label, labelpad=9)
        ax.legend(frameon=False, loc="upper right", fontsize=9.5)
    ax = axes[1, 1]
    names = ["redraw", "ms24", "ms96", "ms192", "fixed"]
    for animal, g in pred.groupby("animal"):
        x = g.set_index("model").loc[names]
        ax.plot(np.arange(5), 1000*x.gain_vs_redraw, color=colors[animal], alpha=.62, lw=1.2, marker="o", ms=3)
    avg = pred.groupby("model").gain_vs_redraw.mean().loc[names]*1000
    ax.plot(np.arange(5), avg, "D-", color="#18334a", lw=2.5, ms=6)
    ax.set_xticks(np.arange(5), ["Fresh", "24", "96", "192", "Fixed"])
    ax.set_xlabel("Heading memory setting (ms)", labelpad=9)
    ax.set_ylabel("Gain in millibits per held-out spike", labelpad=9)
    ax.text(0, 1.22, "D   Prediction across the central 160 ms", transform=ax.transAxes, fontsize=14, fontweight="bold", color="#18334a")
    ax.text(0, 1.10, "Frozen parameters   /   8 m/s   /   fresh-heading reference", transform=ax.transAxes, color="#435e70")
    for ax in axes.ravel():
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dde6eb", lw=.8)
        ax.axhline(0, color="#718696", lw=.8)
        ax.tick_params(pad=6)
    handles = [mpl.lines.Line2D([0], [0], color=colors[n], lw=2) for n in animal_names]
    fig.legend(handles, animal_names, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(.5, .99))
    fig.savefig(root/"independent.svg", metadata={"Date": None})
    fig.savefig(root/"independent.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    draw(p.parse_args().root)
