"""Check lagged cross-cell direction using spatial trends without a movement prior."""

from __future__ import annotations

import argparse
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax

from scripts.switch_validation import DT, pf_session, splits
from scripts.trajectory_screen import external

WIDTHS = (4, 8)
MAX_LAG = 4


def moments(xy, rates, counts):
    """Return posterior mean, second moment of radius and occupancy for each bin.

    The identity likelihood is normalized separately within each population.
    Terms constant across positions cancel under softmax. Decode each time
    independently with a uniform position prior. Center the grid for stability.
    """
    xy = np.asarray(xy, dtype=float)
    xy = xy - xy.mean(axis=0)
    design = np.column_stack((xy, np.square(xy).sum(axis=1)))
    if not np.isfinite(rates).all() or np.any(rates <= 0):
        raise ValueError("invalid rates")
    results = []
    for pair in splits(len(rates)):
        groups = []
        for ix in pair:
            maps = rates[ix]
            logprob = np.log(maps) - np.log(maps.sum(axis=0))
            x = counts[:, ix]
            occupied = x.sum(axis=1) > 0
            z = np.zeros((len(counts), design.shape[1]+1))
            z[occupied, :-1] = softmax(x[occupied] @ logprob, axis=1) @ design
            z[:, -1] = occupied
            groups.append(z)
        results.append(groups)
    return np.asarray(results).swapaxes(0, 1)  # population, split, bin, statistic


def vectors(stats, width, nwin):
    """Batched equivalent of trajectory_screen.trend over complete windows."""
    x = stats.reshape(*stats.shape[:-2], nwin, width, stats.shape[-1])
    means, second, active = x[..., :-2], x[..., -2], x[..., -1]
    n = active.sum(axis=-1)
    time = np.arange(width, dtype=float)
    tbar = (active*time).sum(axis=-1)/np.maximum(n, 1.)
    dt = active*(time-tbar[..., None])
    ss = np.square(dt).sum(axis=-1)
    total = means.sum(axis=-2)
    variation = second.sum(axis=-1) - np.square(total).sum(axis=-1)/np.maximum(n, 1.)
    cov = (means*dt[..., None]).sum(axis=-2)
    ok = (n >= 2) & (variation > 0) & (np.linalg.norm(cov, axis=-1) > 1e-10)
    denom = np.sqrt(np.where(ok, ss*variation, 1.))
    return np.where(ok[..., None], cov/denom[..., None], 0.)


def decoded(xy, rates, events, center160):
    """Group corresponding window positions for the different-event control."""
    by_length = defaultdict(list)
    for start in range(0, len(events), 16):
        group = events[start:start+16]
        stats = moments(xy, rates, np.concatenate([x for _, x in group]))
        i = 0
        for event, counts in group:
            n = len(counts)
            panels = [("all", width, n//width) for width in WIDTHS if n >= width]
            if center160 and n >= 40:
                panels.append(("center160", 8, 5))
            for panel, width, nwin in panels:
                lo = i+(n-width*nwin)//2
                v = vectors(stats[:, :, lo:lo+width*nwin], width, nwin)
                by_length[panel, width, nwin].append((event, n, v))
            i += n
    return by_length


def evaluate_trends(task, animal, session, xy, rates, events, previous):
    """Average both population directions, all five splits and all valid pairs.

    Each lag uses events long enough to supply a window pair. Zero-information
    pairs are retained with zero contribution. The other-event reference is
    undefined for singleton session / panel / width / window-count groups.
    """
    groups = decoded(xy, rates, events, task in ("pf", "linear"))
    for (panel, width, nwin), records in groups.items():
        v = np.stack([r[2] for r in records])
        valid = np.any(v != 0., axis=-1)
        for lag in range(min(nwin, MAX_LAG+1)):
            a, b = v[:, :, :, :nwin-lag], v[:, ::-1, :, lag:]
            signal = (valid[:, :, :, :nwin-lag] & valid[:, ::-1, :, lag:]).mean(axis=(1, 2, 3))
            dot = (a*b).sum(axis=-1).mean(axis=(1, 2, 3))
            if len(v) > 1:
                ref = (b.sum(axis=0)-b)/(len(v)-1)
                other = (a*ref).sum(axis=-1).mean(axis=(1, 2, 3))
            else:
                other = np.full(len(v), np.nan)
            for j, (event, bins, _) in enumerate(records):
                yield {"task": task, "animal": animal, "session": session, "event": event, "bins": bins,
                       "panel": panel, "width_ms": width*4, "lag_ms": lag*width*4,
                       "dot": dot[j], "other": other[j], "signal_fraction": signal[j]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=["pf", "cheese", "figure8", "linear"])
    p.add_argument("name")
    p.add_argument("--root", type=Path, default=Path("data-kf"))
    p.add_argument("--out", type=Path, default=Path("trend"))
    a = p.parse_args()
    if a.task == "pf":
        xy, rates, groups, count = pf_session(Path(os.environ["DATASET_ROOT"]), a.name, 40, partition=True)
        ids = sorted(i for g in groups.values() for i in g)
        events = [(i, count(i, DT)) for i in ids]
        rows = list(evaluate_trends("pf", a.name.split("/")[0], a.name, xy, rates, events, None))
    else:
        rows = list(external(a.task, a.name, a.root, evaluator=evaluate_trends))
    if not rows:
        raise ValueError("empty trend panel")
    a.out.mkdir(exist_ok=True, parents=True)
    name = a.name.replace("/", "_")
    pd.DataFrame(rows).to_csv(a.out/f"{a.task}_{name}_trendcheck.csv", index=False, float_format="%.15g")
    print(a.task, a.name, len(rows), "event-lag scores", flush=True)


if __name__ == "__main__":
    main()
