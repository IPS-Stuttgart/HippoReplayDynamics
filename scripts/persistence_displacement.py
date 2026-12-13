"""Estimate within-window net displacement under reversible isotropic diffusion."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from zlib import crc32

import numpy as np
import pandas as pd

from scripts.heading_transfer import Heading, inputs
from scripts.persistence_recovery import ROOT, TRUTHS, central, selection
from scripts.persistence_synthetic import Simulator
from scripts.switch_kernels import _gaussian
from scripts.switch_validation import DT, SEED, pf_session, splits
from scripts.trajectory_lag import COUNT, WIDTH
from scripts.trajectory_screen import external

CONTROLS = ("diffusion", "redraw", "ms96", "fixed")


def endpoint(kernel, prior, xy, obs, occupied):
    """Filter to the last occupied bin. Silent interior bins still propagate."""
    active = np.asarray(occupied, dtype=bool)
    last = WIDTH-1-active[:, ::-1].argmax(axis=1)
    out = np.zeros((len(last), xy.shape[1]))
    state = prior[:, None]
    for j in range(WIDTH):
        if j:
            state = kernel @ state
        state = state * obs[j]
        state /= state.sum(axis=0)
        keep = last == j
        out[keep] = state[:, keep].T @ xy
    if not np.isfinite(out).all():
        raise FloatingPointError("invalid diffusion endpoint")
    return out


def displacement(kernel, xy, ll, occupied):
    """Mean displacement in cm from first to last occupied bin of each window.

    For a zero-shift Gaussian truncated on the grid, 1/K_ii is proportional
    to the normalizing constant of source i, hence the stationary weight.
    Time reversal then gives the initial posterior with the same filter.
    """
    weight = 1./kernel.diagonal()
    prior = weight/weight.sum()
    shape = (*ll.shape[:-2], COUNT, xy.shape[1])
    z = ll.reshape(-1, WIDTH, len(xy))
    mask = occupied.reshape(-1, WIDTH)
    obs = np.ascontiguousarray(np.exp(z-z.max(axis=-1, keepdims=True)).transpose(1, 2, 0))
    forward = endpoint(kernel, prior, xy, obs, mask)
    reverse = endpoint(kernel, prior, xy, obs[::-1], mask[:, ::-1])
    delta = forward-reverse
    delta[mask.sum(axis=1) < 2] = 0.
    return delta.reshape(shape)


def lag_scores(v):
    """Event x population x split x window x coordinate."""
    for lag in range(COUNT):
        a, b = v[:, :, :, :COUNT-lag], v[:, ::-1, :, lag:]
        dot = (a*b).sum(axis=-1).mean(axis=(1, 2, 3))
        if len(v) > 1:
            other = (a*(b.sum(axis=0)-b)).sum(axis=-1).mean(axis=(1, 2, 3))/(len(v)-1)
        else:
            other = np.full(len(v), np.nan)
        yield lag*32, dot, other


def evaluate(task, animal, session, xy, rates, events, previous):
    entries = central(events)
    if not entries:
        return
    model = Heading(xy, wide=False)
    kernel = model.k.diff
    diffusion = pd.read_csv(ROOT/"docs/replay-trajectory-20261213/coverage.csv")
    name = diffusion[(diffusion.task == task) & (diffusion.animal == animal)].scale.item()
    model.other[name] = _gaussian(xy, float(name[1:])*np.sqrt(DT), np.zeros(xy.shape[1]), None)
    sim = Simulator(model)
    xy = xy - xy.mean(axis=0)
    seed = crc32((task+"/"+animal+"/"+session).encode())
    subset = set(selection(range(len(entries)), 80 if task == "pf" else 12))
    take = 2 if task == "pf" else 1
    vs = {k: [] for k in ("all", "real", *CONTROLS)}
    ids = {"all": [], "subset": []}
    for i, (eid, c) in enumerate(entries):
        mask = np.array([[c[:, ix].sum(axis=1) > 0 for ix in pair] for pair in splits(len(rates))]).swapaxes(0, 1)
        ll = np.stack(inputs(c, rates)[:2])
        v = displacement(kernel, xy, ll, mask)
        vs["all"].append(v)
        ids["all"].append(eid)
        if i not in subset:
            continue
        vs["real"].append(v[:, :take])
        ids["subset"].append(eid)
        for key in CONTROLS:
            batches = []
            for split in range(take):
                rng = np.random.default_rng([SEED, seed, eid, split, TRUTHS.index(key)-1, 31])
                x = sim.emissions(rates, c, name if key == "diffusion" else key, rng, split)
                batches.append(np.stack(x[:2]))
            vs[key].append(displacement(kernel, xy, np.concatenate(batches, axis=1), mask[:, :take]))
    for truth, observed in vs.items():
        event_ids = ids["all" if truth == "all" else "subset"]
        for lag, dot, other in lag_scores(np.stack(observed)):
            for j, event in enumerate(event_ids):
                yield {"task": task, "animal": animal, "session": session, "event": event, "truth": truth,
                       "lag_ms": lag, "dot": dot[j], "other": other[j]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=["pf", "linear"])
    p.add_argument("name")
    p.add_argument("--root", type=Path, default=Path("data-kf"))
    p.add_argument("--out", type=Path, default=Path("displacement"))
    a = p.parse_args()
    if a.task == "pf":
        xy, rates, groups, count = pf_session(Path(os.environ["DATASET_ROOT"]), a.name, 40, partition=True)
        ids = sorted(i for g in groups.values() for i in g)
        events = [(i, count(i, DT)) for i in ids]
        rows = evaluate("pf", a.name.split("/")[0], a.name, xy, rates, events, None)
    else:
        rows = external("linear", a.name, a.root, evaluator=evaluate)
    a.out.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(rows).to_csv(a.out/(a.name.replace("/", "_")+"_walk.csv"), index=False, float_format="%.15g")


if __name__ == "__main__":
    main()
