"""Recover time scales and signed lag agreement using real place fields and spike budgets."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from zlib import crc32

import numpy as np
import pandas as pd

from scripts.heading_memory import memory_score
from scripts.heading_transfer import Heading, inputs, integrate, odd
from scripts.persistence_synthetic import Simulator
from scripts.replicate_direction import delta
from scripts.switch_kernels import _gaussian
from scripts.switch_validation import DT, SEED, pf_session
from scripts.trajectory_lag import COUNT, LENGTH, windows
from scripts.trajectory_screen import external

SCALES = (24, 48, 96, 192)
CANDIDATES = ("redraw", *(f"ms{t}" for t in SCALES), "fixed")
TRUTHS = ("real", "static", "diffusion", *CANDIDATES)
ROOT = Path(__file__).resolve().parents[1]


def central(events):
    """Use identical support across the five windows, including silent bins."""
    out = []
    for i, c in sorted(events, key=lambda pair: pair[0]):
        if len(c) >= LENGTH:
            j = (len(c)-LENGTH)//2
            out.append((int(i), c[j:j+LENGTH]))
    return out


def selection(events, limit):
    """One deterministically centered event per index stratum."""
    n = min(len(events), limit)
    if n == 0:
        return []
    return [events[int(i)] for i in np.floor((np.arange(n)+.5)*len(events)/n)]


def cross_products(model, batches):
    # A synchronized reversal of window i multiplies every term containing i by -1.
    v = odd(windows(model, batches), model.u)
    a, b = v[:, 0], v[:, 1]
    ab = np.einsum("esid,esjd->eij", a, b)/a.shape[1]
    sym = (ab+ab.transpose(0, 2, 1))/2
    return {f"w{i}{j}": sym[:, i, j] for i in range(COUNT) for j in range(i, COUNT)}


def likelihoods(model, batches):
    data = np.concatenate([np.concatenate([v[i] for v in batches]) for i in (0, 1)])
    a, b = np.split(data, 2)
    ll = np.concatenate([a, a+b])
    result = {"redraw": delta(model.evaluator(ll)(model.k.redraw)), "fixed": delta(integrate(model.logs(ll)))}
    for ms in SCALES:
        result[f"ms{ms}"] = delta(memory_score(model.k, ll, np.exp(-1000*DT/ms)))
    if not all(np.isfinite(x).all() for x in result.values()):
        raise ArithmeticError("non-finite evidence")
    return result


def order_check(task, animal, session, xy, rates, events, previous):
    model = Heading(xy, wide=False)
    selected = central(events)
    step = 2 if task == "pf" else 24
    for j in range(0, len(selected), step):
        sample = selected[j:j+step]
        products = cross_products(model, [inputs(c, rates) for _, c in sample])
        for k, (eid, c) in enumerate(sample):
            yield {"task": task, "animal": animal, "session": session, "event": eid, "total": int(c.sum()),
                   **{name: value[k] for name, value in products.items()}}


def recovery(task, animal, session, xy, rates, events, previous):
    entries = selection(central(events), 80 if task == "pf" else 12)
    if not entries:
        return
    table = pd.read_csv(ROOT/"docs/replay-trajectory-20261213/coverage.csv")
    diffusion = table[(table.task == task) & (table.animal == animal)].scale.item()
    seed = crc32((task+"/"+animal+"/"+session).encode())
    model = Heading(xy, wide=False)
    model.other[diffusion] = _gaussian(xy, float(diffusion[1:])*np.sqrt(DT), np.zeros(xy.shape[1]), None)
    sim = Simulator(model)
    for i, (eid, c) in enumerate(entries):
        real = inputs(c, rates)
        for split in range(2 if task == "pf" else 1):
            batch = [tuple(x[split:split+1] for x in real)]
            for j, key in enumerate(TRUTHS[1:]):
                rng = np.random.default_rng([SEED, seed, eid, split, j, 31])
                truth = diffusion if key == "diffusion" else key
                batch.append(sim.emissions(rates, c, truth, rng, split=split))
            scores = likelihoods(model, batch)
            products = cross_products(model, batch)
            for lag in range(COUNT):
                scores["dot"+str(lag*32)] = np.mean([products[f"w{w}{w+lag}"] for w in range(COUNT-lag)], axis=0)
            for k, key in enumerate(TRUTHS):
                yield {"task": task, "animal": animal, "session": session, "event": eid, "split": split,
                       "truth": key, "diffusion": diffusion, "spikes": int(real[2][split]), "total": int(c.sum()),
                       **{name: value[k] for name, value in scores.items()}}
        if i % 10 == 0:
            print(session, i+1, "/", len(entries), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=["linear", "pf"])
    p.add_argument("name")
    p.add_argument("analysis", choices=["recovery", "orders"])
    p.add_argument("--root", type=Path, default=Path("data-kf"))
    p.add_argument("--out", type=Path, default=Path("persistence"))
    a = p.parse_args()
    run = recovery if a.analysis == "recovery" else order_check
    if a.task == "pf":
        xy, rates, groups, count = pf_session(Path(os.environ["DATASET_ROOT"]), a.name, 40, partition=True)
        ids = sorted(i for g in groups.values() for i in g)
        events = [(i, count(i, DT)) for i in ids]
        rows = list(run("pf", a.name.split("/")[0], a.name, xy, rates, events, None))
    else:
        rows = list(external("linear", a.name, a.root, evaluator=run))
    if not rows:
        raise ValueError("empty analysis")
    a.out.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(rows).to_csv(a.out/(a.name.replace("/", "_")+"_"+a.analysis+".csv"), index=False, float_format="%.16g")


if __name__ == "__main__":
    main()
