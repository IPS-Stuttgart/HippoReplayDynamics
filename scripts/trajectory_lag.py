"""Exploratory cross-cell lag profile on the same central 160 ms of long rat ripples."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import log_softmax, logsumexp

from scripts.heading_transfer import Heading, inputs, integrate, odd
from scripts.switch_validation import DT, pf_session
from scripts.trajectory_screen import external

COUNT = 5
WIDTH = 8
LENGTH = WIDTH*COUNT


def windows(model, batches):
    # Each window starts with independent uniform position, mode and heading.
    ll = np.stack([np.stack([a, b]) for a, b, _ in batches])
    n, groups, ns, _, states = ll.shape
    x = ll.reshape(n, groups, ns, COUNT, WIDTH, states)
    return model.logs(np.stack([x, x[..., ::-1, :]], axis=-3))


def metrics(z, u, counts):
    # z has axes event, population, split, window, orientation, heading.
    v = odd(z, u)
    for lag in range(COUNT):
        src, target = slice(0, COUNT-lag), slice(lag, None)
        a, b = v[:, :, :, src], v[:, ::-1, :, target]
        agree = (a*b).sum(axis=-1)
        other = (a*(b.sum(axis=0)-b)).sum(axis=-1)/(len(b)-1) if len(b) > 1 else np.full_like(agree, np.nan)
        early, late = z[:, :, :, src], z[:, ::-1, :, target]
        q = log_softmax(early, axis=-1)
        w = np.exp(-lag*WIDTH*DT/.096)
        if lag:
            q = np.logaddexp(np.log(w)+q, np.log1p(-w)-np.log(len(u)))
        f, r = q[..., 0, :], q[..., 1, :]
        tf, tr = late[..., 0, :], late[..., 1, :]
        hit = logsumexp(f+tf, axis=-1)
        diff = hit-logsumexp(r+tf, axis=-1)
        reverse = logsumexp(r+tr, axis=-1)-logsumexp(f+tr, axis=-1)

        def avg(x):
            return x.mean(axis=(1, 2, 3))

        yield {"lag_ms": lag*32, "dot": avg(agree), "other": avg(other),
               "forward": avg(hit-integrate(tf)), "vs_reversed": avg(diff), "symmetric": avg((diff+reverse)/2),
               "target_spikes": counts[:, target].mean(axis=1)/2}


def evaluate_lags(task, animal, session, xy, rates, events, previous):
    model = Heading(xy, wide=False)
    matrices, totals, ids = [], [], []
    batches = []
    for eid, c in events:
        if len(c) < LENGTH:
            continue
        start = (len(c)-LENGTH)//2
        x = c[start:start+LENGTH]
        batches.append(inputs(x, rates))
        totals.append(x.reshape(COUNT, WIDTH, -1).sum(axis=(1, 2)))
        ids.append(eid)
        if len(batches) == (2 if task == "pf" else 16):
            matrices.append(windows(model, batches))
            batches.clear()
    if batches:
        matrices.append(windows(model, batches))
    if not ids:
        return
    for row in metrics(np.concatenate(matrices), model.u, np.asarray(totals)):
        lag = row.pop("lag_ms")
        for j, event in enumerate(ids):
            yield {"task": task, "animal": animal, "session": session, "event": event, "lag_ms": lag,
                   **{k: x[j] for k, x in row.items()}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=["pf", "linear"])
    p.add_argument("name")
    p.add_argument("--root", type=Path, default=Path("data-kf"))
    p.add_argument("--out", type=Path, default=Path("lags"))
    a = p.parse_args()
    if a.task == "pf":
        xy, rates, groups, count = pf_session(Path(os.environ["DATASET_ROOT"]), a.name, 40, partition=True)
        ids = sorted(i for g in groups.values() for i in g)
        events = [(i, count(i, DT)) for i in ids]
        rows = list(evaluate_lags("pf", a.name.split("/")[0], a.name, xy, rates, events, None))
    else:
        rows = list(external("linear", a.name, a.root, evaluator=evaluate_lags))
    if not rows:
        raise ValueError("empty lag panel")
    a.out.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(rows).to_csv(a.out/(a.name.replace("/", "_")+"_lags.csv"), index=False, float_format="%.15g")


if __name__ == "__main__":
    main()
