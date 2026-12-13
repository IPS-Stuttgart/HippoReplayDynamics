"""Independent-bin trend screening and disjoint-neuron validation of ripple dynamics."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from zlib import crc32

import numpy as np
import pandas as pd
from scipy.special import log_softmax, logsumexp, softmax

from scripts.heading_memory import memory_score
from scripts.heading_transfer import Heading, conditional, inputs, integrate
from scripts.replicate_direction import MANIFEST, delta, fetch, fit, make_counts, pad, select_events
from scripts.switch_kernels import _gaussian
from scripts.switch_validation import DT, SEED, pf_session, splits

N_PERM = 199


def trend(xy, ll, count, seed=None):
    """Estimate the vector correlation between time and position, without a motion prior.

    Count is the group-specific spike count per bin. The permutation denominator
    is constant given the unordered posterior distributions and occupied times.
    """
    t = np.flatnonzero(count)
    vec = np.zeros(xy.shape[1])
    p, span = 1., 0.
    if len(t) >= 2:
        posterior = softmax(ll[t], axis=1)
        means = posterior @ xy
        center = means.mean(axis=0)
        variation = posterior.sum(axis=0) @ np.square(xy-center).sum(axis=1)
        dt = t - t.mean()
        y = means-center
        covariance = dt @ y
        ss = dt @ dt
        if variation > 0 and np.linalg.norm(covariance) > 1e-10:
            vec = covariance / np.sqrt(ss * variation)
            span = np.linalg.norm(covariance) * (t[-1]-t[0]) / ss
            if seed is not None and len(t) >= 6:
                rng = np.random.default_rng(seed)
                times = rng.permuted(np.broadcast_to(dt, (N_PERM, len(dt))), axis=1)
                null = np.square(times @ y).sum(axis=1)
                target = covariance @ covariance
                p = (1 + np.count_nonzero(null >= target*(1.-1e-11)))/(N_PERM+1)
    return vec, {"train": int(np.sum(count)), "active": len(t), "span": span, "r2": vec @ vec, "p": p}


def project(a, b):
    return a @ b / max(float(np.linalg.norm(a)), 1e-12)


def screen(xy, ll, counts, seed):
    """Selection fields depend on population A alone, separately for each split."""
    h = len(counts)//2
    a, full = trend(xy, ll, counts, [*seed, 0])
    early, first = trend(xy, ll[:h], counts[:h], [*seed, 1])
    return a, early, {**full, **{"early_"+k: v for k, v in first.items()}}


def forecast(model, batches):
    """Transfer early A weights to late B. No reciprocal use of B as selector."""
    first, reverse, last, back, weight = [], [], [], [], []
    for a, b, _ in batches:
        n = a.shape[1]
        h = n//2
        first.append(a[:, :h])
        reverse.append(a[:, :h][:, ::-1])
        last.append(b[:, -h:])
        back.append(b[:, -h:][:, ::-1])
        weight.extend([np.exp(-DT*(n-h)/.096)]*len(a))
    le, lr, lb, lbr = model.logs(np.stack([pad(x) for x in (first, reverse, last, back)]))
    w = np.asarray(weight)[:, None]

    def mix(z):
        return np.logaddexp(np.log(w) + log_softmax(z, axis=1), np.log1p(-w)-np.log(len(model.u)))

    q, qr = mix(le), mix(lr)
    same = logsumexp(q+lb, axis=1)
    diff = same - logsumexp(qr+lb, axis=1)
    other = logsumexp(qr+lbr, axis=1) - logsumexp(q+lbr, axis=1)
    return {"late": same-integrate(lb), "late_reverse": diff, "late_symmetric": (diff+other)/2}


def score(model, batches):
    a, b = (pad([x[j] for x in batches]) for j in (0, 1))
    data = np.concatenate([a, a+b])
    run = model.evaluator(data)
    out = conditional(*np.split(model.logs(data), 2))
    out["ms96"] = delta(memory_score(model.k, data, np.exp(-DT/.096)))
    out.update({key: delta(run(kernel)) for key, kernel in model.other.items()})
    out.update(forecast(model, batches))
    if not all(np.isfinite(y).all() for y in out.values()):
        raise ArithmeticError("non-finite score")
    return out


def evaluate(task, animal, session, xy, rates, events, previous):
    seed = crc32((task+"/"+animal+"/"+session).encode())
    model = Heading(xy)
    for sigma in (45, 75):
        model.other[f"d{sigma}"] = _gaussian(xy, sigma*np.sqrt(DT), np.zeros(xy.shape[1]), None)
    cells = list(splits(len(rates)))
    rows = []
    events = sorted(events, key=lambda x: len(x[1]))
    size = 4 if task == "pf" else 12
    for start in range(0, len(events), size):
        group, batches = [], []
        for event, counts in events[start:start+size]:
            batch = inputs(counts, rates)
            batches.append(batch)
            h = len(counts)//2
            for s, (ia, ib) in enumerate(cells):
                train, held = (counts[:, ix].sum(axis=1) for ix in (ia, ib))
                a, early, fields = screen(xy, batch[0][s], train, [SEED, seed, int(event), s])
                b, _ = trend(xy, batch[1][s], held)
                late, _ = trend(xy, batch[1][s, -h:], held[-h:])
                group.append({"task": task, "animal": animal, "session": session, "event": int(event),
                              "previous": int(event in previous), "split": s, "bins": len(counts),
                              **fields, "spikes": int(held.sum()), "late_spikes": int(held[-h:].sum()),
                              "projection": project(a, b), "future_projection": project(early, late)})
        values = score(model, batches)
        rows.extend({**row, **{key: v[i] for key, v in values.items()}} for i, row in enumerate(group))
    return rows


def external(task, animal, root, evaluator=evaluate):
    if task == "linear":
        from scripts.replicate_kleinman import read_session, sessions
        jobs = [{"session": p.name, "path": p} for p in sessions(root, animal)]
    else:
        if task == "cheese":
            from scripts.replicate_cheeseboard import read_session
        else:
            from scripts.replicate_figure8 import read_session
        jobs = [x for x in json.loads(MANIFEST.read_text())[task] if x["animal"] == animal]
    for item in jobs:
        session = item["session"]
        with TemporaryDirectory() as tmp:
            path = item.get("path", Path(tmp)/"data.nwb")
            if task != "linear":
                fetch(item, path)
            d = read_session(path)
        fitted, _ = fit(d, task)
        if fitted is None:
            print("Excluded in map fitting", session, flush=True)
            continue
        xy, rates, trains = fitted
        seed = SEED + crc32((task+"/"+animal+"/"+session).encode())
        original, n = select_events(d["ripples"], seed)
        events = [(j, make_counts(trains, lo, hi)) for j, (lo, hi) in enumerate(d["ripples"])
                  if 4*DT-1e-9 <= hi-lo <= 1.+1e-9]
        if len(events) != n:
            raise ValueError("event selection mismatch")
        print(session, n, "eligible", len(original), "previously analyzed", flush=True)
        yield from evaluator(task, animal, session, xy, rates, events, set(original))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=["pf", "cheese", "figure8", "linear"])
    p.add_argument("name")
    p.add_argument("--root", type=Path, default=Path("data-kf"))
    p.add_argument("--out", type=Path, default=Path("trajectory"))
    p.add_argument("--part", type=int, default=0)
    p.add_argument("--parts", type=int, default=1)
    args = p.parse_args()
    task, name = args.task, args.name
    if task == "pf":
        xy, rates, groups, count = pf_session(Path(os.environ["DATASET_ROOT"]), name, 40, partition=True)
        ids = sorted(i for g in groups.values() for i in g)[args.part::args.parts]
        rows = evaluate(task, name.split("/")[0], name, xy, rates, [(i, count(i, DT)) for i in ids], set(ids))
    else:
        rows = list(external(task, name, args.root))
    if not rows:
        raise ValueError("no rows")
    args.out.mkdir(exist_ok=True, parents=True)
    label = name.replace("/", "_")
    pd.DataFrame(rows).to_csv(args.out/f"{task}_{label}_{args.part}_trend.csv", index=False, float_format="%.15g")
    print(task, name, len(rows), "event-split scores", flush=True)


if __name__ == "__main__":
    main()
