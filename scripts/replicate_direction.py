"""Evaluate frozen directional contrasts on independent maze recordings."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zlib import crc32

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from scipy.special import log_softmax, logsumexp

from scripts.heading_controls import permutation
from scripts.heading_memory import memory_score
from scripts.heading_transfer import Heading, conditional, inputs, integrate
from scripts.switch_kernels import _gaussian
from scripts.switch_validation import DT, SEED

MANIFEST = Path(__file__).with_name("replication_nwb.json")
LIMIT = 200
DX = 6.


def fetch(record, path):
    """Retrieve just the session needed and verify its versioned asset digest."""
    blob = record["blob"]
    url = f"https://dandiarchive.s3.amazonaws.com/blobs/{blob[:3]}/{blob[3:6]}/{blob}"
    for trial in range(3):
        try:
            digest = hashlib.sha256()
            with urlopen(url, timeout=100) as remote, path.open("wb") as local:
                while buf := remote.read(2**20):
                    local.write(buf)
                    digest.update(buf)
                    if local.tell() > record["bytes"]:
                        raise ValueError("oversized NWB")
            if path.stat().st_size != record["bytes"] or digest.hexdigest() != record["sha256"]:
                raise ValueError("asset integrity failure")
            return
        except (OSError, ValueError) as exc:
            if trial == 2:
                raise
            print("Retry", record["session"], type(exc).__name__, flush=True)
            time.sleep(2**trial)


def nonoverlap(t, windows):
    """Is each camera interval [t_i,t_{i+1}) disjoint from every ripple?"""
    before_end = np.searchsorted(np.sort(windows[:, 0]), t[1:], side="left")
    through_start = np.searchsorted(np.sort(windows[:, 1]), t[:-1], side="right")
    return before_end == through_start


def fit(d, task):
    t, xy, v = d["time"], d["xy"], d["speed"]
    valid = d["valid"].copy() & np.isfinite(xy).all(axis=1)
    if task == "cheese":
        valid &= np.linalg.norm(xy, axis=1) <= 45.
        low = np.full(2, -45.)
        shape = (15, 15)
    else:
        low = xy[valid].min(axis=0)
        shape = tuple((np.floor(np.ptp(xy[valid], axis=0)/DX)+1).astype(int))
    if np.prod(shape) > 3000:
        raise ValueError(f"check spatial coordinate range {shape}")
    # Use left-endpoint position, actual duration and spike counts of the same interval.
    coord = np.floor((np.where(valid[:, None], xy, low)-low)/DX).astype(int)
    idx = np.ravel_multi_index(np.clip(coord, 0, np.array(shape)-1).T, shape)
    dt = np.diff(t)
    keep = (valid[1:] & valid[:-1] & (dt > 0) & (dt <= .10) & (v[:-1] >= 5.) & (v[:-1] <= 200.)
            & nonoverlap(t, d["ripples"]))
    duration = dt[keep].sum()
    q = {"run_seconds": float(duration), "units": 0, "cells_input": len(d["spikes"])}
    if duration < 20:
        return None, q
    x = idx[:-1][keep]
    centers = np.indices(shape).reshape(len(shape), -1).T*DX + low + DX/2
    n = len(centers)
    support = np.ones(n, dtype=bool)
    if task == "cheese":
        support = np.linalg.norm(centers, axis=1) <= 45.
    if task == "figure8":
        support = np.bincount(idx[valid], minlength=n) > 0
    q["states"] = int(support.sum())

    def smooth(y):
        raw = np.bincount(x, weights=y, minlength=n).reshape(shape)
        return gaussian_filter(raw, 2., mode="constant").reshape(-1)[support]

    occupancy = smooth(dt[keep])
    rates, trains = [], []
    left, right = t[:-1][keep], t[1:][keep]
    for spikes in d["spikes"]:
        count = np.searchsorted(spikes, right) - np.searchsorted(spikes, left)
        if count.sum() < 20:
            continue
        rates.append(np.maximum(1e-4, smooth(count)/np.maximum(occupancy, 1e-8)))
        trains.append(spikes)
    q["units"] = len(rates)
    if len(rates) < 5:
        return None, q
    return (centers[support], np.stack(rates), trains), q


def select_events(events, seed):
    events = np.asarray(events, dtype=float)
    if events.ndim != 2 or events.shape[1] != 2 or not np.isfinite(events).all():
        raise ValueError("Expected finite intervals")
    length = events[:, 1] - events[:, 0]
    ix = np.flatnonzero((length >= 4*DT-1e-9) & (length <= 1.+1e-9))
    ix = ix[np.argsort(events[ix, 0], kind="stable")]
    if len(ix) <= LIMIT:
        return ix, len(ix)
    rng = np.random.default_rng(seed)
    return np.asarray([rng.choice(g) for g in np.array_split(ix, LIMIT)]), len(ix)


def make_counts(trains, start, stop):
    n = int(np.floor((stop-start+1e-9)/DT))
    edges = start + DT*np.arange(n+1)
    edges[-1] = min(stop, edges[-1])
    return np.column_stack([np.diff(np.searchsorted(train, edges)) for train in trains])


def pad(arrays):
    """Append neutral log emissions to a common length. Transitions conserve mass."""
    length = max(a.shape[1] for a in arrays)
    return np.concatenate([np.pad(a, ((0, 0), (0, length-a.shape[1]), (0, 0))) for a in arrays])


def delta(z):
    x, y = np.split(z, 2)
    return y-x


def predict_late(model, batches):
    # Form each half before adding neutral padding, preserving each event's delay.
    early, early_reversed, late, weights = [], [], [], []
    for a, b, _ in batches:
        bins = a.shape[1]
        h = bins//2
        early.append(np.concatenate([a[:, :h], b[:, :h]]))
        early_reversed.append(early[-1][:, ::-1])
        late.append(np.concatenate([b[:, -h:], a[:, -h:]]))
        weights.extend([np.exp(-DT*(bins-h)/.096)]*(len(a)*2))
    le, lr, ll = model.logs(np.stack([pad(early), pad(early_reversed), pad(late)]))
    w = np.array(weights)[:, None]
    q = log_softmax(le, axis=1)
    mixed = np.logaddexp(np.log(w)+q, np.log1p(-w)-np.log(len(model.u)))
    backward = np.logaddexp(np.log(w)+log_softmax(lr, axis=1), np.log1p(-w)-np.log(len(model.u)))
    same = logsumexp(mixed+ll, axis=1)
    flip = logsumexp(np.roll(mixed, len(model.u)//2, axis=1)+ll, axis=1)

    def pair(v):
        return v.reshape(len(batches), 2, -1).mean(axis=1).ravel()

    return {"late": pair(same-integrate(ll)), "late_sign": pair(same-np.logaddexp(same, flip)+np.log(2)),
            "late_vs_reversed": pair(same-logsumexp(backward+ll, axis=1)),
            "late_fixed": pair(logsumexp(q+ll, axis=1)-integrate(ll))}


def scores(model, slow, batches, indices):
    a = pad([f[0] for f in batches])
    b = pad([f[1] for f in batches])
    data = np.concatenate([a, a+b])
    evaluate = model.evaluator(data)
    za, zjoint = np.split(model.logs(data), 2)
    out = conditional(za, zjoint)
    out["redraw"] = delta(evaluate(model.k.redraw))
    for name, kernel in model.other.items():
        if name.startswith("d"):
            out[name] = delta(evaluate(kernel))
    out["axis"] = delta(integrate(np.stack([evaluate(d) for d in model.axes], axis=-1)))
    for ms in (24, 96, 192):
        out[f"ms{ms}"] = delta(memory_score(model.k, data, np.exp(-DT*1000/ms)))
    p = np.exp(-DT/.096)
    out["slow96"] = delta(memory_score(slow.k, data, p))
    out["slow0"] = delta(slow.evaluator(data)(slow.k.redraw))
    # All five splits use the same synchronized bin permutation for each event.
    perm_a = pad([f[0][:, ix] for f, ix in zip(batches, indices, strict=True)])
    perm_b = pad([f[1][:, ix] for f, ix in zip(batches, indices, strict=True)])
    shuffled = np.concatenate([perm_a, perm_a+perm_b])
    out["shuffle96"] = delta(memory_score(model.k, shuffled, p))
    out["shuffle0"] = delta(model.evaluator(shuffled)(model.k.redraw))
    out.update(predict_late(model, batches))
    if not all(np.isfinite(v).all() for v in out.values()):
        raise ArithmeticError("Nonfinite log score")
    return {k: v.reshape(len(batches), -1).mean(axis=1) for k, v in out.items()}


def analyze(d, task, animal, session, *, order_only=False):
    seed = SEED + crc32((task+"/"+animal+"/"+session).encode())
    fitted, qc = fit(d, task)
    ix, eligible = select_events(d["ripples"], seed)
    meta = {"task": task, "animal": animal, "session": session}
    qc = {**d["info"], **qc, **meta, "native_in_epoch": len(d["ripples"]), "eligible": eligible, "selected": 0}
    if fitted is None or not len(ix):
        qc["status"] = "short_run" if qc["run_seconds"] < 20 else "few_cells" if fitted is None else "no_events"
        return [], qc
    centers, rates, trains = fitted
    model = Heading(centers, wide=False)
    # Additional sensitivity only. Select the diffusion scale on other animals.
    for sigma in (30, 45, 75, 90, 120, 180):
        model.other[f"d{sigma}"] = _gaussian(centers, sigma*np.sqrt(DT), np.zeros(centers.shape[1]), None)
    slow = Heading(centers, speed=4., wide=False)
    # Sort by duration only to minimize zero-padding. Selection is already fixed.
    events = d["ripples"]
    order = ix[np.argsort(events[ix, 1]-events[ix, 0], kind="stable")]
    rows, vectors = [], []
    for start in range(0, len(order), 12):
        bat, indices, group = [], [], []
        for j in order[start:start+12]:
            lo, hi = events[j]
            c = make_counts(trains, lo, hi)
            f = inputs(c, rates)
            bat.append(f)
            rng = np.random.default_rng(np.random.SeedSequence([seed, int(j), 1]))
            tot = c.sum(axis=1)
            perm = permutation(tot, "envelope", rng)
            indices.append(perm)
            group.append({**meta, "event": int(j), "bins": len(c), "total": c.sum(),
                          "spikes": f[2].mean(), "late_spikes": tot[-(len(c)//2):].sum()/2,
                          "empty_splits": (f[2] == 0).sum(), "moved": tot[perm != np.arange(len(c))].sum()})
        if order_only:
            from scripts.replicate_order import directions, paired
            vectors.append(directions(model, bat))
            rows.extend(group)
            continue
        result = scores(model, slow, bat, indices)
        rows.extend({**row, **{k: v[i] for k, v in result.items()}} for i, row in enumerate(group))
    if order_only:
        metrics = paired(np.concatenate(vectors))
        for i, row in enumerate(rows):
            row.update({k: v[i] for k, v in metrics.items()})
    qc.update(status="ok", selected=len(rows))
    return rows, qc


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=["cheese", "figure8", "linear"])
    p.add_argument("animal")
    p.add_argument("--root", type=Path, default=Path("data-kf"))
    p.add_argument("--out", type=Path, default=Path("replication"))
    p.add_argument("--order-only", action="store_true")
    args = p.parse_args()
    task, animal = args.task, args.animal
    if task == "linear":
        from scripts.replicate_kleinman import read_session, sessions
        jobs = [{"session": s.name, "path": s} for s in sessions(args.root, animal)]
    else:
        if task == "cheese":
            from scripts.replicate_cheeseboard import read_session
        else:
            from scripts.replicate_figure8 import read_session
        jobs = [x for x in json.loads(MANIFEST.read_text())[task] if x["animal"] == animal]
    if not jobs:
        raise ValueError("no sessions")
    args.out.mkdir(exist_ok=True, parents=True)
    key = task+"_"+animal
    rows, qc, errors = [], [], []
    begin = time.perf_counter()
    for item in jobs:
        session = item["session"]
        try:
            with TemporaryDirectory() as tmp:
                path = item.get("path", Path(tmp)/"data.nwb")
                if task != "linear":
                    fetch(item, path)
                d = read_session(path)
            records, quality = analyze(d, task, animal, session, order_only=args.order_only)
            rows.extend(records)
            qc.append(quality)
            print(key, session, quality["units"], quality["status"], len(records), round(time.perf_counter()-begin, 2), flush=True)
        except (OSError, ValueError, ArithmeticError, KeyError, IndexError, TypeError) as e:
            errors.append((session, repr(e)))
            print("FAILED", session, repr(e), flush=True)
    pd.DataFrame(qc).to_csv(args.out/(key+"_qc.csv"), index=False)
    if rows:
        pd.DataFrame(rows).to_csv(args.out/(key+"_events.csv"), index=False)
    if errors:
        raise RuntimeError(errors)
    if "GITHUB_STEP_SUMMARY" in os.environ:
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf8") as f:
            print(f"{key} scored {len(rows)} ripples from {len(qc)} recording sessions.", file=f)


if __name__ == "__main__":
    main()
