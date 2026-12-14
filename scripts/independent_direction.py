"""Apply the frozen 160 ms direction comparison to an independent recording.

Each neuron split, window and decoder uses the same spike counts. A session's
different-event reference preserves population, split and window position.
Conditional spike predictions use all 160 ms and are separate from lag scores.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.heading_memory import memory_score
from scripts.heading_transfer import Heading, inputs, integrate, odd
from scripts.persistence_displacement import displacement
from scripts.persistence_trend import moments, vectors
from scripts.switch_validation import DT, N_SPLITS, splits
from scripts.trajectory_lag import COUNT, LENGTH, WIDTH, windows

LAGS = tuple(32*i for i in range(COUNT))
DECODERS = ("heading", "walk", "trend")
SCORES = ("redraw", "ms24", "ms96", "ms192", "fixed")


def conditional_scores(model, batches):
    """Log p(B|A, per-population counts), averaged across the five cell splits."""
    a = np.concatenate([item[0] for item in batches])
    b = np.concatenate([item[1] for item in batches])
    ll = np.concatenate([a, a+b])
    evidence = {"redraw": model.evaluator(ll)(model.k.redraw), "fixed": integrate(model.logs(ll))}
    for ms in (24, 96, 192):
        evidence[f"ms{ms}"] = memory_score(model.k, ll, np.exp(-1000*DT/ms))
    out = {}
    for name in SCORES:
        train, joint = np.split(evidence[name], 2)
        out[name] = (joint-train).reshape(len(batches), N_SPLITS).mean(axis=1)
    if not all(np.isfinite(v).all() for v in out.values()):
        raise ArithmeticError("nonfinite conditional prediction")
    return out


def occupied_bins(counts):
    """Return event × population × split × bin occupancy on the frozen splits."""
    groups = list(splits(counts.shape[-1]))
    return np.stack([np.stack([counts[..., ix].sum(axis=-1) > 0 for ix in pair], axis=1)
                     for pair in groups], axis=2)


def decoded_vectors(model, xy, rates, counts, batches):
    """Return vectors with axes event, population, split, window, coordinate."""
    active = occupied_bins(counts)
    ll = np.stack([np.stack(item[:2]) for item in batches])
    centered = xy-xy.mean(axis=0)
    stats = moments(xy, rates, counts.reshape(-1, counts.shape[-1]))
    stats = stats.reshape(2, N_SPLITS, len(counts), LENGTH, stats.shape[-1]).transpose(2, 0, 1, 3, 4)
    out = {"heading": odd(windows(model, batches), model.u),
           "walk": displacement(model.k.diff, centered, ll, active),
           "trend": vectors(stats, WIDTH, COUNT)}
    expected = (len(counts), 2, N_SPLITS, COUNT, xy.shape[1])
    if any(v.shape != expected or not np.isfinite(v).all() for v in out.values()):
        raise ArithmeticError("invalid direction estimates")
    support = active.reshape(len(counts), 2, N_SPLITS, COUNT, WIDTH).sum(axis=-1) >= 2
    return out, support


def products(v):
    """Cross-population products, symmetric in which population occurs first."""
    ab = np.einsum("esid,esjd->eij", v[:, 0], v[:, 1])/v.shape[2]
    sym = (ab+ab.transpose(0, 2, 1))/2
    return {f"w{i}{j}": sym[:, i, j] for i in range(COUNT) for j in range(i, COUNT)}


def contrasts(v, support):
    """Return exact same-event and other-event means at all fixed delays.

    All events enter the reference with equal weight. A session with a single
    eligible event has an undefined different-event reference, represented by
    NaN. No zero-information pair is dropped from the mean.
    """
    vector_support = np.linalg.norm(v, axis=-1) > 1e-10
    for j, lag in enumerate(LAGS):
        a, b = v[:, :, :, :COUNT-j], v[:, ::-1, :, j:]
        dot = (a*b).sum(axis=-1).mean(axis=(1, 2, 3))
        if len(v) > 1:
            reference = (b.sum(axis=0)-b)/(len(v)-1)
            other = (a*reference).sum(axis=-1).mean(axis=(1, 2, 3))
        else:
            other = np.full(len(v), np.nan)
        signal = (vector_support[:, :, :, :COUNT-j] & vector_support[:, ::-1, :, j:]).mean(axis=(1, 2, 3))
        counts = (support[:, :, :, :COUNT-j] & support[:, ::-1, :, j:]).mean(axis=(1, 2, 3))
        yield {"lag_ms": lag, "dot": dot, "other": other, "adjusted": dot-other,
               "signal_fraction": signal, "occupied_fraction": counts}


def evaluate(task, animal, session, xy, rates, events, *, batch_size=8):
    """Return DataFrames named lags, orders and scores for one recording.

    events contains (integer event ID, 40 × cell count matrix) pairs. The caller
    applies duration and event eligibility rules before calling this function.
    Scores are in nats. The spikes column averages B's counts over five splits,
    so summing paired score differences and dividing by total spikes × ln(2)
    produces bits per held-out spike. Walk products are in cm². Heading and
    independent-bin products are dimensionless.
    """
    xy, rates = np.asarray(xy, dtype=float), np.asarray(rates, dtype=float)
    if xy.ndim != 2 or xy.shape[1] not in (1, 2) or not len(xy) or not np.isfinite(xy).all():
        raise ValueError("finite one- or two-dimensional grid required")
    if rates.ndim != 2 or rates.shape[1] != len(xy) or rates.shape[0] < 2 or not np.isfinite(rates).all() or (rates <= 0).any():
        raise ValueError("positive rate maps with at least two cells required")
    events = list(events)
    if not events or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("nonempty events and positive batch size required")
    raw_ids = np.asarray([pair[0] for pair in events])
    if not np.issubdtype(raw_ids.dtype, np.integer) or len(np.unique(raw_ids)) != len(raw_ids) or (raw_ids < 0).any():
        raise ValueError("unique nonnegative integer event IDs required")
    counts = np.asarray([pair[1] for pair in events])
    if counts.shape != (len(events), LENGTH, len(rates)) or not np.isfinite(counts).all() or (counts < 0).any() or (counts != np.floor(counts)).any():
        raise ValueError("nonnegative integer counts in exactly 40 bins required")
    model = Heading(xy, wide=False)
    stored = {name: [] for name in DECODERS}
    supported, score_rows = [], []
    size = min(batch_size, max(1, 2_000_000//(2*N_SPLITS*LENGTH*len(xy))))
    shared = {"task": task, "animal": animal, "session": session, "bins": LENGTH,
              "units": len(rates), "states": len(xy), "splits": N_SPLITS}
    for start in range(0, len(events), size):
        c = counts[start:start+size]
        batches = [inputs(event, rates) for event in c]
        estimates, support = decoded_vectors(model, xy, rates, c, batches)
        supported.append(support)
        for name, vec in estimates.items():
            stored[name].append(vec)
        scores = conditional_scores(model, batches)
        for j, batch in enumerate(batches):
            score_rows.append({**shared, "event": int(raw_ids[start+j]), "total": int(c[j].sum()),
                               "spikes": float(batch[2].mean()), "empty_splits": int((batch[2] == 0).sum()),
                               **{name: float(value[j]) for name, value in scores.items()}})
        print(session, "direction windows", start+len(c), "/", len(events), flush=True)
    support = np.concatenate(supported)
    metadata = [{k: v for k, v in row.items() if k not in SCORES} for row in score_rows]
    lag_rows, order_rows = [], []
    for name in DECODERS:
        vec = np.concatenate(stored[name])
        cross = products(vec)
        reference = {}
        for contrast in contrasts(vec, support):
            lag = contrast.pop("lag_ms")
            reference[f"other{lag}"] = contrast["other"]
            for j, row in enumerate(metadata):
                lag_rows.append({**row, "decoder": name, "lag_ms": lag,
                                 **{key: float(value[j]) for key, value in contrast.items()}})
        for j, row in enumerate(metadata):
            order_rows.append({**row, "decoder": name, **{key: float(value[j]) for key, value in cross.items()},
                               **{key: float(value[j]) for key, value in reference.items()}})
    return {"lags": pd.DataFrame(lag_rows), "orders": pd.DataFrame(order_rows), "scores": pd.DataFrame(score_rows)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--task", required=True)
    p.add_argument("--animal", required=True)
    p.add_argument("--session", required=True)
    p.add_argument("--out", type=Path, default=Path("independent"))
    args = p.parse_args()
    with np.load(args.input, allow_pickle=False) as data:
        tables = evaluate(args.task, args.animal, args.session, data["xy"], data["rates"],
                          zip(data["event_ids"], data["counts"], strict=True))
    args.out.mkdir(exist_ok=True, parents=True)
    name = args.session.replace("/", "_")
    for label, table in tables.items():
        table.to_csv(args.out/f"{name}_{label}.csv", index=False, float_format="%.15g")


if __name__ == "__main__":
    main()
