"""Calibrate independent-bin trends on the same sampled windows used for recovery."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from zlib import crc32

import numpy as np
import pandas as pd
from scipy.special import softmax

from scripts.heading_calibration import sample_counts
from scripts.heading_transfer import Heading
from scripts.persistence_recovery import TRUTHS, central, selection
from scripts.persistence_synthetic import Simulator
from scripts.persistence_trend import vectors
from scripts.switch_validation import DT, SEED, pf_session, splits
from scripts.trajectory_lag import COUNT, WIDTH
from scripts.trajectory_screen import external

REPS = 32
GENERATORS = ("redraw", "ms96", "fixed")


def products(v):
    """All directions and all window pairs, retaining the draw index."""
    return np.stack([(v[:, :, :COUNT-j]*v[::-1, :, j:]).sum(axis=-1).mean(axis=(0, 2)) for j in range(COUNT)], axis=1)


def decode(design, logprob, counts):
    active = counts.sum(axis=-1) > 0
    stats = np.zeros((*counts.shape[:2], design.shape[1]+1))
    stats[active, :-1] = softmax(counts[active] @ logprob, axis=1) @ design
    stats[..., -1] = active
    return vectors(stats, WIDTH, COUNT)


def calibrate(task, animal, session, xy, rates, events, previous):
    entries = selection(central(events), 80 if task == "pf" else 12)
    if not entries:
        return
    seed = crc32((task+"/"+animal+"/"+session).encode())
    sim = Simulator(Heading(xy, wide=False))
    positions = xy - xy.mean(axis=0)
    design = np.column_stack([positions, np.square(positions).sum(axis=1)])
    labels = [("real", 0)] + [(k, r) for k in GENERATORS for r in range(REPS)]
    for split, groups in enumerate(list(splits(len(rates)))[:2 if task == "pf" else 1]):
        maps = [rates[ix] for ix in groups]
        logs = [np.log(m)-np.log(m.sum(axis=0)) for m in maps]
        for eid, c in entries:
            budget = [c[:, ix].sum(axis=1).astype(int) for ix in groups]
            batches = [[c[:, ix]] for ix in groups]
            truth_stats = []
            for key, r in labels[1:]:
                # Replicate zero uses the recovery experiment's random stream.
                stream = [SEED, seed, eid, split, TRUTHS.index(key)-1, 31]
                rng = np.random.default_rng(stream if r == 0 else [*stream, r])
                path = sim.path(key, len(c), rng)
                truth_stats.append(np.column_stack([design[path], np.ones(len(c))]))
                for m, totals, batch in zip(maps, budget, batches, strict=True):
                    batch.append(sample_counts(m, path, totals, rng))
            ideal = vectors(np.stack(truth_stats), WIDTH, COUNT)
            latent = products(np.stack([ideal, ideal]))
            decoded = products(np.stack([decode(design, log, np.stack(batch))
                                         for log, batch in zip(logs, batches, strict=True)]))
            for j, (key, r) in enumerate(labels):
                yield {"task": task, "animal": animal, "session": session, "event": eid, "split": split,
                       "truth": key, "rep": r, "spikes": budget[1].sum(),
                       **{f"dot{32*k}": x for k, x in enumerate(decoded[j])},
                       **{f"path{32*k}": latent[j-1, k] if j else np.nan for k in range(COUNT)}}


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("task", choices=["pf", "linear"])
    a.add_argument("name")
    a.add_argument("--root", type=Path, default=Path("data-kf"))
    a.add_argument("--out", type=Path, default=Path("power"))
    args = a.parse_args()
    if args.task == "pf":
        xy, rates, groups, count = pf_session(Path(os.environ["DATASET_ROOT"]), args.name, 40, partition=True)
        ids = sorted(i for g in groups.values() for i in g)
        events = [(i, count(i, DT)) for i in ids]
        rows = calibrate("pf", args.name.split("/")[0], args.name, xy, rates, events, None)
    else:
        rows = external("linear", args.name, args.root, evaluator=calibrate)
    args.out.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(rows).to_csv(args.out/(args.name.replace("/", "_")+"_power.csv"), index=False, float_format="%.14g")


if __name__ == "__main__":
    main()
