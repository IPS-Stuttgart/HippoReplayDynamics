"""Order controls and model recovery on the same spike budgets as the sensitivity panel."""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from zlib import crc32

import numpy as np
import pandas as pd

from scripts.heading_calibration import calibrate
from scripts.heading_sensitivity import contrast, sample
from scripts.heading_transfer import Heading, inputs
from scripts.switch_validation import DT, SEED, pf_session


def permutation(totals, kind, rng):
    """Reorder synchronous population bins without breaking up coactivity."""
    order = np.arange(len(totals))
    if kind == "envelope":
        groups = totals
    elif kind == "local":
        groups = order // 5
    else:
        raise ValueError(kind)
    for v in np.unique(groups):
        ix = np.flatnonzero(groups == v)
        order[ix] = rng.permutation(ix)
    return order


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--session", required=True)
    p.add_argument("--out", type=Path, default=Path("results/heading"))
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    name = args.session
    xy, rates, groups, count = pf_session(Path(os.environ["DATASET_ROOT"]), name, 40, partition=True)
    ids = sample(name, groups["remaining"])
    model = Heading(xy)
    orders, simulations, start = [], [], time.perf_counter()
    for i, eid in enumerate(ids):
        c = count(eid, DT)
        info = {"animal": name.split("/")[0], "session": name, "event": eid, "bins": len(c), "total": c.sum()}
        ss = np.random.SeedSequence([SEED, crc32(name.encode()), eid])
        sim_seed, perm_seed = ss.spawn(2)
        simulations.extend({**info, **row} for row in calibrate(model, rates, c, sim_seed))
        a, b, held = inputs(c, rates)
        totals = c.sum(axis=1)
        rng = np.random.default_rng(perm_seed)
        for kind in ("envelope", "local"):
            for rep in range(5):
                ix = permutation(totals, kind, rng)
                scores = contrast(model, a[:, ix], b[:, ix])
                moved = np.sum(totals[ix != np.arange(len(ix))])
                for s, spikes in enumerate(held):
                    orders.append({**info, "kind": kind, "rep": rep, "split": s, "spikes": spikes,
                                   "moved": moved, **{key: value[s] for key, value in scores.items()}})
        if i == 0 or (i+1) % 10 == 0:
            print(name, i+1, len(ids), round(time.perf_counter()-start, 1), flush=True)
    for label, data in (("orders", orders), ("simulation", simulations)):
        pd.DataFrame(data).to_csv(args.out/(name.replace("/", "_")+"_"+label+".csv"), index=False)


if __name__ == "__main__":
    main()
