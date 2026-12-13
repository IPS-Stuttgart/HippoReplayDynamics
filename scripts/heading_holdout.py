"""Check the memory profile on all events outside the 438-event scale panel."""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.heading_memory import memory_score
from scripts.heading_sensitivity import sample
from scripts.heading_transfer import inputs
from scripts.switch_kernels import Kernels
from scripts.switch_validation import DT, pf_session

RULES = {f"ms{tau}": (np.exp(-1000*DT/tau), "uniform") for tau in (24, 48, 96, 192)}
RULES.update({name: (name, "uniform") for name in ("episode", "reset")})
RULES.update({name: (np.exp(-1000*DT/96), name) for name in ("reverse", "neighbor")})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--session", required=True)
    p.add_argument("--part", type=int, default=0)
    p.add_argument("--parts", type=int, default=1)
    p.add_argument("--out", type=Path, default=Path("results/heading"))
    args = p.parse_args()
    if not 0 <= args.part < args.parts:
        raise ValueError("invalid partition")
    args.out.mkdir(exist_ok=True, parents=True)
    name = args.session
    xy, rates, groups, count = pf_session(Path(os.environ["DATASET_ROOT"]), name, 40, partition=True)
    previous = set(sample(name, groups["remaining"]))
    ids = sorted(eid for g in groups.values() for eid in g if eid not in previous)[args.part::args.parts]
    kernel = Kernels(xy)
    rows, start = [], time.perf_counter()
    for i, eid in enumerate(ids):
        c = count(eid, DT)
        a, b, spikes = inputs(c, rates)
        ll = np.concatenate([a, a+b])
        scores = {}
        for key, (persistence, law) in RULES.items():
            z = memory_score(kernel, ll, persistence, turns=law)
            tr, joint = np.split(z, 2)
            scores[key] = joint-tr
            if not np.isfinite(z).all():
                raise ArithmeticError(key)
        for s, n in enumerate(spikes):
            rows.append(dict(animal=name.split("/")[0], session=name, event=eid, split=s,
                             bins=len(c), spikes=n, total=c.sum(), **{k: v[s] for k, v in scores.items()}))
        if i == 0 or (i+1) % 25 == 0:
            print(name, i+1, len(ids), round(time.perf_counter()-start, 1), flush=True)
    pd.DataFrame(rows).to_csv(args.out/(name.replace("/", "_")+f"_{args.part}_holdout.csv"), index=False)


if __name__ == "__main__":
    main()
