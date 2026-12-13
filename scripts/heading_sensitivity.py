"""Scales and memory lengths for the directional replay comparison."""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from zlib import crc32

import numpy as np
import pandas as pd

from scripts.heading_memory import memory_score
from scripts.heading_transfer import Heading, conditional, inputs
from scripts.switch_validation import DT, SEED, pf_session

TIMES_MS = (4, 12, 24, 48, 96, 192)
SPEEDS = (4, 8, 12, 16)


def sample(name, ids):
    """One draw per rank stratum, including all IDs if at most 60 remain."""
    rng = np.random.default_rng(SEED + 200000 + crc32(name.encode()))
    return [int(rng.choice(group)) for group in np.array_split(np.sort(ids), min(60, len(ids)))]


def contrast(model, a, b, *, memory=False):
    data = np.concatenate([a, a+b])
    tr, joint = np.split(model.logs(data), 2)
    scores = conditional(tr, joint)

    def difference(z):
        x, y = np.split(z, 2)
        return y-x

    evaluate = model.evaluator(data)
    scores["redraw"] = difference(evaluate(model.k.redraw))
    scores["d60"] = difference(evaluate(model.k.diff))
    if memory:
        for tau in TIMES_MS:
            scores["ms"+str(tau)] = difference(memory_score(model.k, data, np.exp(-1000*DT/tau)))
        for rule in ("reset", "episode"):
            scores[rule] = difference(memory_score(model.k, data, rule))
    return scores


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--session", required=True)
    p.add_argument("--out", type=Path, default=Path("results/heading"))
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    name = args.session
    xy, rates, groups, count = pf_session(Path(os.environ["DATASET_ROOT"]), name, 40, partition=True)
    ids = sample(name, groups["remaining"])
    models = {f"speed{v}": Heading(xy, speed=v, wide=False) for v in SPEEDS}
    models["rotated"] = Heading(xy, angle=np.pi/8, wide=False)
    models["bin8"] = Heading(xy, dt=.008, wide=False)
    models["poisson"] = models["sharp"] = models["speed8"]
    rows, memory, start = [], [], time.perf_counter()
    for i, eid in enumerate(ids):
        c = count(eid, DT)
        a, b, held = inputs(c, rates)
        for key, model in models.items():
            x, y, n = a, b, held
            if key == "bin8":
                paired = c[:2*(len(c)//2)].reshape(-1, 2, len(rates)).sum(axis=1)
                x, y, n = inputs(paired, rates, dt=.008)
            elif key == "poisson":
                x, y, n = inputs(c, rates, "poisson")
            elif key == "sharp":
                x = a / .30
            result = contrast(model, x, y, memory=(key == "speed8"))
            if not all(np.isfinite(v).all() for v in result.values()):
                raise ArithmeticError(key)
            for s, spikes in enumerate(n):
                info = {"animal": name.split("/")[0], "session": name, "event": eid, "split": s,
                            "bins": x.shape[1], "spikes": spikes, "total": c.sum()}
                if key == "speed8":
                    memory.append({**info, **{k: v[s] for k, v in result.items()}})
                rows.append({**info, "setting": key,
                             **{k: result[k][s] for k in ("signed", "redraw", "blind", "d60")}})
        if i == 0 or (i+1) % 10 == 0:
            print(name, i+1, len(ids), round(time.perf_counter()-start, 1), flush=True)
    for label, data in (("memory", memory), ("sensitivity", rows)):
        pd.DataFrame(data).to_csv(args.out/(name.replace("/", "_")+"_"+label+".csv"), index=False)


if __name__ == "__main__":
    main()
