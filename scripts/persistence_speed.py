"""Cross drift speed and heading retention on the original 438-ripple scale panel."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.heading_memory import memory_score
from scripts.heading_sensitivity import sample
from scripts.heading_transfer import Heading, inputs, integrate
from scripts.replicate_direction import delta, pad
from scripts.switch_validation import DT, pf_session

SPEEDS = (4, 8, 12)
TIMES_MS = (24, 48, 64, 96, 128, 192, 384)


def score(model, data, n_events):
    """Return one conditional log score in nats per event, averaged across splits."""
    out = {"redraw": delta(model.evaluator(data)(model.k.redraw))}
    for ms in TIMES_MS:
        retention = np.exp(-1000*DT/ms)
        out[f"ms{ms}"] = delta(memory_score(model.k, data, retention))
    out["fixed"] = delta(integrate(model.logs(data)))
    if not all(np.isfinite(v).all() for v in out.values()):
        raise ArithmeticError("nonfinite conditional score")
    return {name: v.reshape(n_events, -1).mean(axis=1) for name, v in out.items()}


def evaluate(session, xy, rates, events):
    # Heading replaces the drift kernels and their uniform mixture together.
    models = {speed: Heading(xy, speed=speed, wide=False) for speed in SPEEDS}
    ordered = sorted(events, key=lambda pair: len(pair[1]))
    for start in range(0, len(ordered), 3):
        group = ordered[start:start+3]
        batches = [inputs(c, rates) for _, c in group]
        a, b = (pad([x[j] for x in batches]) for j in (0, 1))
        data = np.concatenate([a, a+b])
        for speed, model in models.items():
            scores = score(model, data, len(group))
            for i, (event, c) in enumerate(group):
                yield {"animal": session.split("/")[0], "session": session, "event": event, "speed": speed,
                       "bins": len(c), "spikes": batches[i][2].mean(), **{k: v[i] for k, v in scores.items()}}
        print(session, start+len(group), len(ordered), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--session", required=True)
    p.add_argument("--out", type=Path, default=Path("speed"))
    args = p.parse_args()
    xy, rates, groups, count = pf_session(Path(os.environ["DATASET_ROOT"]), args.session, 40, partition=True)
    ids = sample(args.session, groups["remaining"])
    rows = evaluate(args.session, xy, rates, [(i, count(i, DT)) for i in ids])
    args.out.mkdir(exist_ok=True, parents=True)
    name = args.session.replace("/", "_") + "_speed.csv"
    pd.DataFrame(rows).sort_values(["event", "speed"]).to_csv(args.out/name, index=False, float_format="%.15g")


if __name__ == "__main__":
    main()
