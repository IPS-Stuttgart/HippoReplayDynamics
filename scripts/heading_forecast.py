"""Test partial transfer between disjoint populations in opposite halves of an event."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import log_softmax, logsumexp

from scripts.heading_transfer import Heading, inputs, integrate
from scripts.switch_validation import DT, pf_session


def half_scores(h, a, b, dt=DT):
    """Return one predictive gain per split, averaged over A->B and B->A.

    Uniform position, mode and heading priors within each half. Only the early
    heading posterior is transferred. A single central bin is unused for odd T.
    """
    half = a.shape[1] // 2
    if half == 0:
        raise ValueError("need at least two bins")
    early = np.stack([a[:, :half], b[:, :half]])
    late = np.stack([b[:, -half:], a[:, -half:]])
    log_early, log_backward, log_late = h.logs(np.stack([early, early[:, :, ::-1], late]))
    baseline = integrate(log_late)
    delay = dt*(a.shape[1]-half)
    values = {"uniform_late": baseline.mean(axis=0)}
    for label, weight in (("fixed", 1.), ("decay", np.exp(-delay/.096)), ("weak", .25)):
        for order, z in (("", log_early), ("_reversed", log_backward)):
            logq = log_softmax(z, axis=-1)
            if weight < 1:
                logq = np.logaddexp(logq + np.log(weight), np.log1p(-weight)-np.log(len(h.u)))
            same = logsumexp(logq+log_late, axis=-1)
            flipped = logsumexp(np.roll(logq, len(h.u)//2, axis=-1)+log_late, axis=-1)
            values[label+order] = same.mean(axis=0)
            values[label+order+"_blind"] = (np.logaddexp(same, flipped) - np.log(2)).mean(axis=0)
    return values


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--session", required=True)
    p.add_argument("--out", type=Path, default=Path("results/heading"))
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    name = args.session
    xy, rates, groups, count = pf_session(Path(os.environ["DATASET_ROOT"]), name, 40, partition=True)
    h = Heading(xy, wide=False)
    rows = []
    for ids in groups.values():
        for eid in ids:
            c = count(eid, DT)
            a, b, held = inputs(c, rates)
            scores = half_scores(h, a, b)
            for s, n in enumerate(held):
                rows.append(dict(session=name, animal=name.split("/")[0], event=eid, split=s,
                                 bins=len(c), total=c.sum(), spikes=n, late_spikes=c[-(len(c)//2):].sum()/2,
                                 **{k: v[s] for k, v in scores.items()}))
        print(name, len(rows)//5, flush=True)
    pd.DataFrame(rows).to_csv(args.out/(name.replace("/", "_")+"_forecast.csv"), index=False)


if __name__ == "__main__":
    main()
