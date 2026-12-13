"""Paired all-cell comparison on identical prefixes of native ripples.

The legacy 128-candidate calculation conditions its transition normalization
on the observations. It is a diagnostic only. The other rows integrate a
fixed spatial model over every reachable state. They are not held-out scores.
"""
import time

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from scripts.switch_kernels import Kernels
from scripts.switch_momentum import Momentum
from scripts.switch_validation import observation


def historical(ll, xy, keep=128):
    """Forward-only equivalent of b125ec3a's candidate-renormalized momentum."""
    keep = min(keep, ll.shape[1])
    ix = np.argpartition(ll, -keep, axis=1)[:, -keep:]
    levels = np.take_along_axis(ll, ix, axis=1)
    pts = xy[ix]
    offsets = levels.max(axis=1)
    likelihood = np.exp(levels - offsets[:, None])
    total = offsets.sum()
    alpha = likelihood[0] / keep
    for i in range(1, len(ll)):
        if i == 1:
            pred = pts[0]
        else:
            pred = pts[i-1][None, :, :] + .95 * (pts[i-1][None, :, :] - pts[i-2][:, None, :])
        kernel = cdist(pred.reshape(-1, xy.shape[1]), pts[i], "sqeuclidean")
        kernel -= kernel.min(axis=1, keepdims=True)
        kernel *= -0.5 / (85.**2 * .003)
        np.exp(kernel, out=kernel)
        kernel /= kernel.sum(axis=1, keepdims=True)
        if i == 1:
            alpha = alpha[:, None] * kernel
        else:
            alpha = np.einsum("ij,ijk->jk", alpha, kernel.reshape(keep, keep, keep))
        alpha *= likelihood[i]
        scale = alpha.sum()
        if scale <= 0:
            raise ArithmeticError("zero diagnostic candidate mass")
        alpha /= scale
        total += np.log(scale)
    return total


def bridge(session, xy, rates, later, early, count, out):
    """Compare the observation and transition changes on common 12-ms multiples."""
    configs = {
        "draft_3": (.003, True, [(1., 1.)]),
        "frozen_3": (.003, False, [(1., 1.)]),
        "frozen_4": (.004, False, [(1., 1.), (2., 1.), (2., .30)]),
    }
    pairs = [("later", e) for e in later] + [("early", e) for e in early]
    all_counts = {}
    for _, eid in pairs:
        a, b = count(eid, .003), count(eid, .004)
        n = min(len(a)//4, len(b)//3)
        if not n:
            raise ValueError("a ripple is too short for the bridge")
        a, b = a[:4*n], b[:3*n]
        if not np.array_equal(a.sum(0), b.sum(0)):
            raise ValueError("inconsistent spike totals on matched window")
        all_counts[eid] = {.003: a, .004: b}
    rows = []
    start = time.perf_counter()
    for config, (dt, draft, settings) in configs.items():
        k = Kernels(xy, dt, draft=draft)
        m = Momentum(xy, dt, sigma=85., initial=85., decay=.95, radius=4.) if draft else Momentum(xy, dt)
        for i, (cohort, eid) in enumerate(pairs):
            counts = all_counts[eid][dt]
            ll = np.stack([observation(counts, rates, dt=dt, gain=g)["poisson"] / temp for g, temp in settings])
            scores = k.score(ll, ("imm", "static", "diffusion", "fragmented"))
            scores["momentum"] = m.score(ll)
            for j, (gain, temp) in enumerate(settings):
                info = {"cohort": cohort, "session": session, "animal": session.split("/")[0], "event": eid,
                            "config": config, "gain": gain, "temperature": temp, "bins": len(counts), "total": int(counts.sum())}
                row = dict(info, **{key: score[j] for key, score in scores.items()})
                if draft:
                    row["legacy_candidate"] = historical(ll[j], xy)
                rows.append(row)
            if i == 0 or (i+1) % 10 == 0:
                print(config, session, i+1, round(time.perf_counter()-start, 2), flush=True)
        pd.DataFrame(rows).to_csv(out / (session.replace("/", "_") + "_bridge.csv"), index=False)
        del m
