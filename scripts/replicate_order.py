"""Post hoc test of the time-antisymmetric part of heading, within and across halves."""

from __future__ import annotations

import numpy as np

from scripts.heading_transfer import agreement, odd
from scripts.replicate_direction import pad


def directions(model, batches):
    """Return shape (event, population*half, split, coordinate)."""
    halves = []
    for a, b, _ in batches:
        h = a.shape[1] // 2
        halves.append(np.stack([a[:, :h], b[:, :h], a[:, -h:], b[:, -h:]]))
    # Reverse only observations, before adding any neutral padding.
    rows = [v.reshape((-1, *v.shape[2:])) for v in halves]
    z = model.logs(np.stack([pad(rows), pad([v[:, ::-1] for v in rows])]))
    v = odd(z.swapaxes(0, 1), model.u)
    return v.reshape(len(batches), 4, len(batches[0][0]), -1)


def paired(v):
    """Remove the mean across all other events in the same session and split."""
    a, b, c, d = v.transpose(1, 0, 2, 3)

    def average(x, y, u, w):
        return (agreement(x, y) + agreement(u, w)).mean(axis=1) / 2

    same = average(a, d, b, c)
    within = average(a, b, c, d)
    if len(v) > 1:
        other = average(a, d.sum(axis=0)-d, b, c.sum(axis=0)-c)/(len(v)-1)
    else:
        other = np.full(len(v), np.nan)
    return {"within": within, "across": same, "other_events": other, "adjusted": same-other}
