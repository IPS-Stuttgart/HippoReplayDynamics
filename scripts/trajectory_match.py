"""Pair trajectory candidates with other events using discovery neurons only."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

GROUP = ["task", "animal", "session", "split"]


def match(frame, *, early=False, excursion=0., scale=1.):
    """Return original row labels and squared normalized log distance for each pair.

    The caller sets the duration subset. In early mode the native window length
    stays fixed as a covariate and all spike-derived inputs use the first half.
    Candidate and control rows always belong to the same recording and split.
    """
    if not frame.index.is_unique:
        raise ValueError("matching requires unique row labels")
    if not np.isfinite(scale) or scale <= 0 or not np.isfinite(excursion) or excursion < 0:
        raise ValueError("invalid caliper scale or excursion")

    prefix = "early_" if early else ""
    train, active, p, span = [prefix + key for key in ("train", "active", "p", "span")]
    features = ["bins", train, active]
    keys = [*GROUP, "event"]
    data = frame[[*keys, *features, p, span]]
    if data[keys].isna().any().any() or data.duplicated(keys).any():
        raise ValueError("missing or duplicate event key")
    eligible = data.loc[data[active] >= 6].sort_values(keys)
    if not np.isfinite(eligible[features + [p, span]].to_numpy(float)).all():
        raise ValueError("nonfinite matching variable")
    if not (eligible[features] > 0).all().all() or not eligible[p].between(0., 1.).all():
        raise ValueError("invalid counts or probability")
    calipers = scale * np.log([1.25, 1.5, 1.5])
    pairs = []
    for _, group in eligible.groupby(GROUP, sort=False, observed=True):
        high = group.loc[(group[p] <= .05) & (group[span] >= excursion)]
        control = group.loc[group[p] > .05]
        if high.empty or control.empty:
            continue
        # Sorting by event before assignment fixes the solver's tie order
        # independently of input row order. No score enters the cost.
        left = high[features].to_numpy(float)[:, None, :]
        right = control[features].to_numpy(float)[None, :, :]
        delta = np.log(np.maximum(left, right) / np.minimum(left, right)) / calipers
        allowed = (delta <= 1. + 1e-12).all(axis=2)
        cost = (delta**2).sum(axis=2)
        # One dummy per candidate allows any number of unmatched candidates.
        # Each admissible edge costs at most 3, so a single extra dummy costs
        # more than the entire real assignment. Then minimize real cost.
        penalty = 3 * min(len(high), len(control)) + 1
        dummy = np.full((len(high), len(high)), penalty, dtype=float)
        matrix = np.column_stack((np.where(allowed, cost, np.inf), dummy))
        i, j = linear_sum_assignment(matrix)
        pairs.extend((high.index[a], control.index[b], cost[a, b])
                     for a, b in zip(i, j, strict=True) if b < len(control))
    return pd.DataFrame(pairs, columns=["high", "control", "distance"])
