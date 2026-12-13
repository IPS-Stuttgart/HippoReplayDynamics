"""Conditional replay simulations on fitted maps with the observed spike budget."""

from __future__ import annotations

import numpy as np

from scripts.heading_calibration import sample_counts
from scripts.heading_transfer import Heading
from scripts.switch_validation import DT, observation, splits


def _columns(kernel):
    """One small categorical CDF per source location, with no dense grid matrix."""
    k = kernel.tocsc()
    columns = []
    for start, stop in zip(k.indptr[:-1], k.indptr[1:], strict=True):
        cdf = k.data[start:stop].cumsum()
        cdf[-1] = 1.
        columns.append((k.indices[start:stop], cdf))
    return columns


class Simulator:
    """Draw paths from the 4 ms model used by the heading memory scorer."""

    def __init__(self, model: Heading):
        self.model = model
        self.hold = _columns(model.k.hold)
        self.drift = [_columns(kernel) for kernel in model.k.drift]
        self.diffusion = {}
        self.transition = model.transition.cumsum(axis=1)
        self.transition[:, -1] = 1.
        self.groups = {}

    def path(self, truth, bins, rng):
        if bins < 1:
            raise ValueError("positive bin count required")
        n = self.model.k.n
        if truth == "static":
            return np.full(bins, rng.integers(n), dtype=int)
        motion = None
        if truth == "fixed":
            retention = 1.
        elif truth == "redraw":
            retention = 0.
        elif truth.startswith("ms") and truth[2:].isdigit() and int(truth[2:]) > 0:
            retention = np.exp(-1000*DT/int(truth[2:]))
        elif truth.startswith("d") and truth in self.model.other:
            if truth not in self.diffusion:
                self.diffusion[truth] = _columns(self.model.other[truth])
            motion = self.diffusion[truth]
            retention = 0.
        else:
            raise ValueError(f"unknown simulator truth {truth!r}")

        # Batch the random draws. Keep refreshing direction through hold and
        # reset transitions too. The destination heading drives the next step.
        headings = rng.integers(len(self.drift), size=bins)
        uniform = rng.integers(n, size=bins)
        mode_u, heading_u, location_u = rng.random((3, bins))
        mode = self.model.prior.cumsum().searchsorted(mode_u[0], side="right")
        heading = headings[0]
        x = np.empty(bins, dtype=int)
        x[0] = uniform[0]
        for t in range(1, bins):
            mode = self.transition[mode].searchsorted(mode_u[t], side="right")
            if heading_u[t] >= retention:
                heading = headings[t]
            if mode == 2:
                x[t] = uniform[t]
                continue
            kernel = self.hold if mode == 0 else (self.drift[heading] if motion is None else motion)
            states, cdf = kernel[x[t-1]]
            x[t] = states[cdf.searchsorted(location_u[t], side="right")]
        return x

    def emissions(self, rates, c, truth, rng, split=0):
        """Return (A, B, held) in the shape of one split from heading_transfer.inputs.

        Only spike identities are sampled. The two populations share the same
        path and retain their own observed spike totals in every bin.
        """
        rates, c = np.asarray(rates), np.asarray(c)
        if c.ndim != 2 or rates.shape != (c.shape[1], self.model.k.n):
            raise ValueError("incompatible spike counts and rate maps")
        if not np.isfinite(c).all() or (c < 0).any() or (c != np.floor(c)).any():
            raise ValueError("nonnegative integer counts required")
        if len(rates) not in self.groups:
            self.groups[len(rates)] = list(splits(len(rates)))
        if not 0 <= split < len(self.groups[len(rates)]):
            raise ValueError("invalid split")
        path = self.path(truth, len(c), rng)
        pair = []
        for ix in self.groups[len(rates)][split]:
            maps = rates[ix]
            totals = c[:, ix].sum(axis=1).astype(int)
            simulated = sample_counts(maps, path, totals, rng)
            pair.append(observation(simulated, maps)["identity"][None])
        return pair[0], pair[1], np.array([totals.sum()])
