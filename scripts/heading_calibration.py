"""Simulate held-out cell identities under matched switching path priors."""

from __future__ import annotations

import numpy as np

from scripts.heading_transfer import Heading
from scripts.switch_validation import observation, splits

TRUTHS = ("signed", "redraw", "axis", "d120", "d60")


def sample_path(h: Heading, truth: str, bins: int, rng: np.random.Generator) -> np.ndarray:
    """Draw one path, fixing the signed heading or unsigned axis for the event."""
    if truth in ("signed", "axis"):
        options = h.k.drift if truth == "signed" else h.axes
        motion = options[rng.integers(len(options))]
    else:
        motion = h.other[truth]
    # Kernels are indexed by (destination, source). Access only a single
    # sparse column at each step, even on large two-dimensional grids.
    kernels = (h.k.hold.tocsc(), motion.tocsc())
    mode = rng.choice(3, p=h.prior)
    path = np.empty(bins, dtype=int)
    path[0] = rng.integers(h.k.n)
    for t in range(1, bins):
        mode = rng.choice(3, p=h.transition[mode])
        if mode == 2:
            path[t] = rng.integers(h.k.n)
        else:
            k = kernels[mode]
            j = path[t - 1]
            col = slice(k.indptr[j], k.indptr[j + 1])
            path[t] = rng.choice(k.indices[col], p=k.data[col])
    return path


def sample_counts(rates, path, totals, rng):
    """Condition on each population's observed spike budget in each bin."""
    weights = rates[:, path].T
    return rng.multinomial(totals, weights / weights.sum(axis=1, keepdims=True))


def calibrate(h: Heading, rates, c, seed):
    """One draw per generator on split zero, with all five scored in one batch."""
    rates, c = np.asarray(rates, dtype=float), np.asarray(c)
    if c.ndim != 2 or len(c) < 2 or rates.shape != (c.shape[1], h.k.n):
        raise ValueError("expected (time, cell) counts and (cell, state) maps")
    if not np.isfinite(c).all() or (c < 0).any() or (c != np.floor(c)).any():
        raise ValueError("invalid spike counts")
    rng = np.random.default_rng(seed)
    a, b = next(splits(len(rates)))
    populations = [(rates[i], c[:, i].sum(axis=1).astype(int)) for i in (a, b)]
    likelihoods = []
    for truth in TRUTHS:
        path = sample_path(h, truth, len(c), rng)
        pair = []
        for maps, totals in populations:
            counts = sample_counts(maps, path, totals, rng)
            pair.append(observation(counts, maps)["identity"])
        likelihoods.append(pair)
    ll = np.stack(likelihoods)
    scores = h.predict(ll[:, 0], ll[:, 1])
    spikes = int(populations[1][1].sum())
    return [
        dict(truth=truth, spikes=spikes, **{key: float(v[i]) for key, v in scores.items()})
        for i, truth in enumerate(TRUTHS)
    ]
