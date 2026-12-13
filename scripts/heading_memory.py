"""Switching replay with exact marginalization of a time-varying heading."""

from __future__ import annotations

import numpy as np

from scripts.switch_kernels import Kernels


def memory_score(kernels: Kernels, loglik: np.ndarray, retention: float | str, *, turns="uniform") -> np.ndarray:
    """Return log evidence per batch item for (batch, time, state) emissions.

    A numeric retention p mixes the identity and a uniform heading redraw as
    p I + (1-p) U on every transition, including holds and spatial resets.
    For a memory time tau use p = exp(-dt/tau). The redraw can select the
    old direction. The endpoints 0 and 1 recover drift_redraw and drift.

    'reset' redraws only at a spatial reset. 'episode' redraws on entry
    into drift from either other mode. In every model an initial uniform
    heading is independent of location and mode. The destination heading
    determines the drift kernel on each transition.
    """
    if turns not in ("uniform", "reverse", "neighbor"):
        raise ValueError("invalid turn law")
    if isinstance(retention, str) and turns != "uniform":
        raise ValueError("turn laws need numeric retention")
    if isinstance(retention, str):
        if retention not in ("reset", "episode"):
            raise ValueError("unknown heading refresh rule")
        p = 1.0
    else:
        p = float(retention)
        if not 0.0 <= p <= 1.0:
            raise ValueError("retention must be in [0, 1]")
    ll = np.asarray(loglik, dtype=float)
    if ll.ndim != 3 or ll.shape[-1] != kernels.n or not ll.size or np.isnan(ll).any() or np.isposinf(ll).any():
        raise ValueError("expected (batch, time, state) log likelihoods without NaN or +inf")

    batch, _, n = ll.shape
    h = len(kernels.drift)
    # Alternate turn laws match the one-step heading autocorrelation p.
    if turns == "neighbor":
        change = (1-p)/(1-np.cos(2*np.pi/h))
        if change > 1:
            raise ValueError("retention too low for nearest-neighbor turns")
    s = kernels.s
    q = (1.0 - s) / 2
    peaks = ll.max(axis=-1)
    peaks = np.where(np.isfinite(peaks), peaks, 0.0)
    likelihood = np.exp(np.ascontiguousarray((ll - peaks[..., None]).transpose(1, 2, 0)))
    score = peaks.sum(axis=1)
    state = np.empty((3, h, n, batch))
    state[:] = 1.0 / (3 * h * n)

    for t, obs in enumerate(likelihood):
        if t:
            # Each destination mode gets a shared off-diagonal contribution.
            # Spatial resets discard the source position before propagation.
            hold, drift, jump = state
            shared = state.sum(axis=0)
            shared *= q
            jump_mass = shared.sum(axis=1) + (s - q) * jump.sum(axis=1)
            next_hold = shared + (s - q) * hold
            if retention == "episode":
                next_drift = s * drift + q * (hold.mean(axis=0) + jump.mean(axis=0))
            else:
                next_drift = shared + (s - q) * drift
            if p < 1.0:
                for pred in (next_hold, next_drift, jump_mass):
                    if turns == "uniform":
                        redraw = (1.0 - p) * pred.mean(axis=0)
                        pred *= p
                    elif turns == "reverse":
                        redraw = ((1.0 - p)/2) * np.roll(pred, h//2, axis=0)
                        pred *= (1+p)/2
                    else:
                        redraw = change/2 * (np.roll(pred, 1, axis=0) + np.roll(pred, -1, axis=0))
                        pred *= 1-change
                    pred += redraw
            elif retention == "reset":
                jump_mass[:] = jump_mass.mean(axis=0)

            for j, kernel in enumerate(kernels.drift):
                hold[j] = kernels.hold @ next_hold[j]
                drift[j] = kernel @ next_drift[j]
            jump[:] = jump_mass[:, None, :] / n

        state *= obs
        scale = state.sum(axis=(0, 1, 2))
        with np.errstate(divide="ignore"):
            score += np.log(scale)
        state /= np.where(scale > 0, scale, 1.0)
    return score
