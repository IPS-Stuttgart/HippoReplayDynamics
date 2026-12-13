"""Exact forward evidence for the prespecified switching contrasts.

The spatial grid is the full set of supplied centers in cm. Transitions are
column stochastic (destination, source). The historical d158488 IMM uses
a Gaussian near-hold, a Gaussian random walk, and a uniform reset. The
standalone static control instead keeps the initial position exactly fixed.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
from scipy.special import logsumexp

MODELS = ("imm", "fixed", "iid", "hold_jump", "hold_diff", "drift", "fragmented", "diffusion", "static")
DRIFT_CONTROLS = ("drift_redraw", "drift_fixed", "drift_iid", "drift_alone", "drift_nojump")
DRIFT_CM_S = 800.0


def _gaussian(points: np.ndarray, sigma: float, shift: np.ndarray, period: float | None, radius=3.) -> csr_matrix:
    """Normalized finite-radius kernel, with optional minimum-image distances."""
    n = len(points)
    origin = points + shift
    if period is not None:
        origin = np.mod(origin, period)
    target = cKDTree(points, boxsize=period)
    source = cKDTree(origin, boxsize=period)
    entries = target.sparse_distance_matrix(source, radius * sigma, output_type="coo_matrix")
    rows, cols, distances = entries.row, entries.col, entries.data
    missing = np.flatnonzero(np.bincount(cols, minlength=n) == 0)
    if missing.size:
        # A large drift at a boundary can move a prediction outside the grid.
        rows = np.r_[rows, target.query(origin[missing])[1]]
        cols = np.r_[cols, missing]
        distances = np.r_[distances, np.zeros(len(missing))]
    weights = np.exp(-0.5 * np.square(distances / sigma))
    weights /= np.bincount(cols, weights=weights, minlength=n)[cols]
    return csr_matrix((weights, (rows, cols)), shape=(n, n))


def _log_forward(loglik, kernels, prior, transition):
    """Slow path for local-only kernels if tiny paths lose floating-point support."""
    n = loglik.shape[-1]
    with np.errstate(divide="ignore"):
        matrix = np.log(transition)
        state = np.log(prior)[:, None] - np.log(n) + loglik[0]
    sparse = []
    for kernel in kernels:
        if kernel is None:
            sparse.append(None)
        else:
            rows = np.repeat(np.arange(n), np.diff(kernel.indptr))
            sparse.append((rows, kernel.indices, np.log(kernel.data)))
    for observation in loglik[1:]:
        mixed = logsumexp(state[:, None, :] + matrix[:, :, None], axis=0)
        for mode, edges in enumerate(sparse):
            if edges is None:
                state[mode] = logsumexp(mixed[mode]) - np.log(n)
            else:
                rows, cols, log_weight = edges
                state[mode].fill(-np.inf)
                np.logaddexp.at(state[mode], rows, log_weight + mixed[mode, cols])
        state += observation
    return float(logsumexp(state))


def _forward(loglik, likelihood, offset, kernels, prior, transition):
    """Vectorized across independent observations, sharing the spatial kernels."""
    # likelihood uses (time, state, batch) for sparse matrix multiplication.
    n = likelihood.shape[1]
    alpha = prior[:, None, None] * (likelihood[0] / n)
    with np.errstate(divide="ignore"):
        scale = alpha.sum(axis=(0, 1))
        score = np.log(scale)
    alpha /= np.where(scale > 0, scale, 1)
    for obs in likelihood[1:]:
        mixed = alpha if len(kernels) == 1 else np.einsum("ij,inb->jnb", transition, alpha)
        new = np.empty_like(alpha)
        for j, kernel in enumerate(kernels):
            new[j] = mixed[j].sum(axis=0) / n if kernel is None else kernel @ mixed[j]
        new *= obs
        scale = new.sum(axis=(0, 1))
        with np.errstate(divide="ignore"):
            score += np.log(scale)
        alpha = new / np.where(scale > 0, scale, 1)
    # With a uniform reset each state receives positive predictive mass.
    # Otherwise retry if underflow could materially affect the total. In the
    # peak-shifted system all factors are contractions in L1. Even discarding
    # every subnormal product therefore costs at most tiny * operation count
    # in absolute evidence. Use a conservative dense operation count.
    retry = np.zeros(len(score), dtype=bool)
    if all(k is not None for k in kernels):
        bound = np.finfo(float).tiny * 8 * len(likelihood) * (n * len(kernels)) ** 2
        retry = score <= np.log(bound / 1e-13)
    score += offset
    for i in np.flatnonzero(retry):
        score[i] = _log_forward(loglik[i], kernels, prior, transition)
    return score


class Kernels:
    """Reusable kernels for a fixed grid and nominal time step in seconds.

    The drift control replaces diffusion by a Gaussian around a displaced
    prediction. One latent heading is integrated over the entire event, with
    equal weights on eight compass directions in 2D or both signs in 1D.
    Only drift_redraw instead integrates a fresh heading at each drift step.
    """

    def __init__(self, centers, dt=0.004, period=None, *, draft=False):
        points = np.asarray(centers, dtype=float)
        if points.ndim != 2 or points.shape[1] not in (1, 2) or not len(points) or not np.isfinite(points).all():
            raise ValueError("centers must be a nonempty finite (state, 1 or 2) array")
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be positive and finite")
        if period is not None:
            if points.shape[1] != 1 or not np.isfinite(period) or period <= 0:
                raise ValueError("period requires a 1D track and a finite positive circumference")
            points = np.mod(points, period)
        self.s = 0.95 if draft else float(np.exp(-dt / 0.060))
        self.n = len(points)
        radius = 4.0 if draft else 3.0
        sigma = (85.0 if draft else 60.0) * np.sqrt(dt)
        self.hold = _gaussian(points, 2.0, np.zeros(points.shape[1]), period, radius)
        self.diff = _gaussian(points, sigma, np.zeros(points.shape[1]), period, radius)
        if points.shape[1] == 1:
            directions = np.array([[-1.0], [1.0]])
        else:
            angles = np.arange(8) * (np.pi / 4)
            directions = np.column_stack((np.cos(angles), np.sin(angles)))
        self.drift = tuple(_gaussian(points, sigma, DRIFT_CM_S * dt * d, period, radius) for d in directions)
        self.redraw = sum(self.drift[1:], self.drift[0]) / len(self.drift)

    def score(self, loglik, models=None):
        """Return one log partition function per batch item for each requested model."""
        names = MODELS if models is None else tuple(models)
        if set(names) - set(MODELS + DRIFT_CONTROLS):
            raise ValueError("unknown switching model")
        ll = np.asarray(loglik, dtype=float)
        if ll.ndim != 3 or ll.shape[-1] != self.n or not ll.size or np.isnan(ll).any() or np.isposinf(ll).any():
            raise ValueError("expected (batch, time, state) log likelihoods without NaN or +inf")
        peaks = np.max(ll, axis=2)
        peaks = np.where(np.isfinite(peaks), peaks, 0.0)
        offset = peaks.sum(axis=1)
        likelihood = np.ascontiguousarray(np.exp((ll - peaks[:, :, None]).transpose(1, 2, 0)))
        q = (1.0 - self.s) / 2
        matrix = np.full((3, 3), q)
        np.fill_diagonal(matrix, self.s)
        prior = np.full(3, 1.0 / 3)
        base = (self.hold, self.diff, None)

        def evaluate(kernels, weights=prior, transition=matrix):
            return _forward(ll, likelihood, offset, kernels, weights, transition)

        result = {}
        if "imm" in names:
            result["imm"] = evaluate(base)
        if "iid" in names:
            result["iid"] = evaluate(base, transition=np.full((3, 3), 1.0 / 3))
        if "static" in names:
            result["static"] = logsumexp(ll.sum(axis=1), axis=1) - np.log(self.n)
        if "fragmented" in names or "fixed" in names or "drift_fixed" in names:
            result["fragmented"] = (logsumexp(ll, axis=2) - np.log(self.n)).sum(axis=1)
        if "diffusion" in names or "fixed" in names:
            result["diffusion"] = evaluate((self.diff,), np.ones(1), np.ones((1, 1)))
        if "fixed" in names or "drift_fixed" in names:
            hold = evaluate((self.hold,), np.ones(1), np.ones((1, 1)))
        if "fixed" in names:
            result["fixed"] = logsumexp([hold, result["diffusion"], result["fragmented"]], axis=0) - np.log(3)
        # Duplicate the hold kernel in place of the removed mode. Lumping the
        # two identical modes preserves the retained mode's frequency and dwell.
        reduced = np.array([[1 - q, q], [2 * q, self.s]])
        for name, retained in (("hold_jump", None), ("hold_diff", self.diff)):
            if name in names:
                result[name] = evaluate((self.hold, retained), np.array([2 / 3, 1 / 3]), reduced)
        def integrate_heading(evidence):
            values = [evidence(drift) for drift in self.drift]
            return logsumexp(values, axis=0) - np.log(len(values))

        if "drift" in names:
            result["drift"] = integrate_heading(lambda d: evaluate((self.hold, d, None)))
        if "drift_redraw" in names:
            result["drift_redraw"] = evaluate((self.hold, self.redraw, None))
        if "drift_iid" in names:
            iid = np.full((3, 3), 1.0 / 3)
            result["drift_iid"] = integrate_heading(lambda d: evaluate((self.hold, d, None), transition=iid))
        if "drift_nojump" in names:
            result["drift_nojump"] = integrate_heading(lambda d: evaluate((self.hold, d), np.array([2 / 3, 1 / 3]), reduced))
        if "drift_alone" in names or "drift_fixed" in names:
            result["drift_alone"] = integrate_heading(lambda d: evaluate((d,), np.ones(1), np.ones((1, 1))))
        if "drift_fixed" in names:
            result["drift_fixed"] = logsumexp([hold, result["drift_alone"], result["fragmented"]], axis=0) - np.log(3)
        return {name: result[name] for name in names}
