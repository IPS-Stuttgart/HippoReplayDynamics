"""Forward-only exact finite-radius momentum benchmark for regular time bins.

The support is the closure of the initial pair set under all geometrically
permitted steps. No observations or top-k candidates enter its construction.
The time step is fixed, even when the final count bin has partial exposure.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree


class Momentum:
    """Reuse the same sparse pair-state transition for every event in a session."""

    def __init__(self, centers, dt=.004, *, sigma=50., initial=45., decay=.93, radius=3.):
        self.centers = np.asarray(centers, dtype=float)
        if self.centers.ndim == 1:
            self.centers = self.centers[:, None]
        if self.centers.ndim != 2 or not self.centers.size or not np.isfinite(self.centers).all():
            raise ValueError("Expected finite spatial coordinates")
        if not np.isfinite([dt, sigma, initial, decay, radius]).all() or min(dt, sigma, initial, radius) <= 0 or decay < 0:
            raise ValueError("Invalid momentum settings")
        self.n = len(self.centers)
        self._tree = cKDTree(self.centers)
        self._radius = radius
        self._sigma = sigma * np.sqrt(dt)
        self._decay = decay
        if self.n**2 > np.iinfo(np.int32).max:
            raise ValueError("Pair-state indices too large")
        self.first, self.second, self.weights = self._edges(self.centers, initial * np.sqrt(dt))
        self._build()

    def _edges(self, means, sd):
        # Match _finite_gaussian_row, including its nearest-state fallback
        # for an outward velocity whose entire support lies beyond the arena.
        neighbors = self._tree.query_ball_point(means, max(sd * self._radius, np.finfo(float).eps), return_sorted=False)
        counts = np.fromiter(map(len, neighbors), dtype=np.int32, count=len(means))
        missing = np.flatnonzero(counts == 0)
        if missing.size:
            nearest = self._tree.query(means[missing])[1]
            for i, j in zip(missing, nearest, strict=True):
                neighbors[i] = [j]
            counts[missing] = 1
        src = np.repeat(np.arange(len(means), dtype=np.int32), counts)
        dst = np.concatenate(neighbors, dtype=np.int32, casting='unsafe')
        d = self.centers[dst] - means[src]
        sq = np.einsum("ij,ij->i", d, d)
        weight = np.exp(-.5 * sq / max(sd**2, np.finfo(float).tiny))
        totals = np.bincount(src, weights=weight)
        weight = np.divide(weight, totals[src], out=1. / counts[src], where=totals[src] > 0.)
        return src, dst, weight

    def _build(self):
        # Assign a compact integer ID the first time a pair can be visited.
        # Frontier k covers the additional support needed after k transitions.
        index = np.full(self.n**2, -1, dtype=np.int32)
        pairs = np.empty_like(index)
        end = self.first.size
        pairs[:end] = self.first * self.n + self.second
        index[pairs[:end]] = np.arange(end, dtype=np.int32)
        parts = []
        self.limits = [end]
        start = 0
        while start < end:
            stop = end
            while start < stop:
                last = min(start + 32768, stop)
                prev, curr = np.divmod(pairs[start:last], self.n)
                cur_xy = self.centers[curr]
                means = cur_xy + self._decay * (cur_xy - self.centers[prev])
                source, nxt, weights = self._edges(means, self._sigma)
                codes = curr[source] * self.n + nxt
                new = np.unique(codes[index[codes] < 0])
                pairs[end:end + len(new)] = new
                index[new] = np.arange(end, end + len(new), dtype=np.int32)
                end += len(new)
                parts.append((np.bincount(source).astype(np.int32), index[codes], weights))
                start = last
            self.limits.append(end)
        self.current = pairs[:end] % self.n
        ptr = np.empty(end + 1, dtype=np.int32)
        ptr[0] = 0
        np.cumsum(np.concatenate([p[0] for p in parts]), out=ptr[1:])
        # Sorted by source. Only emit edges from pairs reachable at that step.
        dest = np.concatenate([p[1] for p in parts])
        val = np.concatenate([p[2] for p in parts])
        self.steps = []
        for left, right in zip(self.limits[:-1], self.limits[1:], strict=True):
            upto = int(ptr[left])
            self.steps.append(csr_matrix((val[:upto], dest[:upto], ptr[:left+1]), shape=(left, right), copy=False).T)

    def _log_score(self, y):
        """One event in log space when peak-shifted path weights become tiny."""
        from scipy.special import logsumexp

        alpha = y[0, self.first] + y[1, self.second] + np.log(self.weights) - np.log(self.n)
        for i in range(2, len(y)):
            step = self.steps[min(i - 2, len(self.steps) - 1)]
            values = np.repeat(alpha, np.diff(step.indptr)) + np.log(step.data)
            alpha = np.full(step.shape[0], -np.inf)
            np.logaddexp.at(alpha, step.indices, values)
            alpha += y[i, self.current[:len(alpha)]]
        return float(logsumexp(alpha))

    def score(self, loglik):
        """Return a vector of log evidences for (batch, time, position) emissions."""
        y = np.asarray(loglik, dtype=float)
        if y.ndim != 3 or y.shape[2] != self.n or not y.shape[0] or not y.shape[1] or not np.isfinite(y).all():
            raise ValueError("Expected finite nonempty (batch, time, position) log likelihoods")
        offset = y.max(axis=2)
        e = np.exp(y - offset[:, :, None]).transpose(1, 2, 0).copy()
        result = np.zeros(len(y))
        if y.shape[1] == 1:
            return offset[:, 0] + np.log(e[0].mean(axis=0))
        alpha = e[0, self.first] * e[1, self.second] * (self.weights[:, None] / self.n)
        for i in range(1, y.shape[1]):
            if i > 1:
                step = self.steps[min(i - 2, len(self.steps) - 1)]
                alpha = step @ alpha
                alpha *= e[i, self.current[:len(alpha)]]
            scale = alpha.sum(axis=0)
            alpha /= np.where(scale > 0, scale, 1.)
            with np.errstate(divide="ignore"):
                result += np.log(scale)
        # Peak-shifted emissions and stochastic transitions contract L1.
        # Bound any lost subnormal mass by the number of multiply-adds.
        bound = np.finfo(float).tiny * 8 * y.shape[1] * self.steps[-1].nnz
        retry = np.flatnonzero(result < np.log(bound / 1e-13))
        result += offset.sum(axis=1)
        for k in retry:
            result[k] = self._log_score(y[k])
        return result
