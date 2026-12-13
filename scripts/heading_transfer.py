"""Signed direction transfer across disjoint neurons and independently initialized event halves."""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import log_softmax, logsumexp

from scripts.switch_kernels import Kernels, _forward, _gaussian
from scripts.switch_validation import DT, observation, pf_session, splits


def integrate(z):
    return logsumexp(z, axis=-1) - np.log(z.shape[-1])


def conditional(a, joint):
    """Proper conditional log predictions, with a different mixing rule for each."""
    logq = log_softmax(a, axis=-1)
    opposite = np.roll(logq, logq.shape[-1] // 2, axis=-1)
    given = joint - a
    signed = integrate(joint) - integrate(a)
    flipped = logsumexp(opposite + given, axis=-1)
    return {"signed": signed, "blind": np.logaddexp(signed, flipped) - np.log(2),
                "flipped": flipped, "uniform": integrate(given)}


def odd(z, directions):
    """Posterior mean heading component that changes sign on time reversal."""
    return (np.exp(log_softmax(z[..., 0, :], axis=-1)) -
            np.exp(log_softmax(z[..., 1, :], axis=-1))) @ directions / 2


def agreement(x, y):
    return np.sum(x * y, axis=-1)


class Heading:
    def __init__(self, xy, period=None, *, speed=8.0, angle=0., dt=DT, wide=True):
        self.k = k = Kernels(xy, dt=dt, period=period)
        q = (1 - k.s) / 2
        self.transition = np.full((3, 3), q)
        np.fill_diagonal(self.transition, k.s)
        self.prior = np.full(3, 1 / 3)
        phi = np.arange(8) * (np.pi / 4) + angle
        self.u = np.array([[-1.], [1.]]) if xy.shape[1] == 1 else np.stack([np.cos(phi), np.sin(phi)], axis=1)
        if speed != 8.0 or angle:
            k.drift = tuple(_gaussian(xy, 60*np.sqrt(dt), 100*speed*dt*d, period) for d in self.u)
            k.redraw = sum(k.drift[1:], k.drift[0]) / len(k.drift)
        half = len(k.drift) // 2
        self.axes = [(a + b) / 2 for a, b in zip(k.drift[:half], k.drift[half:], strict=True)]
        self.other = {"redraw": k.redraw, "d60": k.diff}
        if wide:
            for sigma in (90, 120, 180):
                self.other[f"d{sigma}"] = _gaussian(xy, sigma*np.sqrt(dt), np.zeros(xy.shape[1]), period)

    def evaluator(self, ll):
        """Reuse the held-out emissions for each observation-independent transition."""
        peaks = ll.max(axis=2)
        offset = peaks.sum(axis=1)
        likelihood = np.ascontiguousarray(np.exp((ll - peaks[:, :, None]).transpose(1, 2, 0)))

        def run(d):
            return _forward(ll, likelihood, offset, (self.k.hold, d, None), self.prior, self.transition)

        return run

    def logs(self, ll):
        """Per-heading log Z, preserving all leading batch axes."""
        shape = ll.shape[:-2]
        run = self.evaluator(ll.reshape((-1,) + ll.shape[-2:]))
        return np.stack([run(d) for d in self.k.drift], axis=-1).reshape(*shape, len(self.u))

    def predict(self, a, b):
        # a and b have shape (split, time, space).
        run = self.evaluator(np.concatenate([a, a+b]))
        z = self.logs(np.stack([a, a+b, b, a[:, ::-1], b[:, ::-1]]))
        result = conditional(z[0], z[1])
        axis = integrate(np.stack([run(d) for d in self.axes], axis=-1))
        for name, value in {"axis": axis, **{key: run(d) for key, d in self.other.items()}}.items():
            tr, joint = np.split(value, 2)
            result[name] = joint - tr
        result["whole_dot"] = agreement(odd(z[[0, 3]].swapaxes(0, 1), self.u),
                                        odd(z[[2, 4]].swapaxes(0, 1), self.u))
        # Discard one central bin for odd-length events, use independent uniform initial states.
        h = a.shape[1] // 2
        if h == 0:
            raise ValueError("event too short")
        halves = np.stack([a[:, :h], b[:, :h], a[:, -h:], b[:, -h:]])
        zh = self.logs(np.stack([halves, halves[:, :, ::-1]], axis=2))
        af, bf, al, bl = v = odd(zh, self.u)
        result["within_dot"] = (agreement(af, bf) + agreement(al, bl)) / 2
        result["across_dot"] = (agreement(af, bl) + agreement(bf, al)) / 2
        # Given early A (or B), transfer its posterior to late B (or A), with
        # no carryover of position, mode or scale. Both likelihoods have T=1.
        logq = log_softmax(zh[:2, :, 0], axis=-1)
        late = zh[[3, 2], :, 0]
        same = logsumexp(logq + late, axis=-1)
        other = logsumexp(np.roll(logq, len(self.u)//2, axis=-1) + late, axis=-1)
        result["late_vs_blind"] = (same - np.logaddexp(same, other) + np.log(2)).mean(axis=0)
        result["late_vs_uniform"] = (same - integrate(late)).mean(axis=0)
        for name, vector in zip(("af", "bf", "al", "bl"), v, strict=True):
            for i in range(self.u.shape[1]):
                result[name+str(i)] = vector[:, i]
        if not all(np.isfinite(x).all() for x in result.values()):
            raise ArithmeticError("Nonfinite heading scores")
        return result


def inputs(counts, rates, kind="identity", dt=DT):
    a, b, held = [], [], []
    for ia, ib in splits(len(rates)):
        a.append(observation(counts[:, ia], rates[ia], dt=dt)[kind])
        b.append(observation(counts[:, ib], rates[ib], dt=dt)[kind])
        held.append(counts[:, ib].sum())
    return np.stack(a), np.stack(b), np.array(held)


def analyze(name, centers, rates, events, cohort, out, period=None):
    model = Heading(centers, period)
    rows, start = [], time.perf_counter()
    for i, (eid, c) in enumerate(events):
        a, b, held = inputs(c, rates)
        scores = model.predict(a, b)
        for s, count in enumerate(held):
            rows.append(dict(session=name, animal=name.split("/")[0], cohort=cohort, event=eid, split=s,
                             bins=len(c), total=c.sum(), spikes=count, late_spikes=c[-(len(c)//2):].sum()/2,
                             **{key: value[s] for key, value in scores.items()}))
        if (i+1) % 25 == 0:
            print(name, cohort, i+1, round(time.perf_counter()-start, 1), flush=True)
    if rows:
        pd.DataFrame(rows).to_csv(out / (name.replace("/", "_") + "_" + cohort + "_transfer.csv"), index=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--session")
    p.add_argument("--animal")
    p.add_argument("--part", type=int, default=0)
    p.add_argument("--parts", type=int, default=1)
    p.add_argument("--out", type=Path, default=Path("results/heading"))
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.animal:
        from scripts.switch_dandi import ASSETS, run_session
        for name in ASSETS:
            if name.startswith(args.animal + "_"):
                run_session(name, args.out, 40, {}, analyzer=analyze)
    else:
        xy, rates, groups, count = pf_session(Path(os.environ["DATASET_ROOT"]), args.session, 40, partition=True)
        if not 0 <= args.part < args.parts:
            raise ValueError("invalid partition")
        for group, ids in groups.items():
            ids = ids[args.part::args.parts]
            analyze(args.session, xy, rates, ((i, count(i, DT)) for i in ids), group, args.out)


if __name__ == "__main__":
    main()
