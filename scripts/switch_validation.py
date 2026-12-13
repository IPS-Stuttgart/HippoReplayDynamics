"""Joint held-out population prediction under matched switching controls."""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from zlib import crc32

import numpy as np
import pandas as pd
from scipy.special import gammaln

from scripts.switch_kernels import Kernels

DT = 0.004
SEED = 20261213
N_SPLITS = 5
N_SHUFFLES = 19


def observation(counts, rates, dt=DT, gain=2.0):
    """Return normalized Poisson and within-population multinomial log emissions."""
    r = np.asarray(rates, dtype=float)
    c = np.asarray(counts, dtype=float)
    if not np.isfinite(r).all() or np.any(r <= 0) or not np.isfinite(c).all() or (c < 0).any() or (c != np.floor(c)).any():
        raise ValueError("invalid rates or counts")
    total = c.sum(axis=1, keepdims=True)
    joint = c @ np.log(r) - gammaln(1 + c).sum(axis=1, keepdims=True)
    norm = r.sum(axis=0)
    return {
        "poisson": joint + total * np.log(dt * gain) - norm * (dt * gain),
        "identity": joint - total * np.log(norm) + gammaln(1 + total),
    }


def sample_later(run_ids, starts, limit, seed):
    """Disjoint from the old first 20 indices, one draw per temporal rank stratum."""
    later = np.asarray(run_ids, dtype=int)[20:]
    later = later[np.argsort(np.asarray(starts)[later], kind="stable")]
    rng = np.random.default_rng(seed)
    if len(later) < limit or limit < 1:
        raise ValueError("insufficient eligible run events")
    return [int(rng.choice(chunk)) for chunk in np.array_split(later, limit)]


def pf_session(root, name, limit, *, followup=False, partition=False):
    from hipporeplayimm.data import load_replay_session
    from hipporeplayimm.encoding import EmissionConfig, EncodingConfig, build_emissions, fit_place_field_encoding

    s = load_replay_session(root / name)
    enc = fit_place_field_encoding(s, EncodingConfig(bin_size_cm=6.0, smoothing_sigma_bins=2.0, min_speed_cm_s=5.0, exclude_ripple_intervals=True))
    ids = s.ripple_indices_in_run()
    chosen = sample_later(ids, s.ripple_events[:, 0], limit, SEED + crc32(name.encode()))
    first_draw = chosen
    if followup or partition:
        remaining = ids[~np.isin(ids, chosen)]
        chosen = sample_later(remaining, s.ripple_events[:, 0], limit, SEED + crc32(name.encode()) + 100000)
    print(name, "RUN candidates", len(ids), "encoder", enc.rates_hz.shape, flush=True)

    def count(event, dt):
        e = build_emissions(s, enc, int(event), EmissionConfig(time_bin_s=dt, spike_rate_scale=2.0))
        return e.spike_counts[np.isclose(e.bin_durations, dt, atol=1e-9, rtol=0)]

    if partition:
        previous = {"early": ids[:20].tolist(), "later": first_draw, "direction": chosen}
        used = {i for group in previous.values() for i in group}
        if len(used) != 20 + 2 * limit:
            raise ValueError("overlapping cohorts")
        groups = {**previous, "remaining": [int(i) for i in ids if i not in used]}
        return enc.bin_centers, enc.rates_hz, groups, count
    return enc.bin_centers, enc.rates_hz, chosen, ids[:20].tolist(), count


def splits(n):
    if n < 2:
        raise ValueError("at least two cells required")
    for i in range(N_SPLITS):
        order = np.random.default_rng(20260804 + i).permutation(n)
        ntest = min(n - 1, max(1, round(.30 * n)))
        yield order[ntest:], order[:ntest]


def batch_score(k, ll, models=None):
    """Limit peak working memory for long events."""
    batch = max(1, min(40, 3_000_000 // ll.shape[1] // ll.shape[2]))
    out = [k.score(ll[i:i + batch], models) for i in range(0, len(ll), batch)]
    return {name: np.concatenate([chunk[name] for chunk in out]) for name in out[0]}


def predictive(k, rates, counts):
    """Evaluate log E_{x|A,T} p(B|x), integrating the entire path jointly."""
    observations, metadata = [], []
    for split, (a, b) in enumerate(splits(len(rates))):
        train = observation(counts[:, a], rates[a])
        test = observation(counts[:, b], rates[b])
        for kind in ("poisson", "identity"):
            for temp in (0.3, 1.0):
                inference = train[kind] / temp
                observations.extend((inference, inference + test[kind]))
                metadata.append({"split": split, "observation": kind, "temperature": temp,
                                     "spikes": int(counts[:, b].sum()), "train_cells": len(a), "test_cells": len(b)})
    scores = batch_score(k, np.stack(observations))
    for model, z in scores.items():
        if not np.isfinite(z).all():
            raise ArithmeticError(f"invalid {model} log evidence")
        for row, delta in zip(metadata, z[1::2] - z[::2], strict=True):
            row[model] = float(delta)
    return metadata


def order_control(k, rates, counts, seed, n_shuffles=N_SHUFFLES):
    """Synchronously permute complete population bins. Test all events, without a winner filter."""
    ll = observation(counts, rates)["poisson"]
    rng = np.random.default_rng(seed)
    scores = batch_score(k, np.stack([ll] + [ll[rng.permutation(len(ll))] for _ in range(n_shuffles)]), ("imm", "iid", "fragmented"))
    ref = scores["fragmented"]
    if not np.allclose(ref, ref[0], atol=1e-7, rtol=0):
        raise ArithmeticError("independent-position evidence changed under bin shuffle")
    z = k.score(ll[None, :, :], ("fixed",))["fixed"][0]
    log_prior_none = (len(ll) - 1) * np.log(k.s)
    log_post_none = log_prior_none + z - scores["imm"][0]
    if log_post_none > 1e-7:
        raise ArithmeticError("invalid posterior probability")
    result = {"prior_switch": -np.expm1(log_prior_none), "posterior_switch": -np.expm1(min(log_post_none, 0.)),
                  "log_bf_imm_fixed": scores["imm"][0] - z}
    for other in ("fragmented", "iid"):
        d = scores["imm"] - scores[other]
        result[other + "_real"] = d[0]
        result[other + "_null"] = d[1:].mean()
        result[other + "_excess"] = d[0] - d[1:].mean()
        result.update({f"{other}_shuffle_{i:02d}": v for i, v in enumerate(d[1:])})
    return result


def analyze(name, centers, rates, events, cohort, out, period=None):
    kernel = Kernels(centers, period=period)
    prefix = name.replace("/", "_")
    start = time.perf_counter()
    scores, order = [], []
    for i, (eid, counts) in enumerate(events):
        if counts.shape[0] < 2:
            raise ValueError(f"{name} event {eid} has fewer than two complete bins")
        info = {"cohort": cohort, "animal": name.split("/")[0], "session": name, "event": int(eid), "bins": len(counts), "total": int(counts.sum())}
        scores += [{**info, **r} for r in predictive(kernel, rates, counts)]
        order.append({**info, **order_control(kernel, rates, counts, SEED + crc32(name.encode()) + int(eid))})
        if i == 0 or (i+1) % 10 == 0:
            print(name, cohort, i+1, "events in", round(time.perf_counter() - start, 2), "seconds", flush=True)
    for rows, suffix in ((scores, "scores"), (order, "order")):
        pd.DataFrame(rows).to_csv(out / f"{prefix}_{cohort}_{suffix}.csv", index=False)


def main():
    from scripts import switch_hc11 as hc
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["pf", "hc11"], default="pf")
    parser.add_argument("--root", type=Path)
    parser.add_argument("--session")
    parser.add_argument("--limit", type=int, default=40)
    parser.add_argument("--early", type=int, default=20)
    parser.add_argument("--out", type=Path, default=Path("results/switch"))
    parser.add_argument("--bridge", action="store_true")
    parser.add_argument("--only-bridge", action="store_true")
    a = parser.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.dataset == "pf":
        root = a.root or Path(os.environ["DATASET_ROOT"])
        xy, rates, later, early, count = pf_session(root, a.session, a.limit)
        if not a.only_bridge:
            for cohort, ids in (("later", later), ("early", early[:a.early])):
                if ids:
                    analyze(a.session, xy, rates, [(i, count(i, DT)) for i in ids], cohort, a.out)
        if a.bridge or a.only_bridge:
            from scripts.switch_bridge import bridge
            bridge(a.session, xy, rates, later, early[:a.early], count, a.out)
    else:
        root = a.root or hc.DEFAULT_ROOT
        names = [a.session] if a.session else hc.sessions(root)
        if not names:
            raise RuntimeError("no native hc-11 sessions")
        status = {}
        for name in names:
            try:
                centers, rates, events = hc.load(root, name, a.limit, SEED)
                period = hc.period(root, name)
            except ValueError as e:
                print("excluded", name, str(e))
                status[name] = str(e)
                continue
            analyze(name, centers, rates, events, "hc11", a.out, period)
            status[name] = {"events": len(events), "cells": len(rates), "track_period_cm": period}
        (a.out / "hc11_status.json").write_text(json.dumps(status, indent=2))
        if not any(isinstance(v, dict) for v in status.values()):
            raise RuntimeError("no analyzed hc-11 sessions")


if __name__ == "__main__":
    main()
