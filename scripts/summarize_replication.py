"""Audit, pair and summarize the external replay experiment at animal level."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from scripts.replicate_direction import LIMIT, MANIFEST
from scripts.summarize_switch import require

K = ["task", "animal", "session"]
E = [*K, "event"]
COUNTS = ["bins", "total", "spikes", "late_spikes", "empty_splits", "moved"]
LATE = ["late", "late_sign", "late_vs_reversed", "late_fixed"]
ORDER = ["within", "across", "other_events", "adjusted"]
DIFF = ["d30", "d45", "d60", "d75", "d90", "d120", "d180"]
PAIRS = [
    ("ms96", "redraw"), ("signed", "redraw"), ("signed", "blind"), ("signed", "axis"),
    ("ms96", "signed"), ("ms24", "redraw"), ("ms192", "redraw"), ("slow96", "slow0"),
    ("shuffle96", "shuffle0"), *(("ms96", d) for d in DIFF),
]
PRIMARY = "ms96_redraw"


def manifest():
    records = [(task, s["animal"], s["session"]) for task, group in json.loads(MANIFEST.read_text()).items() for s in group]
    records += [("linear", *s.split("/")) for s in MANIFEST.with_name("replication_kf_sessions.txt").read_text().splitlines()]
    require(len(records) == len(set(records)) == 242, "session manifest")
    return set(records)


def read(root, label, expected, hashes):
    animals = {(t, a) for t, a, _ in expected}
    paths = sorted(root.rglob(f"*_{label}.csv"))
    frames = []
    for p in paths:
        f = pd.read_csv(p)
        t, a = f.iloc[0][["task", "animal"]]
        require((t, a) in animals and p.name == f"{t}_{a}_{label}.csv", "unexpected file")
        animals.remove((t, a))
        require((f.task == t).all() and (f.animal == a).all(), "mixed animals")
        hashes[root.name+"/"+p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
        frames.append(f)
    require(not animals, f"missing {label} files {animals}")
    return pd.concat(frames, ignore_index=True)


def validate(f, q, expected):
    require(not q.duplicated(K).any() and set(q[K].itertuples(index=False, name=None)) == expected, "wrong session set")
    require(not f.duplicated(E).any() and not f[E].isna().any().any(), "duplicate or missing event key")
    require(q.status.isin(["ok", "few_cells", "no_events", "short_run"]).all(), "unknown exclusion")
    require((q.selected == np.where(q.status.eq("ok"), np.minimum(q.eligible, LIMIT), 0)).all(), "session budget")
    counts = f.groupby(K).size()
    sizes = q.set_index(K).selected
    require(counts.index.isin(sizes.index).all() and counts.reindex(sizes.index, fill_value=0).eq(sizes).all(), "event count")
    require((f.bins.between(4, 250) & f.moved.between(0, f.total) & f.spikes.between(0, f.total)
             & f.late_spikes.between(0, f.total/2) & f.empty_splits.between(0, 5)).all(), "invalid count")
    require(np.allclose(f.spikes*5, np.round(f.spikes*5)) and (f.spikes.eq(0) == f.empty_splits.eq(5)).all(), "split counts")
    require(np.isfinite(f.drop(columns=K).to_numpy(dtype=float)).all(), "nonfinite score")


def load(root):
    hashes, expected = {}, manifest()
    records = []
    for name in ("repeat", "order"):
        f = read(root/name, "events", expected, hashes).sort_values(E).reset_index(drop=True)
        q = read(root/name, "qc", expected, hashes).sort_values(K).reset_index(drop=True)
        validate(f, q, expected)
        records.append((f, q))
    (f, q), (g, r) = records
    pd.testing.assert_frame_equal(q, r, check_exact=False, rtol=1e-10, atol=1e-10)
    pd.testing.assert_frame_equal(f[E+COUNTS], g[E+COUNTS])
    np.testing.assert_allclose(g.adjusted, g.across-g.other_events, atol=1e-12)
    linear = f[f.task == "linear"]
    for a, b in [("blind", "uniform"), ("axis", "redraw"), ("late", "late_sign")]:
        np.testing.assert_allclose(linear[a], linear[b], atol=1e-10, rtol=0)
    return pd.concat([f, g[ORDER]], axis=1).merge(q[K+["medication"]], on=K, validate="m:1"), q, hashes


def select_nulls(f, grid):
    """Use only the other animals' full data to choose a scale in each task."""
    best = {}
    for task, g in f.groupby("task"):
        sums = g.groupby("animal")[["spikes", *grid]].sum()
        require(len(sums) > 1 and (sums.spikes > 0).all(), "insufficient training animals")
        gains = sums[grid].sub(sums.d60, axis=0).div(sums.spikes, axis=0)
        for animal in gains.index:
            best[task, animal] = gains.drop(index=animal).mean().idxmax()
    return best


def score(g, chosen, moving):
    denom = g.spikes.sum()*np.log(2)
    late_denom = g.late_spikes.sum()*np.log(2)
    require(min(denom, late_denom) > 0, "empty animal")
    out = {a+"_"+b: (g[a]-g[b]).sum()/denom for a, b in PAIRS}
    out["above_shuffle"] = out[PRIMARY]-out["shuffle96_shuffle0"]
    out["ms96_selected"] = out["ms96_"+chosen]
    out["ms96_mobile"] = out["ms96_"+moving]
    out.update({m: g[m].sum()/late_denom for m in LATE})
    out.update({m: g[m].mean() for m in ORDER})
    return out


def holm(p):
    order = np.argsort(p)
    adjusted = np.maximum.accumulate(np.array(p)[order]*np.arange(len(order), 0, -1))
    return np.minimum(adjusted[np.argsort(order)], 1.)


def tables(f):
    nulls, moving = select_nulls(f, DIFF), select_nulls(f, DIFF[1:])
    rows, summaries, tests = [], [], []
    for panel, subset in [("full", f), ("long", f[f.bins >= 20]), ("saline", f[f.medication == "saline"])]:
        for task, data in subset.groupby("task"):
            values = []
            for a, g in data.groupby("animal"):
                chosen, mobile = nulls[task, a], moving[task, a]
                scores = score(g, chosen, mobile)
                rows.append({"panel": panel, "task": task, "animal": a, "events": len(g), "sessions": g.session.nunique(),
                             "spikes": g.spikes.sum(), "late_spikes": g.late_spikes.sum(),
                             "selected": chosen, "mobile": mobile, **scores})
                values.append(scores)
            table = pd.DataFrame(values)
            for key, val in table.items():
                unit = "dot" if key in ORDER else "bits_per_late_spike" if key in LATE else "bits_per_spike"
                npos, nneg = int((val > 1e-12).sum()), int((val < -1e-12).sum())
                record = {"panel": panel, "task": task, "events": len(data), "animals": len(val), "contrast": key,
                          "unit": unit, "mean": val.mean(), "median": val.median(), "minimum": val.min(), "maximum": val.max(),
                          "positive": npos, "negative": nneg}
                summaries.append(record)
                if panel == "full" and key == PRIMARY:
                    tests.append({**record, "two_sided": binomtest(npos, npos+nneg).pvalue})
    tests = pd.DataFrame(tests)
    tests["holm"] = holm(tests.two_sided)
    return pd.DataFrame(rows), pd.DataFrame(summaries), tests


def coverage(f, q):
    rows = []
    for task, g in f.groupby("task"):
        qq = q[q.task == task]
        rows.append({"task": task, "animals": g.animal.nunique(), "sessions": len(qq),
                     "scored": (qq.selected > 0).sum(), "eligible": qq.eligible.sum(),
                     "events": len(g), "median_ms": g.bins.median()*4, "at_least_80ms": (g.bins >= 20).sum(),
                     "median_total": g.total.median(), "zero_population": (g.total == 0).sum(),
                     "empty_splits": g.empty_splits.sum(), "held_out": g.spikes.sum(),
                     "moved_fraction": g.moved.sum()/g.total.sum()})
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    f, q, hashes = load(args.inputs)
    by_animal, contrasts, primary = tables(f)
    args.out.mkdir(exist_ok=True, parents=True)
    columns = K + ["status", "run_seconds", "cells_input", "units", "states", "native_in_epoch",
                   "eligible", "selected", "medication", "novelty", "stationary_backsteps"]
    for name, data in [("by_animal", by_animal), ("contrasts", contrasts), ("primary", primary),
                       ("sessions", q[columns]), ("coverage", coverage(f, q))]:
        data.to_csv(args.out/(name+".csv"), index=False, float_format="%.12g")
    (args.out/"checks.json").write_text(json.dumps(hashes, indent=2, sort_keys=True)+"\n")
    print(primary.to_string(index=False))


if __name__ == "__main__":
    main()
