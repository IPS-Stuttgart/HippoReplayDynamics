"""Audit motion-prior-free spatial trends, averaging events within each animal."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.summarize_switch import require

DOC = Path(__file__).resolve().parents[1]/"docs"
ANIMAL = ["task", "animal"]
SESSION = [*ANIMAL, "session"]
EVENT = [*SESSION, "event"]
PANEL = ["task", "panel", "width_ms", "lag_ms"]


def validate(f, reference):
    keys = [*EVENT, "panel", "width_ms", "lag_ms"]
    require(not f.duplicated(keys).any() and not f[keys].isna().any().any(), "duplicate or missing lag key")
    require(f.panel.isin(["all", "center160"]).all() and f.width_ms.isin([16, 32]).all(), "invalid panel")
    ints = f[["event", "bins", "lag_ms"]].to_numpy(dtype=float)
    require(np.isfinite(ints).all() and np.array_equal(ints, np.floor(ints)) and (ints >= 0).all(), "invalid bin or event")
    require(f.bins.ge(4).all() and f.groupby(EVENT).bins.nunique().eq(1).all(), "inconsistent event length")
    require(f["dot"].abs().le(1.+1e-10).all() and f.signal_fraction.between(0, 1).all(), "invalid score")
    require((f["dot"].abs() <= f.signal_fraction + 1e-10).all(), "score exceeds supported fraction")
    events = f.drop_duplicates(EVENT)
    observed = events.assign(long=events.bins.ge(20)).groupby(ANIMAL).agg(
        events=("event", "size"), sessions=("session", "nunique"), long=("long", "sum"))
    expected = reference.set_index(ANIMAL).sort_index()[["events", "sessions", "long"]]
    require(observed.equals(expected), "animal coverage or duration totals")
    center = f.panel.eq("center160")
    rat = f.task.isin(["linear", "pf"])
    eligible = rat & f.bins.ge(40) & f.width_ms.eq(32)
    require((~center | eligible).all(), "invalid central window")
    windows = (4*f.bins//f.width_ms).mask(center, 5)
    valid = (f.lag_ms % f.width_ms == 0) & (f.lag_ms//f.width_ms < np.minimum(5, windows))
    require(valid.all(), "unsupported window or lag")
    # Unique keys and a legal subset of offsets attaining the maximum number of
    # rows per event together prove that no supported width or lag is missing.
    size = np.minimum(5, events.bins//4) + np.minimum(5, events.bins//8)
    size += 5*(events.task.isin(["linear", "pf"]) & events.bins.ge(40))
    require(len(f) == size.sum(), "incomplete per-event lag coverage")
    groups = [*SESSION, "panel", "width_ms", "lag_ms", "nwin"]
    singleton = f.assign(nwin=windows).groupby(groups).event.transform("size").eq(1)
    require((f.other.isna() == singleton).all() and f.other.dropna().abs().le(1.+1e-10).all(), "other-event support")


def load(inputs):
    files = sorted((inputs/"slope").rglob("*_trendcheck.csv"), key=lambda p: p.name)
    require(len(files) == len({p.name for p in files}) == 33, "expected 33 trend files")
    frames, hashes = [], {}
    for path in files:
        frame = pd.read_csv(path)
        require(not frame.empty and frame[ANIMAL].drop_duplicates().shape[0] == 1, "mixed or empty files")
        t, a, s = frame.iloc[0][SESSION]
        name = s.replace("/", "_") if t == "pf" else a
        require(path.name == f"{t}_{name}_trendcheck.csv" and (t != "pf" or frame.session.eq(s).all()), "file key mismatch")
        frames.append(frame)
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    f = pd.concat(frames, ignore_index=True)
    previous = DOC/"replay-trajectory-20261213"
    validate(f, pd.read_csv(previous/"coverage.csv"))
    old = pd.read_csv(previous/"lag_animals.csv").query("lag_ms == 0").set_index(ANIMAL).sort_index()
    center = f[f.panel.eq("center160") & f.lag_ms.eq(0)]
    require(center.groupby(ANIMAL).size().equals(old.events) and center.other.notna().all(), "center160 coverage")
    return f, hashes


def summaries(f):
    # Common panels use exactly the same events at zero, one and two widths.
    include = f.panel.eq("all") & (4*f.bins >= 3*f.width_ms) & (f.lag_ms <= 2*f.width_ms)
    z = pd.concat([f, f[include].assign(panel="common")], ignore_index=True)
    z["adjusted"] = z["dot"]-z.other
    a = z.groupby([*PANEL, "animal"], as_index=False).agg(
        events=("event", "size"), sessions=("session", "nunique"), adjusted_events=("adjusted", "count"),
        dot=("dot", "mean"), adjusted=("adjusted", "mean"), signal_fraction=("signal_fraction", "mean"))
    a["adjusted_coverage"] = a.adjusted_events/a.events
    rows = []
    for key, g in a.groupby(PANEL):
        row = dict(zip(PANEL, key, strict=True))
        rows.append({**row, "animals": len(g), "events": g.events.sum(), "adjusted_animals": g.adjusted.count(),
                     "adjusted_events": g.adjusted_events.sum(), "adjusted_coverage": g.adjusted_events.sum()/g.events.sum(),
                     "dot": g["dot"].mean(), "dot_positive": (g["dot"] > 1e-12).sum(),
                     "adjusted": g.adjusted.mean(), "adjusted_positive": (g.adjusted > 1e-12).sum(),
                     "signal_fraction": g.signal_fraction.mean()})
    return a, pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    frame, hashes = load(args.inputs)
    a, summary = summaries(frame)
    args.out.mkdir(exist_ok=True, parents=True)
    a.to_csv(args.out/"trend_animals.csv", index=False, float_format="%.10g")
    summary.to_csv(args.out/"trend_summary.csv", index=False, float_format="%.10g")
    (args.out/"trend_inputs.json").write_text(json.dumps(hashes, indent=2, sort_keys=True)+"\n")
    print(summary[summary.panel == "center160"].to_string(index=False))


if __name__ == "__main__":
    main()
