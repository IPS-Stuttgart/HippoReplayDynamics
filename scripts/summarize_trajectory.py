"""Paired animal-level estimates for the trajectory screen and early-only forecast."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from scripts.summarize_replication import DIFF, E, K, holm, select_nulls
from scripts.summarize_switch import require
from scripts.trajectory_match import match

DOC = Path(__file__).resolve().parents[1]/"docs"
KEY = [*E, "split"]
LOG2 = np.log(2.)
WHOLE = ["gain", "vs_fixed", "vs_diffusion", "signed_blind", "projection"]
EARLY = ["late", "late_reverse", "late_symmetric", "future_projection"]


def load(root):
    paths = sorted(root.rglob("*_trend.csv"), key=lambda x: x.name)
    require(len(paths) == len({p.name for p in paths}) == 38, "expected 38 unique score files")
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    f = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True).sort_values(KEY).reset_index(drop=True)
    require(not f.duplicated(KEY).any() and not f.isna().any().any(), "missing or duplicate split")
    require(np.isfinite(f.drop(columns=K).to_numpy(float)).all(), "nonfinite scores")
    require(set(f.split) == set(range(5)) and f.groupby(E).size().eq(5).all(), "split coverage")
    require((f.train.ge(f.active) & f.active.le(f.bins) & f.early_train.le(f.train) & f.early_active.le(f.bins//2)
             & f.spikes.ge(f.late_spikes) & f.late_spikes.ge(0) & f.previous.isin([0, 1])).all(), "counts")
    for prefix in ("", "early_"):
        require(f[prefix+"p"].between(.005, 1).all() and f[prefix+"r2"].between(0., 1.+1e-10).all(), "screen")
    require(f.assign(total=f.train+f.spikes).groupby(E)[["previous", "bins", "total"]].nunique().eq(1).all().all(), "events")
    verify_coverage(f)
    return f, hashes


def verify_coverage(f):
    old = DOC/"replay-replication-20261213"
    pf = DOC/"replay-direction-20261213"
    q = pd.read_csv(old/"sessions.csv")
    q = q[q.status == "ok"].set_index(K).sort_index()
    ext = f[f.task != "pf"]
    require(ext.groupby(K).size().eq(q.eligible*5).all(), "external session coverage")
    prev = ext[ext.previous == 1]
    require(prev.groupby(K).size().eq(q.selected*5).all(), "external panel")
    original = f[f.task == "pf"]
    sessions = pd.read_csv(pf/"sessions.csv")
    n = sessions[sessions.panel == "all_pf"].set_index("session").events
    require(original.groupby("session").size().eq(n*5).all() and original.previous.eq(1).all(), "open field")
    # The earlier external scores averaged splits before forming the animal ratio.
    expected = pd.read_csv(old/"by_animal.csv")
    expected = expected[expected.panel == "full"].set_index(["task", "animal"])
    for (task, a), g in prev.groupby(["task", "animal"]):
        for x, y in [("ms96", "redraw"), ("ms96", "signed"), ("signed", "blind"), ("ms96", "d60")]:
            np.testing.assert_allclose(bits(g[x]-g[y], g.spikes), expected.loc[(task, a), x+"_"+y], atol=1e-9, rtol=0)
    prior = pd.read_csv(pf/"by_animal.csv")
    for animal, g in original.groupby("animal"):
        for reference in ("redraw", "signed", "d60"):
            target = prior[(prior.panel == "full") & (prior.animal == animal) & (prior.model == "ms96") & (prior.reference == reference)]
            np.testing.assert_allclose(bits(g.ms96-g[reference], g.spikes), target.bits_per_spike.item(), atol=1e-9, rtol=0)


def bits(value, counts):
    return value.sum()/(LOG2*counts.sum()) if counts.sum() else np.nan


def contrasts(f):
    scales = select_nulls(f, DIFF[1:])
    f["scale"] = [scales[k] for k in zip(f.task, f.animal, strict=True)]
    f["vs_diffusion"] = f.ms96 - np.select([f.scale == s for s in DIFF[1:]], [f[s] for s in DIFF[1:]], default=np.nan)
    f["gain"] = f.ms96-f.redraw
    f["vs_fixed"] = f.ms96-f.signed
    f["signed_blind"] = f.signed-f.blind
    return f


def estimates(g, early):
    if early:
        return {**{key: bits(g[key], g.late_spikes) for key in EARLY[:-1]},
                "future_projection": g.future_projection.mean()}
    return {**{key: bits(g[key], g.spikes) for key in WHOLE[:-1]}, "projection": g.projection.mean()}


def arm(g, early, name):
    prefix = "early_" if early else ""
    val = estimates(g, early)
    val.update(events=len(g.drop_duplicates(E)), sessions=g.session.nunique(), mean_ms=g.bins.mean()*4,
               mean_train=g[prefix+"train"].mean(), mean_active=g[prefix+"active"].mean(),
               mean_span=g[prefix+"span"].mean(), held=int(g.late_spikes.sum() if early else g.spikes.sum()))
    return {name+"_"+k: v for k, v in val.items()}


def paired(f, panel, *, early=False, excursion=0., scale=1.):
    pairs = match(f, early=early, excursion=excursion, scale=scale)
    metrics = EARLY if early else WHOLE
    rows = []
    if pairs.empty:
        return rows
    a, b = [f.loc[pairs[c]].reset_index(drop=True) for c in ("high", "control")]
    require(a[K+["split"]].equals(b[K+["split"]]) and not a.event.eq(b.event).any(), "pair identity")
    require(pairs.high.is_unique and pairs.control.is_unique, "control reuse")
    for (task, animal), g in a.groupby(["task", "animal"]):
        ctrl = b.loc[g.index]
        info = {"panel": panel, "task": task, "animal": animal, "pairs": len(g),
                "events_union": len(pd.concat([g, ctrl]).drop_duplicates(E)), "scale": g.scale.iloc[0],
                **arm(g, early, "high"), **arm(ctrl, early, "control")}
        for key in metrics:
            info["diff_"+key] = info["high_"+key]-info["control_"+key]
        rows.append(info)
    return rows


def coverage(f):
    events = f.drop_duplicates(E)
    rows = []
    for (task, animal), g in f.groupby(["task", "animal"]):
        x = events[(events.task == task) & (events.animal == animal)]
        eligible = g[(g.bins >= 20) & (g.active >= 6)]
        candidates = eligible[eligible.p <= .05]
        rows.append({"task": task, "animal": animal, "sessions": x.session.nunique(), "events": len(x),
                     "new": int(x.previous.eq(0).sum()), "long": int(x.bins.ge(20).sum()),
                     "new_long": int(((x.previous == 0) & (x.bins >= 20)).sum()), "eligible_splits": len(eligible),
                     "candidate_splits": len(candidates), "events_with_candidate_split": len(candidates.drop_duplicates(E)),
                     "scale": g.scale.iloc[0]})
    return pd.DataFrame(rows)


def aggregate(animals, early):
    summary = []
    for (panel, task), g in animals.groupby(["panel", "task"]):
        for metric in EARLY if early else WHOLE:
            frame = g[g["diff_"+metric].notna()]
            v = frame["diff_"+metric]
            pos, neg = (v > 1e-12).sum(), (v < -1e-12).sum()
            summary.append({"panel": panel, "task": task, "metric": metric, "animals": len(v),
                            "pairs": frame.pairs.sum(), "high_events": frame.high_events.sum(),
                            "control_events": frame.control_events.sum(), "unique_events": frame.events_union.sum(),
                            "high": frame["high_"+metric].mean(), "control": frame["control_"+metric].mean(),
                            "diff": v.mean(), "median_diff": v.median(), "positive_diff": pos, "negative_diff": neg,
                            "positive_high": (frame["high_"+metric] > 1e-12).sum()})
    return pd.DataFrame(summary)


def duration(f):
    records, slopes = [], []
    for (task, animal), frame in f.groupby(["task", "animal"]):
        for low, high in [(0, 80), (80, 120), (120, 160), (160, 240), (240, 320), (320, 500), (500, 1004)]:
            data = frame[(frame.bins*4 >= low) & (frame.bins*4 < high)]
            if len(data):
                records.append({"task": task, "animal": animal, "min_ms": low, "below_ms": high, "events": len(data)//5,
                                **estimates(data, False)})
        if task not in ("linear", "pf"):
            continue
        g = frame[(frame.bins*4).between(100, 496) & frame.spikes.gt(0)]
        # Weighted partial regression with an intercept for every session and split.
        z = np.log1p(g.train.to_numpy(float))
        design = np.column_stack([g.bins.to_numpy()/25., z, z**2, z**3])
        y = g[WHOLE[:-1]].to_numpy()/(LOG2*g.spikes.to_numpy()[:, None])
        w = g.spikes.to_numpy()[:, None]
        xy = np.column_stack([design, y])
        for idx in g.groupby(["session", "split"]).indices.values():
            xy[idx] -= np.average(xy[idx], axis=0, weights=w[idx, 0])
        xy *= np.sqrt(w)
        require(np.linalg.matrix_rank(xy[:, :4]) == 4, "underidentified duration model")
        beta = np.linalg.lstsq(xy[:, :4], xy[:, 4:], rcond=None)[0][0]
        slopes.append({"task": task, "animal": animal, "events_with_test_spikes": len(g.drop_duplicates(E)),
                       **dict(zip(WHOLE[:-1], beta, strict=True))})
    return pd.DataFrame(records), pd.DataFrame(slopes)


def summarize(f):
    long = f[f.bins >= 20]
    first = long[long.previous == 0]
    panels = [
        ("long", long, {}), ("tight", long, {"scale": .5}), ("span12", long, {"excursion": 12.}),
        ("short", f[f.bins < 20], {}), ("new_long", first, {}), ("new_all", f[f.previous == 0], {}),
    ]
    records = [r for label, frame, kwargs in panels for r in paired(frame, label, **kwargs)]
    early_records = [r for label, frame, kwargs in panels if label in ("long", "span12", "tight", "new_long")
                     for r in paired(frame, label, early=True, **kwargs)]
    full, early = pd.DataFrame(records), pd.DataFrame(early_records)
    require(not full.empty and not early.empty, "no matched ripple pairs for a required analysis")
    output = {}
    for label, data, use_early in [("whole", full, False), ("early", early, True)]:
        output[label+"_animals"] = data
        adequate = data[(data.panel == "long") & (data.high_events >= 10)].assign(panel="min10")
        output[label] = aggregate(pd.concat([data, adequate]), use_early)
    primary = output["whole"].query("panel == 'long' and metric == 'gain'").copy()
    primary["sign_p"] = [binomtest(int(a), int(a+b)).pvalue if a+b else 1.
                         for a, b in zip(primary.positive_diff, primary.negative_diff, strict=True)]
    primary["holm"] = holm(primary.sign_p)
    output["primary"] = primary
    output["coverage"] = coverage(f)
    output["duration"], output["slopes"] = duration(f)
    # Scores without any trend filter, including previously unexamined events.
    raw = []
    for name, group in [("all", f), ("new", f[f.previous == 0]), ("long", long), ("short", f[f.bins < 20])]:
        for (task, animal), g in group.groupby(["task", "animal"]):
            raw.append({"panel": name, "task": task, "animal": animal, "events": len(g)//5,
                        **estimates(g, False), **estimates(g, True)})
    output["unmatched"] = pd.DataFrame(raw)
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    f, hashes = load(args.inputs)
    output = summarize(contrasts(f))
    args.out.mkdir(exist_ok=True, parents=True)
    for label, frame in output.items():
        frame.to_csv(args.out/(label+".csv"), index=False, float_format="%.10g")
    (args.out/"inputs.json").write_text(json.dumps(hashes, indent=2, sort_keys=True)+"\n")
    print(output["primary"].to_string(index=False))


if __name__ == "__main__":
    main()
