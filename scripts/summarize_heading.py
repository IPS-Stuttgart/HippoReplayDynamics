"""Audit independent score exports, then average across splits and equally across animals."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.heading_sensitivity import sample
from scripts.summarize_switch import require

E = ["animal", "session", "event"]
K = [*E, "split"]
M = [*K, "total", "bins", "spikes"]
LOG2 = np.log(2.)
COUNTS = {"early": 160, "later": 320, "direction": 320, "remaining": 2043, "hc11_dandi": 320}


def read(root, label, n):
    files = sorted(root.rglob("*_"+label+".csv"))
    require(len(files) == n, f"{len(files)} files for {label}, expected {n}")
    return pd.concat([pd.read_csv(p) for p in files], ignore_index=True)


def complete(f, n, extra=(), repeats=1):
    require(len(f) == n * 5 * repeats and not f.duplicated([*K, *extra]).any(), "key coverage")
    require(set(f.split) == set(range(5)) and (f.groupby(E).size() == 5*repeats).all(), "split count")
    require(f.session.nunique() == 8 and f.animal.nunique() == 4, "animals or sessions")


def finite(f, cols):
    require(np.isfinite(f[cols]).all().all(), "missing or nonfinite scores")


def match(f, g, scores=(), keys=M):
    require(len(f) == len(g) and not f.duplicated(keys).any() and not g.duplicated(keys).any(), "key mismatch")
    paired = f.merge(g, on=keys, validate="1:1", suffixes=("", "_alt"))
    require(len(paired) == len(g), "mismatched events, counts or splits")
    for score in scores:
        np.testing.assert_allclose(paired[score], paired[score+"_alt"], atol=1e-8, rtol=0)
    return paired


def verify_primary(root):
    f = read(root, "transfer", 60)
    require(set(f.cohort) == set(COUNTS), "unexpected cohorts")
    finite(f, ["redraw", "signed", "axis", "blind", "d60", "d90", "d120", "d180", "whole_dot",
               "within_dot", "across_dot", "late_vs_blind", "late_vs_uniform", "late_spikes"])
    for name, n in COUNTS.items():
        complete(f[f.cohort == name], n)
    pf = f[f.cohort != "hc11_dandi"]
    complete(pf, 2843)
    require(pf.groupby("session").event.nunique().tolist() == [304, 496, 119, 159, 406, 328, 643, 388], "PF catalog")
    for label, count, columns in (("direction", 8, ["signed", "redraw", "d60"]), ("scores", 24, ["signed", "d60"])):
        old = read(root, label, count)
        old = old[(old.observation == "identity") & (old.temperature == 1)]
        new = f[f.cohort.isin(old.cohort.unique())]
        old = old.rename(columns={"drift": "signed", "drift_redraw": "redraw", "imm": "d60"})
        match(new, old, columns, keys=[*M, "cohort"])
    return f


def verify_panel(root, base):
    mem, settings = read(root, "memory", 8), read(root, "sensitivity", 8)
    orders, sim = read(root, "orders", 8), read(root, "simulation", 8)
    complete(mem, 438)
    remaining = base[base.cohort == "remaining"]
    selected = pd.concat([g[g.event.isin(sample(name, g.event.unique()))] for name, g in remaining.groupby("session")])
    match(mem, selected, ["signed", "redraw", "blind", "d60"])
    complete(settings, 438, ["setting"], 8)
    require(set(settings.setting) == {"speed4", "speed8", "speed12", "speed16", "rotated", "bin8", "poisson", "sharp"}, "settings")
    for label, g in settings.groupby("setting"):
        if label == "bin8":
            pair = match(mem, g, keys=K)
            require((pair.bins//2 == pair.bins_alt).all() and (pair.spikes >= pair.spikes_alt).all(), "rebinning")
        else:
            match(mem, g, ["signed", "redraw", "blind"] if label == "speed8" else [])
    complete(orders, 438, ["kind", "rep"], 10)
    require(set(orders.kind) == {"local", "envelope"} and set(orders.rep) == set(range(5)), "permutations")
    require((orders.moved <= orders.total).all(), "invalid moved count")
    for _, group in orders.groupby(["kind", "rep"]):
        match(mem, group)
    require(set(sim.truth) == {"d60", "d120", "signed", "axis", "redraw"}, "calibration models")
    for _, g in sim.groupby("truth"):
        match(mem[mem.split == 0], g.assign(split=0))
    return mem, settings, orders, sim


def add_effects(out, panel, table, pairs, unit="spikes"):
    """Use the paired event as the descriptive unit, preserving every zero-spike split."""
    for left, right in pairs:
        finite(table, [left, right, unit])
        t = table.assign(delta=table[left]-table[right]).groupby(E, as_index=False)[["delta", unit]].mean()
        rows = []
        for name, group in t.groupby("animal"):
            require(group[unit].sum() > 0, "zero animal denominator")
            rows.append({"panel": panel, "model": left, "reference": right, "animal": name, "events": len(group),
                             "wins": int((group.delta > 1e-9).sum()), "ties": int((group.delta.abs() <= 1e-9).sum()),
                             "bits_per_spike": group.delta.sum()/group[unit].sum()/LOG2})
        out.extend(rows)


def report_effects(out, rows):
    rats = pd.DataFrame(rows)
    rats.to_csv(out/"by_animal.csv", index=False, float_format="%.10g")
    summary = []
    for key, g in rats.groupby(["panel", "model", "reference"], sort=False):
        v = g.bits_per_spike
        require(len(g) == 4 and g.animal.nunique() == 4, "not four animal estimates")
        summary.append({"panel": key[0], "model": key[1], "reference": key[2], "events": g.events.sum(),
                            "bits_per_spike": v.mean(), "positive_animals": (v > 0).sum(), "min_animal": v.min(),
                            "max_animal": v.max(), "wins": g.wins.sum(), "ties": g.ties.sum()})
    df = pd.DataFrame(summary)
    df.to_csv(out/"contrasts.csv", index=False, float_format="%.10g")
    return df


def analyze_primary(base, rows, out):
    sessions, directions = [], []
    for name, g in (("remaining", base[base.cohort == "remaining"]),
                    ("all_pf", base[base.cohort != "hc11_dandi"]),
                    ("hc11", base[base.cohort == "hc11_dandi"])):
        comparators = ["redraw", "axis", "blind", "uniform", "flipped", "d60", "d90", "d120", "d180"]
        add_effects(rows, name, g, [("signed", ref) for ref in comparators])
        add_effects(rows, name, g.assign(zero=0.), [("late_vs_blind", "zero"), ("late_vs_uniform", "zero")], unit="late_spikes")
        for session, s in g.groupby("session"):
            e = s.groupby("event")[["signed", *comparators, "spikes"]].mean()
            z = e.signed - e.redraw
            kept = z.nsmallest(len(e) - int(np.ceil(.1*len(e)))).index
            sessions.append(dict(panel=name, session=session, events=len(e), wins=(z > 1e-9).sum(),
                                 **{ref: (e.signed-e[ref]).sum()/e.spikes.sum()/LOG2 for ref in comparators},
                                 trim_top_tenth=z.loc[kept].sum()/e.spikes.loc[kept].sum()/LOG2))
        d = 1 if name == "hc11" else 2
        for animal, a in g.groupby("animal"):
            total = 0.
            for _, f in a.groupby(["session", "split"]):
                for x, y in (("af", "bl"), ("bf", "al")):
                    for j in range(d):
                        u, v = f[x+str(j)], f[y+str(j)]
                        total += (u.sum()*v.sum() - (u*v).sum())/(len(f)-1)/2
            directions.append({"panel": name, "animal": animal, "whole": a.whole_dot.mean(), "within": a.within_dot.mean(),
                                   "across": a.across_dot.mean(), "mismatched": total/len(a),
                                   "corrected_across": a.across_dot.mean()-total/len(a)})
    pd.DataFrame(sessions).to_csv(out/"sessions.csv", index=False, float_format="%.10g")
    pd.DataFrame(directions).to_csv(out/"agreement.csv", index=False, float_format="%.10g")


def analyze_panel(mem, settings, orders, sim, rows, out):
    for name, group in settings.groupby("setting"):
        add_effects(rows, "sensitivity_"+name, group, [("signed", x) for x in ("redraw", "blind", "d60")])
        if name in ("speed4", "speed12", "speed16", "rotated", "sharp"):
            paired = match(group, mem[M+["signed"]].rename(columns={"signed": "baseline8"}))
            add_effects(rows, "sensitivity_"+name, paired, [("signed", "baseline8")])
    moved = []
    for kind, o in orders.groupby("kind"):
        avg = o.groupby(M, as_index=False)[["signed", "redraw", "blind"]].mean()
        paired = match(mem, avg)
        paired["real"] = paired.signed - paired.redraw
        paired["shuffled"] = paired.signed_alt - paired.redraw_alt
        add_effects(rows, "order_"+kind, paired, [("real", "shuffled"), ("signed_alt", "redraw_alt"), ("signed_alt", "blind_alt")])
        moved.append({"kind": kind, "spike_fraction": o.moved.sum()/o.total.sum()})
    pd.DataFrame(moved).to_csv(out/"shuffle_coverage.csv", index=False, float_format="%.10g")
    for name, group in sim.groupby("truth"):
        add_effects(rows, "sim_"+name, group, [("signed", x) for x in ("redraw", "blind", "axis", "d60", "d120")])


def analyze_memory(root, base, mem, rows):
    rest = read(root, "holdout", 13)
    complete(rest, 2405)
    pf = base[base.cohort != "hc11_dandi"]
    match(pf, pd.concat([mem[M], rest[M]]))
    other = rest.merge(pf, on=M, validate="1:1")
    require(len(other) == 5*2405, "memory complement")
    grid = ["ms24", "ms48", "ms96", "ms192", "episode", "reset", "signed"]
    for name, g in (("scale", mem), ("complement", other), ("full", pd.concat([mem, other]))):
        laws = grid + (["ms4", "ms12"] if name == "scale" else ["reverse", "neighbor"] if name == "complement" else [])
        add_effects(rows, name, g, [(law, "redraw") for law in laws] + [("ms96", law) for law in laws if law != "ms96"])
        if name != "scale":
            add_effects(rows, name, g, [("ms96", "d60")])
            if name == "complement":
                add_effects(rows, name, g, [("ms96", "d90"), ("ms96", "d120"), ("ms96", "axis")])


def analyze_forecast(root, base, mem, rows):
    forecast = read(root, "forecast", 8)
    complete(forecast, 2843)
    combined = match(forecast, base[base.cohort != "hc11_dandi"], keys=[*M, "late_spikes"])
    for ref, other in (("uniform", "uniform_late"), ("blind", "fixed_blind")):
        np.testing.assert_allclose(combined.fixed - combined[other], combined["late_vs_"+ref], atol=1e-8, rtol=0)
    out_of_panel = ~pd.MultiIndex.from_frame(combined[K]).isin(pd.MultiIndex.from_frame(mem[K]))
    for name, f in (("remaining", combined[combined.cohort == "remaining"]),
                    ("complement", combined[out_of_panel]), ("all", combined)):
        contrasts = [(rule, other) for rule in ("fixed", "decay", "weak")
                     for other in ("uniform_late", rule+"_blind", rule+"_reversed")]
        add_effects(rows, "forecast_"+name, f, contrasts + [("decay", "fixed")], unit="late_spikes")


def influence(root, base, out):
    """Post hoc influence diagnostics in paired event nats, trimming within rat."""
    remaining = base[base.cohort == "remaining"]
    holdout = read(root, "holdout", 13).merge(base, on=M, validate="1:1")
    forecast = read(root, "forecast", 8).merge(remaining[M], on=M, validate="1:1")
    results = []
    for panel, frame, left, right, unit in [
            ("remaining", remaining, "signed", "redraw", "spikes"),
            ("complement", holdout, "ms96", "signed", "spikes"),
            ("complement", holdout, "ms96", "redraw", "spikes"),
            ("forecast_remaining", forecast, "decay", "uniform_late", "late_spikes")]:
        e = frame.assign(delta=frame[left]-frame[right]).groupby(E, as_index=False)[["delta", unit]].mean()
        for rat, rows in e.groupby("animal"):
            rows = rows.sort_values(["delta", "session", "event"])
            n = int(np.ceil(.1*len(rows)))
            one = int(np.ceil(.01*len(rows)))

            def score(sample, denominator=unit):
                return sample.delta.sum()/sample[denominator].sum()/LOG2

            results.append({"panel": panel, "model": left, "reference": right, "animal": rat,
                                "median_nats": rows.delta.median(), "raw": score(rows),
                                "omit_top_1pct": score(rows.iloc[:-one]), "omit_top_10pct": score(rows.iloc[:-n]),
                                "omit_both_10pct": score(rows.iloc[n:-n])})
    pd.DataFrame(results).to_csv(out/"influence.csv", index=False, float_format="%.10g")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    root, out = args.input, args.out
    out.mkdir(exist_ok=True, parents=True)
    rows = []
    base = verify_primary(root)
    mem, settings, orders, sim = verify_panel(root, base)
    analyze_primary(base, rows, out)
    analyze_panel(mem, settings, orders, sim, rows, out)
    analyze_memory(root, base, mem, rows)
    analyze_forecast(root, base, mem, rows)
    influence(root, base, out)
    results = report_effects(out, rows)
    print(results[results.panel.isin(["remaining", "scale", "complement", "hc11"])].to_string(index=False))
    hashes = {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted(root.rglob("*.csv")) if not p.name.endswith("_order.csv")}
    (out/"checks.json").write_text(json.dumps({"events": COUNTS, "scale": 438, "complement": 2405,
                                                "input_sha256": hashes}, indent=2, sort_keys=True)+"\n")


if __name__ == "__main__":
    main()
