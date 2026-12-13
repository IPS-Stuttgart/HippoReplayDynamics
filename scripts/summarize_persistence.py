"""Verify recovery simulations, spike support, and synchronized order contrasts."""

from __future__ import annotations

import argparse
import hashlib
import json
from itertools import product
from pathlib import Path
from zlib import crc32

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from scripts.persistence_displacement import CONTROLS
from scripts.persistence_power import GENERATORS, REPS
from scripts.persistence_recovery import CANDIDATES, TRUTHS, selection
from scripts.persistence_speed import SPEEDS, TIMES_MS
from scripts.summarize_replication import holm
from scripts.summarize_switch import require
from scripts.switch_validation import SEED

DOC = Path(__file__).resolve().parents[1]/"docs"
KEY = ["task", "animal", "session", "event"]
LOG2 = np.log(2.)
LAGS = (0, 32, 64, 96, 128)
REVERSALS = 9999


def read(root, pattern, size, hashes):
    paths = sorted(root.rglob(pattern), key=lambda p: p.name)
    require(len(paths) == len({p.name for p in paths}) == size, f"unexpected count of {pattern}")
    for path in paths:
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)


def order_data(root, hashes):
    lag = read(root/"lag", "*_lags.csv", 14, hashes)
    source = json.loads((DOC/"replay-trajectory-20261213"/"lag_inputs.json").read_text())
    require(all(hashes[k] == v for k, v in source.items()), "prior lag files changed")
    raw = read(root/"sim", "*_orders.csv", 14, hashes).sort_values(KEY).reset_index(drop=True)
    require(not raw.duplicated(KEY).any() and not raw.isna().any().any(), "bad order observations")
    for j, delay in enumerate(LAGS):
        ref = lag[lag.lag_ms == delay].sort_values(KEY).reset_index(drop=True)
        require(raw[KEY].equals(ref[KEY]), "event mismatch")
        fields = [f"w{i}{i+j}" for i in range(5-j)]
        np.testing.assert_allclose(raw[fields].mean(axis=1), ref["dot"], atol=1e-11, rtol=0)
        if delay == 0:
            np.testing.assert_allclose(raw.total, ref.target_spikes*10, atol=1e-10, rtol=0)
        raw["adjusted"+str(delay)] = ref["dot"]-ref.other
    return raw


def null_draws(frame, rng, n=REVERSALS):
    """Reverse each 32 ms population window as a whole and recompute all four lags.

    All five splits share the same signs. Global sign does not affect any dot.
    Randomizations are independent across events and synchronized across lags.
    """
    patterns = np.asarray([(1, *v) for v in product([-1, 1], repeat=4)])
    bank = []
    for j in range(1, 5):
        vals = frame[[f"w{i}{i+j}" for i in range(5-j)]].to_numpy()
        bank.append(vals @ (patterns[:, :-j]*patterns[:, j:]).T / (5-j))
    bank = np.stack(bank, axis=2)
    events = np.arange(len(frame))
    draws = np.empty((n, 4))
    for start in range(0, n, 128):
        idx = rng.integers(16, size=(min(n-start, 128), len(frame)), dtype=np.uint8)
        draws[start:start+len(idx)] = bank[events, idx].mean(axis=1)
    return draws


def order_tables(f):
    by_animal, summary = [], []
    for task, panel in f.groupby("task"):
        null = []
        for animal, frame in panel.groupby("animal"):
            rng = np.random.default_rng([SEED, 713, crc32((task+animal).encode())])
            draws = null_draws(frame, rng)
            null.append(draws)
            for j, lag in enumerate(LAGS[1:]):
                vals = frame[[f"w{i}{i+j+1}" for i in range(4-j)]].to_numpy()
                adj = frame["adjusted"+str(lag)]
                sessions = adj.groupby(frame.session).mean()
                y = np.sort(adj)
                trim = max(1, int(np.ceil(.01*len(frame))))
                cut = int(np.floor(.10*len(frame)))
                by_animal.append({"task": task, "animal": animal, "lag_ms": lag, "events": len(frame),
                                  "raw": vals.mean(), "adjusted": adj.mean(), "sessions": len(sessions),
                                  "positive_sessions": int((sessions > 0).sum()), "drop_top_1pct": y[:-trim].mean(),
                                  "trim_both_10pct": y[cut:len(y)-cut].mean(),
                                  "orientation_p": (1+(draws[:, j] >= vals.mean()).sum())/(1+len(draws))})
        null = np.mean(null, axis=0)
        for j, lag in enumerate(LAGS[1:]):
            g = pd.DataFrame([r for r in by_animal if r["task"] == task and r["lag_ms"] == lag])
            raw = g.raw.mean()
            v = g.adjusted
            pos = int((v > 0).sum())
            summary.append({"task": task, "lag_ms": lag, "animals": len(g), "events": g.events.sum(),
                            "raw": raw, "adjusted": v.mean(), "positive": pos, "animal_sign_p": binomtest(pos, len(v)).pvalue,
                            "positive_sessions": g.positive_sessions.sum(), "sessions": g.sessions.sum(),
                            "min_leave_one_out": (v.sum()-v.max())/(len(v)-1),
                            "drop_top_1pct": g.drop_top_1pct.mean(), "positive_after_drop": int((g.drop_top_1pct > 0).sum()),
                            "positive_trimmed": int((g.trim_both_10pct > 0).sum()),
                            "orientation_p": (1+(null[:, j] >= raw).sum())/(1+len(null)),
                            "null_95pct": np.quantile(null[:, j], .95)})
    table = pd.DataFrame(summary)
    table["orientation_holm"] = holm(table.orientation_p)
    return {"orders": table, "orders_animals": pd.DataFrame(by_animal)}


def validate_draws(data, raw):
    key = [*KEY, "split"]
    require(set(data.truth) == set(TRUTHS) and not data.duplicated(key+["truth"]).any(), "truth set")
    require(data.groupby(key).size().eq(len(TRUTHS)).all(), "missing simulation")
    require(data.groupby(key)[["total", "spikes"]].nunique().eq(1).all().all(), "unpaired spike counts")
    require(np.isfinite(data[[*CANDIDATES, *("dot"+str(x) for x in LAGS)]].to_numpy()).all(), "invalid simulation")
    support = []
    for (task, animal, session), g in raw.groupby(KEY[:-1]):
        for idx in selection(list(g.index), 80 if task == "pf" else 12):
            for split in range(2 if task == "pf" else 1):
                support.append((task, animal, session, g.at[idx, "event"], split, g.at[idx, "total"]))
    refs = data[data.truth == "real"][key+["total"]]
    require(set(support) == set(refs.itertuples(index=False, name=None)), "wrong budgets")
    expected = pd.read_csv(DOC/"replay-trajectory-20261213"/"coverage.csv").set_index(["task", "animal"]).scale
    for k, g in data.groupby(["task", "animal"]):
        require(g.diffusion.eq(expected.loc[k]).all(), "wrong diffusion control")


def recovery_tables(data):
    records = []
    scales = list(CANDIDATES)
    for (task, animal, truth), g in data.groupby(["task", "animal", "truth"]):
        gain = g[scales].sub(g.redraw, axis=0).sum()/(g.spikes.sum()*LOG2)
        records.append({"task": task, "animal": animal, "truth": truth, "windows": len(g.drop_duplicates(KEY)),
                        "samples": len(g), "spikes": g.spikes.sum(), "choice": gain.idxmax(), **gain.to_dict(),
                        **{f"dot{lag}": g[f"dot{lag}"].mean() for lag in LAGS}})
    by_animal = pd.DataFrame(records)
    totals = []
    for (task, truth), g in by_animal.groupby(["task", "truth"]):
        gains = g[scales].mean()
        totals.append({"task": task, "truth": truth, "windows": g.windows.sum(), "samples": g.samples.sum(),
                       "animals": len(g), "choice": gains.idxmax(), "exact_recoveries": (g.choice == truth).sum() if truth in scales else np.nan,
                       "prefer96_to192": (g.ms96 > g.ms192).sum(), **gains.to_dict(),
                       **{f"dot{lag}": g[f"dot{lag}"].mean() for lag in LAGS}})
    return {"recovery_animals": by_animal, "recovery": pd.DataFrame(totals)}


def speed_tables(speed, old):
    """Compare every speed to a common reference, retaining same-speed contrasts."""
    keys = KEY[1:]
    names = ["redraw", *(f"ms{ms}" for ms in TIMES_MS), "fixed"]
    shared = ["bins", "spikes", *CANDIDATES]
    base = old.rename(columns={"signed": "fixed"}).groupby(keys)[shared].mean().sort_index()
    require(set(speed.speed) == set(SPEEDS) and not speed.duplicated(keys+["speed"]).any(), "speed panel")
    require(np.isfinite(speed[names]).all().all(), "invalid speed score")
    records = []
    for s, g in speed.groupby("speed"):
        data = g.set_index(keys).sort_index()
        require(data.index.equals(base.index), "speed event mismatch")
        same = shared if s == 8 else shared[:2]
        np.testing.assert_allclose(data[same], base[same], rtol=0, atol=1e-8)
        total = data.spikes.groupby(level=0).sum()
        require((total > 0).all(), "missing spike support")
        perf = data[names].sub(base.redraw, axis=0).groupby(level=0).sum().div(total*LOG2, axis=0)
        for animal, row in perf.iterrows():
            for name in names:
                records.append({"animal": animal, "speed": s, "model": name, "events": len(data.loc[animal]),
                                "gain_vs_8_redraw": row[name], "gain_vs_same_redraw": row[name]-row.redraw})
    scores = pd.DataFrame(records)
    summary = scores.groupby(["speed", "model"], sort=False, as_index=False).agg(
        events=("events", "sum"), gain_vs_8_redraw=("gain_vs_8_redraw", "mean"),
        gain_vs_same_redraw=("gain_vs_same_redraw", "mean"))
    table = scores.pivot(index="animal", columns=["speed", "model"], values="gain_vs_8_redraw")
    choices = []
    for animal, row in table.iterrows():
        train = table.drop(index=animal).mean()
        for scope in [*SPEEDS, "joint"]:
            selected = train.idxmax() if scope == "joint" else (scope, train[scope].idxmax())
            choices.append({"animal": animal, "scope": str(scope), "speed": selected[0], "model": selected[1],
                            "gain_vs_8_redraw": row[selected], "gain_vs_8_ms96": row[selected]-row[8, "ms96"]})
    return {"speed": summary, "speed_animals": scores, "speed_choices": pd.DataFrame(choices)}


def separation(a, b):
    """Fraction of all cross-panel comparisons above redraw, splitting exact ties."""
    d = np.subtract.outer(a, b)
    return (np.mean(d > 0)+.5*np.mean(d == 0)).item()


def calibration_tables(power, data):
    match = [*KEY, "split", "spikes"]
    expected = data.loc[data.truth == "real", match].sort_values(match).reset_index(drop=True)
    require(not power.duplicated(match+["truth", "rep"]).any(), "duplicate draws")
    groups = power.groupby(["truth", "rep"])
    labels = {("real", 0)} | {(g, r) for g in GENERATORS for r in range(REPS)}
    require(set(groups.groups) == labels, "generator list")
    for _, group in groups:
        require(group[match].sort_values(match).reset_index(drop=True).equals(expected), "calibration budget mismatch")
    fields = [p+str(k) for p in ("dot", "path") for k in LAGS]
    require(power[fields[:5]].abs().le(1+1e-9).all().all(), "invalid trend")
    require(power.loc[power.truth != "real", fields[5:]].abs().le(1+1e-9).all().all(), "invalid simulated path")
    by_animal = power.groupby(["task", "animal", "truth", "rep"])[fields].mean()
    panels = by_animal.groupby(["task", "truth", "rep"])[fields].mean().reset_index()
    rows = []
    for task, panel in panels.groupby("task"):
        for lag in LAGS:
            dot, path = "dot"+str(lag), "path"+str(lag)
            base = panel.loc[panel.truth == "redraw", dot].to_numpy()
            ideal = panel.loc[panel.truth == "redraw", path].to_numpy()
            for key, values in panel.groupby("truth"):
                x = values[dot].to_numpy()
                y = values[path].to_numpy()
                rows.append({"task": task, "lag_ms": lag, "truth": key, "panels": len(x),
                             "mean_dot": x.mean(), "positive": int((x > 0).sum()),
                             "sd_dot": x.std(ddof=1) if len(x) > 1 else np.nan,
                             "vs_redraw": separation(x, base) if key != "real" else np.nan,
                             "mean_path": y.mean(), "path_vs_redraw": separation(y, ideal) if key != "real" else np.nan})
    return {"trend_calibration": pd.DataFrame(rows), "trend_panels": panels}


def walk_tables(walk, raw, recovery):
    """Check disjoint displacement support before comparing decoder signs."""
    require(set(walk.truth) == {"all", "real", *CONTROLS}, "wrong displacement scenarios")
    require(set(walk.lag_ms) == set(LAGS), "wrong displacement lags")
    require(np.isfinite(walk["dot"]).all() and np.isfinite(walk.other).all(), "nonfinite displacement")
    require(not walk.duplicated([*KEY, "truth", "lag_ms"]).any(), "duplicate displacement")
    for (key, lag), part in walk.groupby(["truth", "lag_ms"]):
        ref = raw[KEY] if key == "all" else recovery[recovery.truth == key][KEY].drop_duplicates()
        require(part[KEY].sort_values(KEY).reset_index(drop=True).equals(ref.sort_values(KEY).reset_index(drop=True)),
                f"mismatched walk observations for {key} at {lag} ms")
    require(walk.groupby(["truth", "lag_ms"]).ngroups == len(LAGS)*(2+len(CONTROLS)), "missing scenario")
    walk["adjusted"] = walk["dot"] - walk.other
    animals, summary = [], []
    for (task, truth, lag, animal), g in walk.groupby(["task", "truth", "lag_ms", "animal"]):
        sessions = g.groupby("session").adjusted.mean()
        y = np.sort(g.adjusted)
        lo = int(np.ceil(len(g)*.01))
        animals.append({"task": task, "truth": truth, "lag_ms": lag, "animal": animal, "events": len(g),
                        "raw": g["dot"].mean(), "adjusted": y.mean(), "drop_top_1pct": y[:-lo].mean(),
                        "positive_sessions": (sessions > 0).sum(), "sessions": len(sessions)})
    table = pd.DataFrame(animals)
    for (task, truth, lag), g in table.groupby(["task", "truth", "lag_ms"]):
        v = g.adjusted
        summary.append({"task": task, "truth": truth, "lag_ms": lag, "animals": len(g), "events": g.events.sum(),
                        "raw": g.raw.mean(), "adjusted": v.mean(), "positive": (v > 0).sum(),
                        "min_leave_one_out": (v.sum()-v.max())/(len(v)-1),
                        "positive_sessions": g.positive_sessions.sum(), "sessions": g.sessions.sum(),
                        "drop_top_1pct": g.drop_top_1pct.mean(), "positive_after_drop": (g.drop_top_1pct > 0).sum()})
    return {"walk": pd.DataFrame(summary), "walk_animals": table}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    root = args.inputs
    hashes = {}
    raw = order_data(root, hashes)
    data = read(root/"sim", "*_recovery.csv", 14, hashes)
    validate_draws(data, raw)
    power = read(root/"power", "*_power.csv", 14, hashes)
    walk = read(root/"walk", "*_walk.csv", 14, hashes)
    speed = read(root/"slope", "*_speed.csv", 8, hashes)
    old = read(root/"sensitivity", "*_memory.csv", 8, hashes)
    require(len(old) == 438*5 and len(speed) == 438*len(SPEEDS), "wrong event count")
    tables = {**speed_tables(speed, old), **recovery_tables(data), **order_tables(raw), **calibration_tables(power, data)}
    tables.update(walk_tables(walk, raw, data))
    args.out.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(args.out/(name+".csv"), index=False, float_format="%.11g")
        if not name.endswith(("_animals", "_panels")):
            print(table.to_string(index=False))
    (args.out/"checks.json").write_text(json.dumps(hashes, sort_keys=True, indent=2)+"\n")


if __name__ == "__main__":
    main()
