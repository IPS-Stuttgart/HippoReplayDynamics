"""Compare fixed memory scales, adapting to other animals only within each task.

All scores condition on the same recorded spike counts. One unit of analysis
is an animal. Five event splits enter through their means, including empty
test splits. A paired gain is measured in bits per held-out spike.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from scripts import summarize_heading as heading
from scripts import summarize_replication as replication
from scripts.summarize_switch import require

DOCS = Path(__file__).resolve().parents[1]/"docs"
BASE = ["redraw", "ms24", "ms96", "ms192", "fixed"]
PF = [*BASE[:2], "ms48", *BASE[2:]]
BANDS = [(120, 160), (160, 240), (240, 320), (320, 500)]


def load(root):
    """Join disjoint PF scale/holdout exports against the same per-split keys."""
    expected = json.loads((DOCS/"replay-direction-20261213"/"checks.json").read_text())["input_sha256"]
    hashes = {}
    for folder, label in [("holdout", "holdout"), ("sensitivity", "memory"), ("transfer", "transfer")]:
        for path in sorted((root/folder).rglob("*_"+label+".csv")):
            key = path.relative_to(root).as_posix()
            hashes[key] = hashlib.sha256(path.read_bytes()).hexdigest()
    base = heading.read(root/"transfer", "transfer", 60)
    base = base[base.cohort != "hc11_dandi"]
    heading.complete(base, 2843)
    initial = heading.read(root/"sensitivity", "memory", 8)
    rest = heading.read(root/"holdout", "holdout", 13)
    heading.complete(initial, 438)
    heading.complete(rest, 2405)
    labels = PF[1:-1]
    keys = heading.M
    times = pd.concat([initial[keys+labels].assign(previous_panel=True), rest[keys+labels].assign(previous_panel=False)])
    pf = heading.match(base[keys+["redraw", "signed"]], times).rename(columns={"signed": "fixed"})
    heading.finite(pf, ["spikes", *PF])
    pf = pf.groupby([*heading.E, "bins", "previous_panel"], as_index=False)[["spikes", *PF]].mean()
    require(len(pf) == 2843 and pf.previous_panel.sum() == 438, "PF split metadata mismatch")
    manifest = replication.manifest()
    data = replication.read(root/"repeat", "events", manifest, hashes)
    qc = replication.read(root/"repeat", "qc", manifest, hashes)
    replication.validate(data, qc, manifest)
    expected.update(json.loads((DOCS/"replay-replication-20261213"/"checks.json").read_text()))
    require(len(hashes) == 131 and all(expected.get(k) == v for k, v in hashes.items()), "different archived inputs")
    return pf.assign(task="pf"), data.rename(columns={"signed": "fixed"})


def animal_gains(data, scales):
    """Score all observations of a test animal before averaging across animals."""
    require(data.task.nunique() == 1, "do not pool recording tasks")
    counts = data.groupby("animal").spikes.sum()
    require(len(counts) >= 2 and (counts > 0).all(), "need two or more animals with held-out spikes")
    delta = data[scales].sub(data.redraw, axis=0)
    require(np.isfinite(delta.to_numpy()).all(), "invalid evidence")
    return delta.groupby(data.animal).sum().div(counts*np.log(2.), axis=0)


def estimate(data, panel, scales):
    """Compare 96 ms with the best other scale picked without the test animal."""
    z = animal_gains(data, scales)
    rows = []
    for animal, g in data.groupby("animal"):
        train = z.drop(index=animal).mean()
        held = z.loc[animal]
        choice = train.idxmax()
        rival = train.drop("ms96").idxmax()
        rows.append({"task": g.task.iloc[0], "panel": panel, "animal": animal, "events": len(g),
                     "spikes": g.spikes.sum(), **held.to_dict(), "best_on_test": held.idxmax(),
                     "choice": choice, "choice_gain": held[choice], "rival": rival, "rival_gain": held[rival],
                     "ms96_minus_rival": held.ms96-held[rival]})
    return pd.DataFrame(rows)


def summary(table):
    rows = []
    for (task, panel), group in table.groupby(["task", "panel"]):
        for ref in [*(PF if task == "pf" else BASE), "choice_gain", "rival_gain"]:
            vals = group[ref]
            diff = group.ms96-vals
            pos = int((diff > 1e-12).sum())
            neg = int((diff < -1e-12).sum())
            # Choice/rival scores share training animals. Report only descriptive counts there.
            sign = binomtest(pos, pos+neg).pvalue if pos+neg and panel == "full" and ref in PF else np.nan
            rows.append({"task": task, "panel": panel, "model": ref, "animals": len(group),
                         "events": group.events.sum(), "gain_vs_redraw": vals.mean(),
                         "ms96_minus_model": diff.mean(), "ms96_positive": pos, "ms96_negative": neg,
                         "min_diff": diff.min(), "max_diff": diff.max(), "two_sided_sign_p": sign})
    return pd.DataFrame(rows)


def rat_bands(data, scales):
    """Compare adapting the scale by duration against a single cross-fitted scale."""
    common = data[(data.bins*4).between(BANDS[0][0], BANDS[-1][1], inclusive="left")]
    single = estimate(common, "common", scales)
    bands = []
    for lo, hi in BANDS:
        block = common[(common.bins*4).between(lo, hi, inclusive="left")]
        require(set(block.animal) == set(single.animal), "unpaired duration support")
        bands.append(estimate(block, f"{lo}_{hi-1}", scales))
    pool = pd.concat(bands, ignore_index=True)
    rows = []
    for sample in single.itertuples():
        part = pool[pool.animal == sample.animal]
        require(part.events.sum() == sample.events and np.isclose(part.spikes.sum(), sample.spikes), "duration totals")
        adapted = np.average(part.choice_gain, weights=part.spikes)
        rows.append({"task": sample.task, "animal": sample.animal, "events": sample.events,
                     "single_choice": sample.choice, "single_gain": sample.choice_gain, "adaptive_gain": adapted,
                     "adaptive_minus_single": adapted-sample.choice_gain, "adaptive_minus_96": adapted-sample.ms96})
    return pd.concat([single, pool]), pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    pf, external = load(args.inputs)
    blocks = [estimate(pf, "full", PF), estimate(pf[~pf.previous_panel], "complement", PF)]
    for _, frame in external.groupby("task"):
        blocks.append(estimate(frame, "full", BASE))
    adaptation = []
    for frame, scales in [(pf, PF), (external[external.task == "linear"], BASE)]:
        bands, adapted = rat_bands(frame, scales)
        blocks.append(bands)
        adaptation.append(adapted)
    animals = pd.concat(blocks, ignore_index=True)
    report = summary(animals)
    args.out.mkdir(exist_ok=True, parents=True)
    for label, table in [("animals", animals), ("summary", report), ("adaptation", pd.concat(adaptation))]:
        table.to_csv(args.out/("profile_"+label+".csv"), index=False, float_format="%.12g")
    print(report[report.panel == "full"].to_string(index=False))


if __name__ == "__main__":
    main()
