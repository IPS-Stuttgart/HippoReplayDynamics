"""Require identical ripple support at each delay and report per-animal agreement."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.summarize_switch import require
from scripts.summarize_trajectory import E, K, bits, load
from scripts.trajectory_overlap import common_counts


def aggregate_lags(z, f):
    ref = f.loc[(f.split == 0) & (f.bins >= 40) & f.task.isin(["pf", "linear"]), E]
    require(not z.duplicated(E+["lag_ms"]).any(), "duplicate lag records")
    require(set(z.lag_ms) == {0, 32, 64, 96, 128}, "incorrect lag list")
    require(np.isfinite(z.drop(columns=K+["other"]).to_numpy(float)).all(), "invalid scores")
    for _, table in z.groupby("lag_ms"):
        require(len(ref) == len(table) == len(ref.merge(table, on=E, validate="1:1")), "event mismatch")
    require((z.other.isna() == z.groupby(K+["lag_ms"]).event.transform("size").eq(1)).all(), "invalid baseline")
    rows = []
    for (task, animal, lag), g in z.groupby(["task", "animal", "lag_ms"]):
        rows.append({"task": task, "animal": animal, "lag_ms": lag, "events": len(g),
                     "target_spikes_per_window": g.target_spikes.mean(), "dot": g["dot"].mean(),
                     "adjusted": (g["dot"]-g.other).mean(),
                     **{m: bits(g[m], g.target_spikes) for m in ("forward", "vs_reversed", "symmetric")}})
    animals = pd.DataFrame(rows)
    summary = []
    for (task, lag), g in animals.groupby(["task", "lag_ms"]):
        row = {"task": task, "lag_ms": lag, "events": g.events.sum(), "animals": len(g),
               "target_spikes_per_window": g.target_spikes_per_window.mean()}
        for m in ("dot", "adjusted", "forward", "vs_reversed", "symmetric"):
            row[m] = g[m].mean()
            row[m+"_positive"] = (g[m] > 1e-12).sum()
        summary.append(row)
    return animals, pd.DataFrame(summary)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    f, _ = load(args.inputs)
    paths = sorted(args.inputs.rglob("*_lags.csv"), key=lambda x: x.name)
    require(len(paths) == len({p.name for p in paths}) == 14, "expected 14 lag files")
    z = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    animals, summary = aggregate_lags(z, f)
    args.out.mkdir(exist_ok=True, parents=True)
    common_counts(z).to_csv(args.out/"overlap.csv", index=False, float_format="%.10g")
    animals.to_csv(args.out/"lag_animals.csv", index=False, float_format="%.10g")
    summary.to_csv(args.out/"lags.csv", index=False, float_format="%.10g")
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    (args.out/"lag_inputs.json").write_text(json.dumps(hashes, indent=2, sort_keys=True)+"\n")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
