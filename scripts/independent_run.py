"""Score all prepared epochs for one independent animal with frozen decoders."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.independent_direction import evaluate


def run(root, animal, out):
    out.mkdir(exist_ok=True, parents=True)
    qc = json.loads((root/(animal+"_qc.json")).read_text())
    if not qc.get("completed") or qc.get("failure"):
        raise ValueError("Preparation incomplete")
    paths = sorted(root.glob("*.npz"))
    if len(paths) != qc["prepared_sessions"]:
        raise ValueError("Prepared epoch count mismatch")
    tables = {name: [] for name in ("lags", "orders", "scores")}
    hashes = {}
    for path in paths:
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        with np.load(path, allow_pickle=False) as pack:
            meta = json.loads(pack["metadata"].item())
            if meta["animal"] != animal:
                raise ValueError("Animal mismatch")
            result = evaluate("wtrack", animal, meta["session"], pack["xy"], pack["rates"],
                              zip(pack["event_ids"], pack["counts"], strict=True))
        for name, frame in result.items():
            tables[name].append(frame)
    for name, frames in tables.items():
        if frames:
            pd.concat(frames, ignore_index=True).to_csv(out/(animal+"_"+name+".csv"), index=False, float_format="%.15g")
    event_count = sum(len(f) for f in tables["scores"])
    if event_count != qc["prepared_events"]:
        raise ValueError("Prepared event count mismatch")
    (out/(animal+"_qc.json")).write_text(json.dumps({**qc, "scored_events": event_count, "prepared_sha256": hashes},indent=2)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prepared", type=Path, required=True)
    p.add_argument("--animal", required=True)
    p.add_argument("--out", type=Path, default=Path("validation"))
    a = p.parse_args()
    run(a.prepared, a.animal, a.out)
