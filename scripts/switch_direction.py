"""Exploratory disjoint test of a persistent drift direction after the first PF screen."""
import argparse
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.switch_kernels import Kernels
from scripts.switch_validation import DT, batch_score, observation, pf_session, splits

CONTRASTS = ("imm", "iid", "drift", "drift_redraw", "drift_fixed", "drift_iid", "drift_alone", "drift_nojump", "diffusion")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--session", required=True)
    p.add_argument("--out", type=Path, default=Path("results/switch"))
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    xy, rates, events, _, count = pf_session(Path(os.environ["DATASET_ROOT"]), args.session, 40, followup=True)
    kernel = Kernels(xy)
    rows, start = [], time.perf_counter()
    for i, eid in enumerate(events):
        c = count(eid, DT)
        ll, meta = [], []
        for split, (a, b) in enumerate(splits(len(rates))):
            tr = observation(c[:, a], rates[a])["identity"]
            held = observation(c[:, b], rates[b])["identity"]
            for temp in (1., .30):
                ll.extend((tr/temp, tr/temp + held))
                meta.append({"cohort": "direction", "animal": args.session.split("/")[0], "session": args.session,
                                 "event": eid, "split": split, "observation": "identity", "temperature": temp,
                                 "bins": len(c), "total": c.sum(), "spikes": c[:, b].sum()})
        scores = batch_score(kernel, np.stack(ll), CONTRASTS)
        for name, z in scores.items():
            if not np.isfinite(z).all():
                raise ArithmeticError(name)
            for row, value in zip(meta, z[1::2]-z[::2], strict=True):
                row[name] = value
        rows.extend(meta)
        if i == 0 or (i+1) % 10 == 0:
            print(args.session, i+1, round(time.perf_counter()-start, 2), flush=True)
            pd.DataFrame(rows).to_csv(args.out / (args.session.replace("/", "_") + "_direction.csv"), index=False)


if __name__ == "__main__":
    main()
