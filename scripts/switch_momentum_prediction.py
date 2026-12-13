"""Joint identity prediction for finite-radius momentum on the later PF cohort."""
import argparse
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.switch_kernels import Kernels
from scripts.switch_momentum import Momentum
from scripts.switch_validation import DT, observation, pf_session, splits


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--session", required=True)
    p.add_argument("--out", type=Path, default=Path("results/switch"))
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    centers, rates, later, _, count = pf_session(Path(os.environ["DATASET_ROOT"]), args.session, 40)
    k, m = Kernels(centers), Momentum(centers)
    start = time.perf_counter()
    rows = []
    for i, event in enumerate(later):
        c = count(event, DT)
        for temp in (1., .3):
            ll, meta = [], []
            for j, (a, b) in enumerate(splits(len(rates))):
                u = observation(c[:, a], rates[a])["identity"] / temp
                h = observation(c[:, b], rates[b])["identity"]
                ll.extend((u, u+h))
                meta.append({"cohort": "later", "animal": args.session.split("/")[0], "session": args.session,
                                 "event": event, "split": j, "temperature": temp, "spikes": c[:, b].sum(), "observation": "identity"})
            ll = np.stack(ll)
            scores = k.score(ll, ("imm",))
            scores["momentum"] = m.score(ll)
            for name, score in scores.items():
                if not np.isfinite(score).all():
                    raise ArithmeticError(name)
                for row, value in zip(meta, score[1::2]-score[::2], strict=True):
                    row[name] = value
            rows.extend(meta)
        if i == 0 or (i+1) % 5 == 0:
            print(args.session, i+1, round(time.perf_counter()-start, 2), flush=True)
            pd.DataFrame(rows).to_csv(args.out / (args.session.replace("/", "_") + "_momentum.csv"), index=False)


if __name__ == "__main__":
    main()
