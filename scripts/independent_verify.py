"""Compare regenerated independent-cohort tables and source fingerprints."""

import argparse
import json
import math
from pathlib import Path

import pandas as pd


def compare(left, right):
    if isinstance(left, dict):
        if left.keys() != right.keys():
            raise ValueError("Different audit keys")
        for key in left:
            compare(left[key], right[key])
    elif isinstance(left, list):
        if len(left) != len(right):
            raise ValueError("Different audit list lengths")
        for a, b in zip(left, right, strict=True):
            compare(a, b)
    elif isinstance(left, float):
        if not math.isclose(left, right, rel_tol=1e-10, abs_tol=1e-11):
            raise ValueError("Different audit measurement")
    elif left != right:
        raise ValueError("Different audit value")


def verify(stored, reproduced, *, include_clock=True):
    files = sorted(p.name for p in stored.glob("*.csv"))
    if len(files) != 6 or files != sorted(p.name for p in reproduced.glob("*.csv")):
        raise ValueError("Incomplete result tables")
    for name in files:
        pd.testing.assert_frame_equal(pd.read_csv(reproduced/name), pd.read_csv(stored/name),
                                      check_exact=False, rtol=1e-9, atol=1e-10, check_dtype=False)
        print(name, "verified")
    for name in ("inputs.json", "provenance.json"):
        if json.loads((reproduced/name).read_text()) != json.loads((stored/name).read_text()):
            raise ValueError(f"Different source fingerprints in {name}")
        print(name, "verified")
    name = "prediction_influence.json"
    compare(json.loads((reproduced/name).read_text()), json.loads((stored/name).read_text()))
    print(name, "verified")
    if include_clock:
        name = "clock_audit.json"
        compare(json.loads((reproduced/name).read_text()), json.loads((stored/name).read_text()))
        print(name, "verified")
    else:
        print("Raw source clock audit was not rerun")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stored", type=Path)
    parser.add_argument("reproduced", type=Path)
    parser.add_argument("--skip-clock", action="store_true", help="Verify derived results without repeating the separate raw-MAT audit")
    args = parser.parse_args()
    verify(args.stored, args.reproduced, include_clock=not args.skip_clock)
