"""Summaries preserve paired event units and equal animal weights."""
import numpy as np
import pandas as pd

from scripts.summarize_switch import effects, verify_predictions


def test_weighting_and_zero_count_retention():
    rows = []
    for animal, count, gain in [("a", 10, .5), ("b", 2, -1)]:
        for event in range(count):
            for split in range(5):
                n = split*2
                rows.append({"cohort": "test", "observation": "identity", "temperature": 1, "session": animal+"1",
                                 "animal": animal, "event": event, "spikes": n, "split": split, "first": -2*n+gain*n*np.log(2), "second": -2*n})
    df = pd.DataFrame(rows)
    units, totals = effects(df, [("first", "second")])
    assert [r["events"] for r in units] == [10, 2]
    assert totals[0]["positive_animals"] == 1 and totals[0]["events"] == 12
    np.testing.assert_allclose(totals[0]["bits_spike"], -.25)
    with np.testing.assert_raises_regex(ValueError, "duplicate"):
        verify_predictions(pd.concat([df, df]), ["first", "second"], ["test"], ["identity"])
