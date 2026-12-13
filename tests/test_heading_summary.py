import unittest

import numpy as np
import pandas as pd

from scripts.summarize_heading import add_effects, match


class SummaryTests(unittest.TestCase):
    def test_duplicate_and_value_mismatch(self):
        a = pd.DataFrame({"id": [2, 4], "v": [1., 2.]})
        match(a, a.iloc[::-1], ["v"], keys=["id"])
        with self.assertRaises(ValueError):
            match(a, a.iloc[[0, 0]], keys=["id"])
        with self.assertRaises(AssertionError):
            match(a, a.assign(v=1.), ["v"], keys=["id"])

    def test_rat_averages_and_ties(self):
        rows = []
        for i in range(4):
            for j in range(i+1):
                for s in range(5):
                    rows.append({"animal": str(i), "session": str(i)+"a", "event": j, "split": s, "spikes": s,
                                     "first": i*s*np.log(2), "second": 0.})
        result = []
        add_effects(result, "test", pd.DataFrame(rows), [("first", "second")])
        np.testing.assert_allclose([r["bits_per_spike"] for r in result], [0., 1., 2., 3.])
        self.assertEqual([r["wins"] for r in result], [0, 2, 3, 4])
        self.assertEqual(result[0]["ties"], 1)
