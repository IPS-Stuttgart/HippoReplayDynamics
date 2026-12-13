"""Checks for orientation randomization, recovery and common speed comparisons."""

import unittest

import numpy as np
import pandas as pd

from scripts.summarize_persistence import CANDIDATES, LAGS, SPEEDS, TIMES_MS, null_draws, recovery_tables, separation, speed_tables


class TestAudit(unittest.TestCase):
    def test_separation(self):
        self.assertAlmostEqual(separation([1, 2], [1, 2]), .5)
        self.assertAlmostEqual(separation([2, 3], [1, 2]), .875)

    def test_coupled_randomization(self):
        row = {f"w{i}{j}": 1. for i in range(5) for j in range(i+1, 5)}
        results = null_draws(pd.DataFrame([row]), np.random.default_rng(13), n=5000)
        # Two global orientations are equivalent. The endpoint sign equals
        # the product of the four adjacent signs for every single draw.
        np.testing.assert_array_equal(results[:, 3], (-1.)**(2-2*results[:, 0]))
        np.testing.assert_allclose(results.mean(axis=0), 0, atol=.05)
        self.assertEqual(results.shape, (5000, 4))
        self.assertTrue(np.any((results == 1).all(axis=1)))

    def test_recovery_pools_splits_before_animal_averaging(self):
        rows = []
        for animal, spikes, lag in [("a", 1, "ms24"), ("a", 3, "ms96"), ("b", 100, "ms96")]:
            rows.append({"animal": animal, "session": "test", "event": 39, "task": "pf", "truth": "ms96",
                         "spikes": spikes, **dict.fromkeys(CANDIDATES, 0.), lag: spikes*np.log(2),
                         **dict.fromkeys(("dot"+str(x) for x in LAGS), .5)})
        result = recovery_tables(pd.DataFrame(rows))["recovery"].iloc[0]
        self.assertEqual((result.windows, result.samples, result.exact_recoveries), (2, 3, 2))
        self.assertAlmostEqual(result.ms96, .875)

    def test_common_reference_and_test_isolation(self):
        rows = []
        for animal in ("a", "b"):
            for speed in SPEEDS:
                row = {"animal": animal, "session": 1, "event": 1, "spikes": 2, "bins": 40, "speed": speed}
                row.update(dict.fromkeys(["redraw", *(f"ms{k}" for k in TIMES_MS), "fixed"], -speed*np.log(2.)))
                if animal == "b" and speed == 12:
                    row["ms192"] = 0.
                rows.append(row)
        data = pd.DataFrame(rows)
        prior = data[data.speed == 8].rename(columns={"fixed": "signed"})
        result = speed_tables(data, prior)
        a = result["speed_choices"].query("animal == 'a' and scope == 'joint'").iloc[0]
        self.assertEqual((a.speed, a.model), (12, "ms192"))
        self.assertAlmostEqual(a.gain_vs_8_redraw, -2.)
        self.assertAlmostEqual(result["speed"].query("speed == 12 and model == 'ms192'").gain_vs_same_redraw.item(), 3.)
        with self.assertRaises(ValueError):
            speed_tables(data.iloc[1:], prior)
