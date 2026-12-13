import unittest

import numpy as np

from scripts.heading_transfer import Heading
from scripts.trajectory_lag import evaluate_lags, metrics, windows


class TestLags(unittest.TestCase):
    def test_same_and_opposite_orders(self):
        h = Heading(np.arange(35)[:, None]*6.)
        x = np.tile(np.arange(8.)*3.2+84, 5)
        a = np.tile(-.5*((np.arange(35)*6-x[:, None])/5)**2, (5, 1, 1))
        reverse = a[:, ::-1]
        z = windows(h, [(a, a, None), (a, reverse, None)])
        out = list(metrics(z, h.u, np.full((2, 5), 80)))
        self.assertEqual([v["lag_ms"] for v in out], [0, 32, 64, 96, 128])
        for row in out:
            self.assertGreater(row["dot"][0], 0.)
            self.assertAlmostEqual(row["dot"][0], -row["dot"][1])
            self.assertGreater(row["symmetric"][0], 0.)
            self.assertAlmostEqual(row["symmetric"][0], -row["symmetric"][1])
            self.assertAlmostEqual(row["other"][0], 0.)
            self.assertEqual(row["target_spikes"][1], 40.)

    def test_center_window(self):
        x = np.arange(5)[:, None]*6.
        c = np.ones((42, 10))
        c[0] *= 7
        c[-1] *= 7
        rows = list(evaluate_lags("linear", "a", "b", x, np.ones((10, 5)), [(1, c[:39]), (2, c), (3, c)], None))
        self.assertEqual(len(rows), 10)
        for r in rows:
            self.assertEqual(r["target_spikes"], 40.)
            self.assertAlmostEqual(r["dot"], 0.)
            self.assertAlmostEqual(r["symmetric"], 0.)


class TestCountOverlap(unittest.TestCase):
    def test_counts_and_no_random_tie_breaking(self):
        import pandas as pd

        from scripts.trajectory_overlap import common_counts

        rows = []
        for task, budgets, values in [("pf", [4, 4, 5, 7], [1, 3, 4, 8]), ("linear", [4, 5, 5, 6], [1, 2, 6, 1])]:
            for i, (n, v) in enumerate(zip(budgets, values, strict=True)):
                rows.append({"animal": task, "task": task, "session": "one", "lag_ms": 0, "target_spikes": n/10,
                             "event": i, "dot": v, "other": 0., "symmetric": v})
        r = common_counts(pd.DataFrame(rows)).iloc[0]
        self.assertEqual(r.overlap, 2)
        self.assertEqual(r.mean_spikes, 4.5)
        self.assertEqual(r.pf_agreement, 3.)
        self.assertEqual(r.linear_agreement, 2.5)
