import unittest

import numpy as np

from scripts.heading_transfer import Heading, inputs
from scripts.persistence_recovery import CANDIDATES, TRUTHS, central, cross_products, likelihoods, recovery, selection
from scripts.trajectory_lag import metrics, windows


class RecoveryTest(unittest.TestCase):
    def setUp(self):
        self.xy = np.arange(20.)[:, None]*6.
        rng = np.random.default_rng(60)
        self.rates = rng.uniform(.1, 30., (12, 20))
        self.c = rng.poisson(.3, (40, 12))

    def test_window_products(self):
        h = Heading(self.xy)
        bat = [inputs(c, self.rates) for c in (self.c, self.c[::-1])]
        out = cross_products(h, bat)
        for j, row in enumerate(metrics(windows(h, bat), h.u, np.ones((2, 5)))):
            d = np.mean([out[f"w{i}{i+j}"] for i in range(5-j)], axis=0)
            np.testing.assert_allclose(d, row["dot"], atol=1e-14)
        cm = self.c.copy()
        cm[16:24] = self.c[16:24][::-1]
        alt = cross_products(h, [inputs(cm, self.rates)])
        for key, x in out.items():
            self.assertAlmostEqual(alt[key][0], x[0]*(-1)**key.count("2"), places=12)

    def test_recovery_panel(self):
        batch = list(recovery("linear", "Con_1", "test", self.xy, self.rates, [(2, self.c)], None))
        self.assertEqual([r["truth"] for r in batch], list(TRUTHS))
        self.assertEqual(len({r["spikes"] for r in batch}), 1)
        h = Heading(self.xy)
        scores = likelihoods(h, [inputs(self.c, self.rates)])
        for k in CANDIDATES:
            self.assertAlmostEqual(scores[k][0], batch[0][k], places=10)

    def test_support(self):
        self.assertEqual(len(selection(list(range(200)), 80)), 80)
        self.assertEqual(selection(list(range(7)), 12), list(range(7)))
        self.assertEqual(selection([], 12), [])
        x = central([(1, self.c[:39]), (2, np.pad(self.c, ((1, 1), (0, 0))))])
        self.assertEqual(len(x), 1)
        np.testing.assert_array_equal(x[0][1], self.c)
