"""Independent-bin decoding against the original scalar trend calculation."""

import unittest

import numpy as np
import pandas as pd

from scripts.persistence_trend import evaluate_trends, moments, vectors
from scripts.switch_validation import observation, splits
from scripts.trajectory_screen import trend


class TestTrends(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(517)
        self.xy = rng.uniform(-30, 80, (32, 2))
        self.rates = rng.uniform(.05, 12., (15, len(self.xy)))
        self.counts = rng.poisson(.25, (40, len(self.rates)))
        self.counts[3:9] = 0

    def test_original_trend_and_time_reversal(self):
        stats = moments(self.xy, self.rates, self.counts)
        for width in (4, 8):
            v = vectors(stats, width, 40//width)
            reverse = vectors(stats[:, :, ::-1], width, 40//width)
            np.testing.assert_allclose(v, -reverse[:, :, ::-1], atol=1e-12)
            for split, pair in enumerate(splits(len(self.rates))):
                for pop, idx in enumerate(pair):
                    x = self.counts[:, idx]
                    ll = observation(x, self.rates[idx])["identity"]
                    for k in range(40//width):
                        ix = slice(k*width, (k+1)*width)
                        ref, _ = trend(self.xy, ll[ix], x[ix].sum(axis=1))
                        np.testing.assert_allclose(v[pop, split, k], ref, atol=1e-12)

    def test_complete_windows_and_other_events(self):
        c = self.counts
        padded = np.pad(c, ((1, 2), (0, 0)), constant_values=20)
        events = [(0, c), (1, padded), (2, c[:7]), (3, np.zeros_like(c[:12]))]
        out = pd.DataFrame(evaluate_trends("pf", "rat", "one", self.xy, self.rates, events, None))
        self.assertEqual(len(out[out.event == 2]), 1)
        self.assertTrue(out[out.event == 2].other.isna().all())
        self.assertTrue((out[out.event == 3].signal_fraction == 0.).all())
        self.assertTrue((out[out.event == 3]["dot"] == 0.).all())
        x = out[out.panel == "center160"]
        self.assertEqual(len(x), 10)
        self.assertEqual(set(x.lag_ms), {0, 32, 64, 96, 128})
        np.testing.assert_allclose(x["dot"], x.other, atol=1e-12)
        v = vectors(moments(self.xy, self.rates, c), 8, 5)
        expected = np.mean([v[p, s, t] @ v[1-p, s, t+2] for p in (0, 1) for s in range(5) for t in range(3)])
        np.testing.assert_allclose(x.loc[x.lag_ms == 64, "dot"], expected, atol=1e-12)

    def test_static_and_no_center_panel_for_mice(self):
        rows = list(evaluate_trends("cheese", "a", "s", self.xy, self.rates,
                                    [(0, np.tile(self.counts[:1], (40, 1)))], None))
        self.assertEqual(len(rows), 10)
        for row in rows:
            self.assertEqual(row["panel"], "all")
            self.assertEqual(row["dot"], 0.)
            self.assertEqual(row["signal_fraction"], 0.)
