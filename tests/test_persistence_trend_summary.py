"""Support, singleton and weighting checks for the spatial trend audit."""

import unittest

import numpy as np
import pandas as pd

from scripts.persistence_trend import evaluate_trends
from scripts.persistence_trend_summary import summaries, validate


class TestTrendSummary(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(83)
        xy = np.arange(8)[:, None]*6.
        maps = rng.uniform(.1, 5., (10, len(xy)))
        events = [(i, rng.poisson(.3, (n, len(maps)))) for i, n in enumerate([5, 14, 25, 40, 41])]
        self.data = pd.DataFrame(evaluate_trends("pf", "rat", "s", xy, maps, events, None))
        self.reference = pd.DataFrame([{"task": "pf", "animal": "rat", "sessions": 1, "events": 5, "long": 3}])

    def test_validate(self):
        validate(self.data, self.reference)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            validate(self.data.iloc[:-1], self.reference)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            validate(pd.concat([self.data, self.data.iloc[:1]]), self.reference)
        with self.assertRaisesRegex(ValueError, "other-event"):
            validate(self.data.fillna(0.), self.reference)
        with self.assertRaisesRegex(ValueError, "animal coverage"):
            validate(self.data, self.reference.assign(long=2))

    def test_common_support(self):
        a, s = summaries(self.data)
        g = s[s.panel == "common"]
        self.assertEqual(g.events.tolist(), [4, 4, 4, 3, 3, 3])
        self.assertEqual(g.adjusted_events.tolist(), [2]*6)
        self.assertEqual(a[a.panel == "center160"].adjusted_events.tolist(), [2]*5)
        self.assertEqual(s[(s.panel == "all") & (s.width_ms == 16) & (s.lag_ms == 0)].events.item(), 5)

    def test_equal_animal_weights(self):
        short = self.data[(self.data.panel == "all") & (self.data.width_ms == 16) & (self.data.lag_ms == 0)]
        a = short.assign(dot=.1, other=.2, signal_fraction=1.)
        b = short.iloc[:1].assign(animal="two", dot=.5, other=np.nan, signal_fraction=.5)
        _, s = summaries(pd.concat([a, b]))
        r = s[s.panel == "all"].iloc[0]
        self.assertAlmostEqual(r["dot"], .3)
        self.assertAlmostEqual(r.adjusted, -.1)
        self.assertAlmostEqual(r.signal_fraction, .75)
        self.assertEqual((r.dot_positive, r.adjusted_animals, r.adjusted_positive), (2, 1, 0))
