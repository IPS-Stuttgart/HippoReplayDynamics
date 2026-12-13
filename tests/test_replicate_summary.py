import unittest

import numpy as np
import pandas as pd

from scripts.heading_transfer import Heading
from scripts.replicate_direction import scores
from scripts.replicate_order import directions
from scripts.summarize_replication import holm, select_nulls, validate


class TestReplicationSummary(unittest.TestCase):
    def test_other_animals_and_spike_weighting(self):
        f = pd.DataFrame({"task": ["x"]*3, "animal": ["a", "b", "c"], "spikes": [500, 1, 3],
                          "d45": [-400, 2., -3], "d60": [0, 0, 0]})
        result = select_nulls(f, ["d45", "d60"])
        self.assertEqual(result["x", "a"], "d45")
        self.assertEqual(result["x", "b"], "d60")
        f.loc[0, "d45"] = 2000
        self.assertEqual(select_nulls(f, ["d45", "d60"])["x", "a"], "d45")

    def test_holm(self):
        np.testing.assert_allclose(holm([.2, .01, .011]), [.2, .03, .03])

    def test_bad_pairing(self):
        key = {"task": "x", "animal": "a", "session": "s"}
        q = pd.DataFrame([{**key, "status": "ok", "selected": 2, "eligible": 2}])
        f = pd.DataFrame([{**key, "event": 0}]*2)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            validate(f, q, {("x", "a", "s")})
        with self.assertRaisesRegex(ValueError, "event count"):
            validate(f.iloc[:1], q, {("x", "a", "s")})

    def test_static_boundary_counterexample(self):
        # Identical evidence in every bin for both groups. No sequence.
        x = np.arange(35.)[:, None]*6.
        ll = np.tile(-.5*(x[:, 0]/12.)**2, (5, 20, 1))
        h = Heading(x)
        batches = [(ll, ll, None)]
        out = scores(h, Heading(x, speed=4.), batches, [np.arange(20)[::-1]])
        self.assertGreater(out["ms96"][0]-out["redraw"][0], .02)
        self.assertGreater(out["late"][0], .13)
        self.assertAlmostEqual(out["late_vs_reversed"][0], 0.)
        np.testing.assert_allclose(directions(h, batches), 0., atol=1e-14)
