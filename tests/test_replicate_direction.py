import unittest

import numpy as np

from scripts.heading_forecast import half_scores
from scripts.heading_memory import memory_score
from scripts.heading_transfer import Heading, inputs
from scripts.replicate_direction import delta, make_counts, nonoverlap, scores, select_events


class TestReplication(unittest.TestCase):
    def test_pad_and_batch_match_individual_analyses(self):
        rng = np.random.default_rng(17)
        xy = np.array([[0., 0.], [6., 0.], [6., 6.], [0., 6.]])
        h, slow = Heading(xy), Heading(xy, speed=4.)
        rates = rng.uniform(.01, 30., (12, len(xy)))
        data = [inputs(rng.poisson(.15, (n, len(rates))), rates) for n in (8, 17, 4)]
        ix = [np.arange(a.shape[1])[::-1] for a, _, _ in data]
        out = scores(h, slow, data, ix)
        for i, (a, b, _) in enumerate(data):
            original = h.predict(a, b)
            for key in ("signed", "redraw", "blind", "axis", "d90", "d60"):
                self.assertAlmostEqual(original[key].mean(), out[key][i], places=10)
            late = half_scores(h, a, b)
            self.assertAlmostEqual((late["decay"]-late["uniform_late"]).mean(), out["late"][i], places=10)
            self.assertAlmostEqual((late["decay"]-late["decay_blind"]).mean(), out["late_sign"][i], places=10)
            self.assertAlmostEqual((late["decay"]-late["decay_reversed"]).mean(), out["late_vs_reversed"][i], places=10)
            ll = np.concatenate([a, a+b])
            for law, matrix in (("ms96", ll), ("shuffle96", ll[:, ::-1])):
                score = delta(memory_score(h.k, matrix, np.exp(-4/96)))
                self.assertAlmostEqual(score.mean(), out[law][i], places=10)

    def test_spike_and_running_boundaries(self):
        t = np.arange(6.)
        np.testing.assert_array_equal(nonoverlap(t, np.array([[1., 2.], [1.1, 1.2], [3.5, 4.1]])),
                                      [True, False, True, False, False])
        c = make_counts([np.array([-.1, 0., .003, .004, .008, .010])], 0., .011)
        np.testing.assert_array_equal(c[:, 0], [2, 1])

    def test_selection(self):
        t = np.arange(400.)
        ev = np.column_stack([t, t+.016])
        a, n = select_events(ev, 30)
        self.assertEqual(n, 400)
        np.testing.assert_array_equal(a//2, np.arange(200))
        np.testing.assert_array_equal(a, select_events(ev, 30)[0])
        self.assertEqual(len(select_events(np.array([[0., .015], [1., 2.], [3., 4.1]]), 9)[0]), 1)
