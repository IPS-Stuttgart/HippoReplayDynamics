import unittest

import numpy as np

from scripts.heading_transfer import Heading, inputs
from scripts.replicate_order import directions, paired


class TestOrder(unittest.TestCase):
    def test_compare_original_and_reverse(self):
        rng = np.random.default_rng(104)
        xy = np.array([[0., 0.], [6., 0.], [6., 6.], [0., 6.]])
        model = Heading(xy)
        rates = rng.uniform(.1, 15., (12, len(xy)))
        batches = [inputs(rng.poisson(.25, (n, len(rates))), rates) for n in (8, 11, 6)]
        v = directions(model, batches)
        z = paired(v)
        for i, (a, b, _) in enumerate(batches):
            reference = model.predict(a, b)
            for key in ("within", "across"):
                self.assertAlmostEqual(z[key][i], reference[key+"_dot"].mean(), places=12)
            early = v[i, :2]
            late = np.delete(v, i, axis=0)[:, [3, 2]]
            self.assertAlmostEqual(z["other_events"][i], (early*late).sum(axis=-1).mean(), places=12)
        opposite = [(np.concatenate([s[:, :4][:, ::-1], s[:, 4:]], axis=1)) for s in batches[0][:2]]
        flipped = directions(model, [(*opposite, None)])
        self.assertAlmostEqual(paired(flipped)["across"][0], -z["across"][0], places=12)
        self.assertTrue(np.isnan(paired(flipped)["adjusted"][0]))

    def test_time_symmetric_activity(self):
        model = Heading(np.arange(10.)[:, None]*6.)
        ll = np.tile(np.arange(10.), (5, 20, 1))
        z = directions(model, [(ll, ll, None)])
        np.testing.assert_allclose(z, 0., atol=1e-14)
