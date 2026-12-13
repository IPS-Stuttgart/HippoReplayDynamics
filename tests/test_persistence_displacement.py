import unittest

import numpy as np

from scripts.heading_transfer import Heading
from scripts.persistence_displacement import displacement, evaluate, lag_scores


class TestWalk(unittest.TestCase):
    def test_reversible_posterior(self):
        xy = np.array([[0.], [3.], [8.], [10.]])
        k = Heading(xy, wide=False).k.diff
        z = np.zeros((1, 40, len(xy)))
        z[0, 1] = [1, 2, 0, 0]
        z[0, 4] = [-1, 0, 1, 2]
        z[0, 9] = [0, 0, 1, 1]
        occupied = z.any(axis=-1)
        v = displacement(k, xy, z, occupied)
        joint = np.exp(z[0, 4, :, None]+z[0, 1, None, :]) * np.linalg.matrix_power(k.toarray(), 3)/k.diagonal()
        self.assertAlmostEqual(v[0, 0, 0], ((xy-xy.T)*joint).sum()/joint.sum())
        self.assertEqual(v[0, 1, 0], 0.)
        r = displacement(k, xy, z[:, ::-1], occupied[:, ::-1])
        np.testing.assert_allclose(v, -r[:, ::-1], atol=1e-11)

    def test_others(self):
        v = np.ones((3, 2, 4, 5, 2))
        v[1] *= -1
        for _, d, o in lag_scores(v):
            np.testing.assert_allclose(d, 2.)
            np.testing.assert_allclose(o, [0., -2., 0.])

    def test_complete(self):
        rng = np.random.default_rng(99)
        xy = np.arange(9.)[:, None]*6.
        rates = rng.uniform(.01, 3., (10, len(xy)))
        events = [(i, rng.poisson(.15, (40, 10))) for i in range(2)]
        rows = list(evaluate("pf", "Rat1", "test", xy, rates, events, None))
        self.assertEqual(len(rows), 2*6*5)
