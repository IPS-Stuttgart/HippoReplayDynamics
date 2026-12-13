import unittest

import numpy as np
from scipy.sparse import csr_matrix, eye

from scripts.heading_calibration import sample_counts
from scripts.heading_transfer import Heading, inputs
from scripts.persistence_synthetic import Simulator
from scripts.switch_validation import splits


class TestSimulator(unittest.TestCase):
    def setUp(self):
        self.model = Heading(np.arange(11.)[:, None]*6.)
        self.sim = Simulator(self.model)

    def test_deterministic_stream(self):
        for truth in ("static", "redraw", "fixed", "ms24", "ms48", "ms96", "ms192", "d60", "d90"):
            x = self.sim.path(truth, 40, np.random.default_rng(23))
            np.testing.assert_array_equal(x, self.sim.path(truth, 40, np.random.default_rng(23)))
            self.assertTrue(((0 <= x) & (x < self.model.k.n)).all())
            if truth == "static":
                self.assertEqual(len(np.unique(x)), 1)
        with self.assertRaises(ValueError):
            self.sim.path("ms0", 40, np.random.default_rng(13))

    def test_motion_autocorrelation(self):
        # In a periodic deterministic drift model the observed displacement
        # directly reports the current sign. A refresh can keep that sign.
        h = self.model
        h.prior = np.array([0., 1., 0.])
        h.transition = np.eye(3)
        h.k.drift = tuple(csr_matrix(np.roll(np.eye(11), i, axis=0)) for i in (-1, 1))
        h.other["d45"] = eye(11)
        sim = Simulator(h)
        rng = np.random.default_rng(145)
        self.assertEqual(len(np.unique(sim.path("d45", 40, rng))), 1)
        for truth, rho in [("fixed", 1.), ("redraw", 0.), ("ms96", np.exp(-4/96))]:
            x = sim.path(truth, 12000, rng)
            sign = (np.diff(x)+1) % 11 - 1
            self.assertTrue((abs(sign) == 1).all())
            self.assertAlmostEqual(np.mean(sign[1:]*sign[:-1]), rho, delta=.025)

    def test_emission_shape_and_budget(self):
        rng = np.random.default_rng(90)
        rates = rng.uniform(.01, 5., size=(12, 11))
        c = rng.poisson(.2, size=(40, 12))
        c[:5] = 0
        for split in (0, 4):
            sim = np.random.default_rng(25)
            path = self.sim.path("ms48", len(c), sim)
            fake = np.zeros_like(c)
            for ix in list(splits(len(rates)))[split]:
                fake[:, ix] = sample_counts(rates[ix], path, c[:, ix].sum(axis=1), sim)
            expected = inputs(fake, rates)
            actual = self.sim.emissions(rates, c, "ms48", np.random.default_rng(25), split)
            for a, b in zip(actual, expected, strict=True):
                np.testing.assert_allclose(a, b[split:split+1])
            self.assertEqual(actual[2][0], inputs(c, rates)[2][split])
        with self.assertRaises(ValueError):
            self.sim.emissions(rates, c, "ms96", rng, -1)
