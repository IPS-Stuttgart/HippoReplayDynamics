import unittest

import numpy as np

from scripts.persistence_power import REPS, calibrate, decode, products
from scripts.persistence_trend import moments, vectors
from scripts.switch_validation import splits


class TestCalibration(unittest.TestCase):
    def test_matches_original_trend(self):
        rng = np.random.default_rng(713)
        x = np.arange(8.)[:, None]*5.
        rates = rng.uniform(.1, 5., (12, 8))
        c = rng.poisson(.25, (40, 12))
        center = x - x.mean()
        design = np.column_stack((center, center**2))
        ref = vectors(moments(x, rates, c), 8, 5)
        for j, ix in enumerate(next(splits(12))):
            log = np.log(rates[ix]) - np.log(rates[ix].sum(axis=0))
            decoded = decode(design, log, c[:, ix][None])
            np.testing.assert_allclose(decoded, ref[j, :1], atol=1e-12)
        rows = list(calibrate("linear", "A", "B", x, rates, [(7, c)], None))
        self.assertEqual(len(rows), 1+3*REPS)
        self.assertAlmostEqual(rows[0]["dot32"], products(ref)[0, 1])
        self.assertTrue(all(r["path0"] >= 0 for r in rows[1:]))

    def test_perfect_motion(self):
        v = np.ones((2, 1, 5, 1))
        v[:, :, 1::2] *= -1
        np.testing.assert_allclose(products(v), [[1, -1, 1, -1, 1]])
