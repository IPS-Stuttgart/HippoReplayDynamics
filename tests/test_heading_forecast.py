import unittest

import numpy as np

from scripts.heading_forecast import half_scores
from scripts.heading_transfer import Heading


class ForecastTest(unittest.TestCase):
    def test_matches_whole_transfer_and_odd_bin(self):
        h = Heading(np.arange(15)[:, None]*6.)
        a, b = np.random.default_rng(51).normal(size=(2, 3, 13, 15))
        f = half_scores(h, a, b)
        orig = h.predict(a, b)
        np.testing.assert_allclose(f["fixed"] - f["uniform_late"], orig["late_vs_uniform"], atol=1e-12)
        np.testing.assert_allclose(f["fixed"] - f["fixed_blind"], orig["late_vs_blind"], atol=1e-12)
        a[:, 6] = b[:, 6] = -200
        for name, v in half_scores(h, a, b).items():
            np.testing.assert_allclose(v, f[name], atol=1e-12)
        for name in ("fixed", "weak", "decay"):
            np.testing.assert_allclose(f[name+"_blind"], f["uniform_late"], atol=1e-12)
        flat = half_scores(h, np.zeros_like(a), np.zeros_like(b))
        for value in flat.values():
            np.testing.assert_allclose(value, 0., atol=1e-12)
