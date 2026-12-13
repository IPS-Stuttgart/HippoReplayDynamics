import unittest

import numpy as np

from scripts.heading_sensitivity import contrast, sample
from scripts.heading_transfer import Heading


class SensitivityTests(unittest.TestCase):
    def test_strata(self):
        for n in (19, 500):
            ids = sample("Rat1/Open2", np.arange(n))
            assert len(ids) == len(set(ids)) == min(60, n)
            assert ids == sorted(ids) == sample("Rat1/Open2", np.arange(n)[::-1])

    def test_endpoints_and_flat_case(self):
        h = Heading(np.array([[0., 0.], [6., 0.], [6., 6.], [0., 6.]]))
        a, b = np.random.default_rng(1).normal(size=(2, 3, 13, 4))
        full = h.predict(a, b)
        scored = contrast(h, a, b, memory=True)
        for k in full.keys() & scored.keys():
            np.testing.assert_allclose(full[k], scored[k], atol=1e-12)
        for value in contrast(h, a, 0*b, memory=True).values():
            np.testing.assert_allclose(value, 0., atol=1e-12)
