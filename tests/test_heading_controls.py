import unittest

import numpy as np

from scripts.heading_controls import permutation


class PermutationTests(unittest.TestCase):
    def test_envelope_and_local(self):
        totals = np.tile(np.arange(7), 9)
        t = np.arange(len(totals))
        for kind in ("envelope", "local"):
            ix = permutation(totals, kind, np.random.default_rng(99))
            np.testing.assert_array_equal(np.sort(ix), t)
            assert (ix != t).sum() > 30
            if kind == "envelope":
                np.testing.assert_array_equal(totals[ix], totals)
            else:
                np.testing.assert_array_equal(ix // 5, t // 5)
