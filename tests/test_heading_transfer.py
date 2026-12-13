import unittest

import numpy as np

from scripts.heading_transfer import Heading, conditional, inputs, odd


class HeadingTests(unittest.TestCase):
    def test_consistent_with_existing_models(self):
        rng = np.random.default_rng(42)
        for xy in (np.arange(6)[:, None]*6., np.array([[0., 0.], [6., 0.], [6., 6.]])):
            h = Heading(xy)
            a, b = rng.normal(size=(2, 3, 11, len(xy)))
            result = h.predict(a, b)
            for model, key in (("drift", "signed"), ("drift_redraw", "redraw"), ("imm", "d60")):
                base = h.k.score(np.concatenate([a, a+b]), [model])[model]
                np.testing.assert_allclose(result[key], base[3:] - base[:3], atol=1e-11)
            if xy.shape[1] == 1:
                np.testing.assert_allclose(result["axis"], result["redraw"], atol=1e-11)
            for key in ("whole_dot", "within_dot", "across_dot", "late_vs_blind"):
                np.testing.assert_allclose(h.predict(a, np.zeros_like(b))[key], 0., atol=1e-11)

    def test_stationary_and_moving(self):
        x = np.arange(33)[:, None]*6.
        m = Heading(x)
        fixed = np.full((2, 21), 0.)
        moving = np.stack([np.arange(21)*3.2 + 32, np.arange(21)*(-3.2)+128])
        for position in (fixed, moving):
            ll = -0.5*((x[:, 0]-position[:, :, None])/12)**2
            z = m.logs(np.stack([ll, ll[:, ::-1]], axis=1))
            v = odd(z, m.u)
            r = m.predict(ll, ll)
            if position is fixed:
                np.testing.assert_allclose(v, 0., atol=1e-12)
                np.testing.assert_allclose(r["across_dot"], 0., atol=1e-12)
            else:
                assert v[0, 0] > .5 and v[1, 0] < -.5
                assert (r["across_dot"] > 0.).all()
                flipped = m.predict(ll, ll[:, ::-1])
                np.testing.assert_allclose(r["whole_dot"], -flipped["whole_dot"], atol=1e-12)
                assert (r["signed"] > r["blind"]).all()

    def test_conditioning(self):
        a = np.tile([1., 2., 1., 2.], (2, 1))
        scores = conditional(a, a*2)
        np.testing.assert_allclose(scores["signed"], scores["blind"])
        a, b, held = inputs(np.zeros((12, 5)), np.ones((5, 7)))
        assert a.shape == b.shape == (5, 12, 7) and held.sum() == 0
