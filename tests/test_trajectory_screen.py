import unittest

import numpy as np

from scripts.heading_forecast import half_scores
from scripts.heading_transfer import Heading, inputs
from scripts.trajectory_screen import evaluate, forecast, score, screen, trend


class ScreenTests(unittest.TestCase):
    def setUp(self):
        self.xy = np.arange(12)[:, None]*6.
        self.rng = np.random.default_rng(4)
        self.counts = self.rng.poisson(.35, (21, 10))
        self.rates = self.rng.uniform(.01, 20., (10, 12))

    def test_monotone_and_static(self):
        ll = 50*np.eye(12)
        c = np.ones(12)
        v, t = trend(self.xy, ll, c, 77)
        w, u = trend(self.xy, ll[::-1], c, 77)
        np.testing.assert_allclose(v, -w)
        self.assertAlmostEqual(t["span"], 66.)
        self.assertAlmostEqual(t["r2"], 1.)
        self.assertEqual(t["p"], u["p"])
        self.assertLessEqual(t["p"], .05)
        self.assertEqual(trend(self.xy, ll*0, c, 77)[1]["p"], 1.)
        self.assertEqual(trend(self.xy, ll, c*0, 77)[1]["p"], 1.)
        self.assertEqual(trend(self.xy, ll, np.arange(12)<5, 77)[1]["p"], 1.)

    def test_masks(self):
        a, b, _ = inputs(self.counts, self.rates)
        c = np.ones(21)
        old = screen(self.xy, a[0], c, [77])[2]
        a[0, 10:] = b[0, 10:]
        c[10:] = 0
        new = screen(self.xy, a[0], c, [77])[2]
        for key in old:
            if key.startswith("early_"):
                self.assertEqual(old[key], new[key])

    def test_held_neurons_cannot_change_screen(self):
        from scripts.switch_validation import splits
        x = self.counts.copy()
        def run():
            return evaluate("linear", "rat", "one", self.xy, self.rates, [(43, x)], {43})[0]
        original = run()
        x[:, next(splits(10))[1]] = 0
        changed = run()
        for k in ("p", "r2", "span", "early_p", "early_train", "train", "active"):
            self.assertEqual(original[k], changed[k])
        self.assertEqual(changed["spikes"], 0)
        self.assertAlmostEqual(changed["ms96"], 0.)

    def test_batch_and_time_direction(self):
        model = Heading(self.xy)
        batches = [inputs(self.counts[:n], self.rates) for n in [21, 12]]
        z = score(model, batches)
        for i, batch in enumerate(batches):
            a, b, _ = batch
            ix = slice(5*i, 5*i+5)
            ref = model.predict(a, b)
            for key in ("signed", "blind", "redraw", "d60"):
                np.testing.assert_allclose(z[key][ix], ref[key], atol=1e-10)
            flip = forecast(model, [(b, a, None)])
            old = half_scores(model, a, b)
            np.testing.assert_allclose((z["late_reverse"][ix]+flip["late_reverse"])/2, old["decay"]-old["decay_reversed"], atol=1e-10)
            rev = a.copy()
            h = a.shape[1]//2
            rev[:, :h] = a[:, :h][:, ::-1]
            flipped = forecast(model, [(rev, b, None)])
            np.testing.assert_allclose(z["late_symmetric"][ix], -flipped["late_symmetric"], atol=1e-10)
