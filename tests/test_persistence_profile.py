"""Tests of the held-out memory scale profile."""

import unittest

import numpy as np
import pandas as pd

from scripts.persistence_profile import BASE, animal_gains, estimate, rat_bands, summary


def record(name, count, ms24, ms96, ms192, fixed, duration=120):
    # Likelihoods in nats, desired paired gains in bits per spike.
    ref = -count*20.
    scores = {key: ref + gain*count*np.log(2.) for key, gain in zip(BASE, (0, ms24, ms96, ms192, fixed), strict=True)}
    return {"animal": name, "task": "linear", "spikes": count, "bins": duration//4, **scores}


class TestProfile(unittest.TestCase):
    def test_selection_isolated_from_test_animal_and_equal_weighted(self):
        sample = pd.DataFrame([
            record("test", 100, 0, 0, 100, 0),
            record("small", 1, 0, 2, 0, 3),
            record("large", 1000, 1, 2, 0, 0),
        ])
        held = estimate(sample, "full", BASE).set_index("animal").loc["test"]
        self.assertEqual(held.choice, "ms96")
        self.assertEqual(held.rival, "fixed")
        self.assertEqual(held.best_on_test, "ms192")
        self.assertAlmostEqual(held.choice_gain, 0.)
        sample.loc[0, "ms96"] += 10000.
        again = estimate(sample, "full", BASE).set_index("animal").loc["test"]
        self.assertEqual(held.choice, again.choice)
        self.assertEqual(held.rival, again.rival)

    def test_animal_denominators_and_signs(self):
        sample = pd.DataFrame([
            record("a", 1, 0, 3, 1, 0), record("a", 3, 0, 1, 1, 0),
            record("a", 0, 0, 0, 0, 0), record("b", 100, 0, 2, 3, 0),
        ])
        table = estimate(sample, "full", BASE)
        self.assertAlmostEqual(table.ms96.iloc[0], 1.5)
        self.assertEqual(table.events.iloc[0], 3)
        report = summary(table).set_index("model")
        self.assertAlmostEqual(report.loc["ms96", "gain_vs_redraw"], 1.75)
        result = report.loc["ms192"]
        self.assertAlmostEqual(result.ms96_minus_model, -.25)
        self.assertEqual((result.ms96_positive, result.ms96_negative), (1, 1))
        self.assertAlmostEqual(result.two_sided_sign_p, 1.)
        self.assertTrue(np.isnan(report.loc["rival_gain", "two_sided_sign_p"]))

    def test_duration_assignment_and_weighting(self):
        data = []
        for name in ("one", "two", "three"):
            data.extend([record(name, 500, 5, 0, 0, 0, 116), record(name, 500, 5, 0, 0, 0, 500),
                         record(name, 2, 0, 2, 0, 0, 120), record(name, 1, 0, 0, 0, 1, 160),
                         record(name, 2, 0, 0, 0, 1, 240), record(name, 3, 0, 0, 0, 1, 320)])
        bands, adaptation = rat_bands(pd.DataFrame(data), BASE)
        self.assertEqual(len(bands), 15)
        self.assertTrue(adaptation.events.eq(4).all())
        self.assertTrue(adaptation.single_choice.eq("fixed").all())
        np.testing.assert_allclose(adaptation.adaptive_gain, 10/8)
        np.testing.assert_allclose(adaptation.adaptive_minus_single, 4/8)

    def test_reject_noncomparable_panels(self):
        a, b = record("one", 1, 1, 1, 1, 1), record("two", 1, 1, 1, 1, 1)
        for bad in [[a], [a, dict(b, task="pf")], [a, dict(b, spikes=0)], [a, dict(b, ms96=np.nan)]]:
            with self.assertRaises(ValueError):
                animal_gains(pd.DataFrame(bad), BASE)
