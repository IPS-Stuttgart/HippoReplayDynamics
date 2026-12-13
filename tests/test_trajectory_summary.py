"""Synthetic checks of paired animal-level trajectory contrasts."""

import unittest

import numpy as np
import pandas as pd

from scripts.summarize_trajectory import LOG2, WHOLE, aggregate, coverage, duration, estimates, paired


def row(animal, event, split, *, high, spikes, bits, **overrides):
    return {"task": "pf", "animal": animal, "session": "s", "event": event, "split": split,
            "previous": 1, "scale": "d60", "bins": 20, "active": 6, "train": 12, "span": 18.,
            "p": .05 if high else .1, "early_p": .1 if high else .05, "early_span": 12.,
            "early_train": 7, "early_active": 6, "spikes": spikes, "late_spikes": spikes//2,
            **{k: bits*LOG2 for k in WHOLE[:-1]}, "projection": .3 if high else -.1,
            "late": bits*LOG2, "late_symmetric": 0., "late_reverse": 0., "future_projection": .2,
            **overrides}


class TestTrajectorySummary(unittest.TestCase):
    def test_denominators_and_zero_spikes(self):
        f = pd.DataFrame([row("a", i, 0, high=True, spikes=n, bits=b, projection=v)
                          for i, (n, b, v) in enumerate([(2, 3, .1), (6, 1, .5), (0, 0, 0.)])])
        self.assertAlmostEqual(estimates(f, False)["gain"], .5)
        self.assertAlmostEqual(estimates(f, False)["projection"], .2)
        self.assertAlmostEqual(estimates(f, True)["late"], 1.)
        self.assertTrue(np.isnan(estimates(f.tail(1), False)["gain"]))

    def test_direction_of_pairs_and_equal_animal_weighting(self):
        rows = []
        for animal, splits, bits in [("a", 3, 8), ("b", 1, 2), ("c", 1, 4)]:
            for s in range(splits):
                rows.extend([row(animal, 1, s, high=True, spikes=4, bits=bits),
                             row(animal, 2, s, high=False, spikes=2, bits=2)])
        f = pd.DataFrame(rows).sample(frac=1., random_state=19)
        a = pd.DataFrame(paired(f, "long"))
        np.testing.assert_allclose(a.diff_gain, [1., -.5, 0.])
        z = aggregate(a, False).set_index("metric").loc["gain"]
        self.assertEqual((z.pairs, z.unique_events, z.high_events), (5, 6, 3))
        self.assertEqual((z.positive_diff, z.negative_diff, z.positive_high), (1, 1, 3))
        self.assertAlmostEqual(z["diff"], 1/6)
        early = pd.DataFrame(paired(f, "long", early=True))
        np.testing.assert_allclose(early.diff_late, [-2., 1., 0.])
        self.assertTrue(early.high_mean_train.eq(7).all())

    def test_coverage_counts_events_separately_from_splits(self):
        f = pd.DataFrame([row("a", i, s, high=(s < 2), spikes=3, bits=1,
                              bins=19 if i == 0 else 20, active=5 if i == 1 else 6, previous=int(i == 1))
                          for i in range(3) for s in range(5)])
        x = coverage(f).iloc[0]
        self.assertEqual((x.events, x.new, x.long, x.new_long), (3, 2, 2, 1))
        self.assertEqual((x.eligible_splits, x.candidate_splits, x.events_with_candidate_split), (5, 2, 1))

    def test_duration_weighted_session_and_split_adjustment(self):
        rows = []
        for session in (0, 1):
            for i, bins in enumerate([19, 20, 24, 25, 30, 40, 60, 80, 100, 124, 125]):
                for s in range(5):
                    spikes = (i+s+session) % 6
                    train = 19+i-spikes
                    z = np.log1p(train)
                    rate = .03*bins/25 + z-.5*z**2+.1*z**3 + 3*session + s*session
                    if not 25 <= bins <= 124:
                        rate += 200.
                    rows.append(row("a", i, s, high=True, session=str(session), spikes=spikes,
                                    bits=rate*spikes, bins=bins, train=train))
        f = pd.DataFrame(rows).sample(frac=1., random_state=2)
        counts, slopes = duration(f)
        self.assertEqual(counts.events.tolist(), [2, 6, 2, 2, 2, 6, 2])
        self.assertEqual(slopes.events_with_test_spikes.item(), 14)
        self.assertAlmostEqual(slopes.vs_fixed.item(), .03, places=10)
