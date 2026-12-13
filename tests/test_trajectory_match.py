import unittest

import pandas as pd

from scripts.trajectory_match import match


def row(event, p, bins=20, **kwargs):
    return {"task": "linear", "animal": "a", "session": "s", "split": 0,
            "event": event, "bins": bins, "train": 12, "active": 6, "p": p, "span": 25.,
            "early_train": 8, "early_active": 6, "early_p": p, "early_span": 20., **kwargs}


class TestTrajectoryMatch(unittest.TestCase):
    def test_maximum_cardinality_precedes_cost(self):
        # The nearest choice for candidate 1 is the only control for candidate 2.
        frame = pd.DataFrame([row(1, .05, 25), row(2, .01, 30), row(3, .06, 25), row(4, .3, 20)],
                             index=["h1", "h2", "c1", "c2"])
        out = match(frame)
        self.assertEqual(list(zip(out.high, out.control, strict=True)), [("h1", "c2"), ("h2", "c1")])
        self.assertAlmostEqual(out.distance.iloc[0], 1.)

    def test_min_cost_and_tie_order(self):
        frame = pd.DataFrame([row(1, .01, 21), row(2, .01, 24), row(3, .2, 24),
                              row(4, .3, 21), row(5, .4, 21)], index=[50, 41, 30, 29, 2])
        expected = pd.DataFrame({"high": [50, 41], "control": [29, 30], "distance": [0., 0.]})
        pd.testing.assert_frame_equal(match(frame.iloc[::-1]), expected)
        pd.testing.assert_frame_equal(match(frame), expected)

    def test_thresholds_and_scale(self):
        frame = pd.DataFrame([row(1, .05), row(2, .06, 25, train=18, active=9, span=1.)])
        self.assertAlmostEqual(match(frame, excursion=25.).distance.iloc[0], 3.)
        self.assertTrue(match(frame, excursion=26.).empty)
        self.assertTrue(match(frame, scale=.99).empty)
        for key, value in [("train", 19), ("active", 10), ("bins", 26), ("active", 5), ("p", .05)]:
            altered = frame.copy()
            altered.loc[1, key] = value
            self.assertTrue(match(altered).empty, key)

    def test_groups_and_leakage(self):
        frame = pd.DataFrame([row(1, .01), row(2, .06), row(3, .4, 24)])
        for key in ("session", "split", "animal", "task"):
            altered = frame.iloc[:2].copy()
            altered.loc[1, key] = 1 if key == "split" else "other"
            self.assertTrue(match(altered).empty, key)
        contaminated = frame.assign(total=[800, 10, 800], spikes=[200, 0, 200],
                                    ms96=[2., -1000., 2.], early_p=.03)
        pd.testing.assert_frame_equal(match(frame), match(contaminated))

    def test_early_uses_only_early_spike_features(self):
        frame = pd.DataFrame([row(1, .4, early_p=.01), row(2, .01, early_p=.3)])
        expected = match(frame, early=True)
        self.assertEqual(expected.high.tolist(), [0])
        self.assertEqual(match(frame).high.tolist(), [1])
        changed = frame.assign(p=.99, train=0, span=0., active=1, late_spikes=20)
        pd.testing.assert_frame_equal(match(changed, early=True), expected)
        self.assertTrue(match(frame, early=True, excursion=21.).empty)
        frame.loc[1, "early_active"] = 5
        self.assertTrue(match(frame, early=True).empty)

    def test_invalid_input(self):
        frame = pd.DataFrame([row(1, .01), row(2, .2)])
        with self.assertRaises(ValueError):
            match(frame, scale=0.)
        with self.assertRaises(ValueError):
            match(frame.set_axis([3, 3]))
        with self.assertRaises(ValueError):
            match(frame.assign(event=1))
        self.assertEqual(match(frame.iloc[:0]).columns.tolist(), ["high", "control", "distance"])
