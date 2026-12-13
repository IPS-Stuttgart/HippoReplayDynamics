import unittest

import numpy as np

from scripts.heading_memory import memory_score
from scripts.heading_sensitivity import contrast
from scripts.heading_transfer import Heading, inputs
from scripts.persistence_speed import SPEEDS, TIMES_MS, evaluate


class TestSpeedProfile(unittest.TestCase):
    def test_split_means_and_speed_specific_endpoints(self):
        rng = np.random.default_rng(983)
        xy = np.array([[0., 0.], [6., 0.], [6., 6.], [0., 6.]])
        rates = rng.uniform(.01, 10., (11, len(xy)))
        counts = [rng.poisson(.5, (bins, len(rates))) for bins in (16, 7, 11)]
        rows = list(evaluate("Rat1/Open1", xy, rates, list(enumerate(counts))))
        self.assertEqual(len(rows), len(SPEEDS)*len(counts))
        for row in rows:
            event, speed = row["event"], row["speed"]
            a, b, held = inputs(counts[event], rates)
            self.assertEqual(row["spikes"], held.mean())
            self.assertEqual(row["bins"], len(counts[event]))
            h = Heading(xy, speed=speed)
            reference = contrast(h, a, b, memory=True)
            for name in ("redraw", "ms24", "ms48", "ms96", "ms192", "fixed"):
                self.assertAlmostEqual(row[name], reference["signed" if name == "fixed" else name].mean(), places=10)
            data = np.concatenate([a, a+b])
            for ms in TIMES_MS:
                tr, joint = np.split(memory_score(h.k, data, np.exp(-4/ms)), 2)
                self.assertAlmostEqual(row[f"ms{ms}"], (joint-tr).mean(), places=10)
        self.assertEqual(len({row["redraw"] for row in rows if row["event"] == 0}), len(SPEEDS))

    def test_zero_spike_event(self):
        rows = list(evaluate("Rat2/Open1", np.arange(8.)[:, None]*6., np.ones((10, 8)), [(5, np.zeros((7, 10)))]))
        for row in rows:
            for k in ("spikes", "redraw", "fixed", *(f"ms{t}" for t in TIMES_MS)):
                self.assertAlmostEqual(row[k], 0., places=12)
