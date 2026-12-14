"""Independent checks of cell separation, time reversal and score denominators."""

import unittest

import numpy as np

from scripts.heading_memory import memory_score
from scripts.heading_transfer import Heading, inputs
from scripts.independent_direction import DECODERS, SCORES, contrasts, decoded_vectors, evaluate, occupied_bins, products
from scripts.persistence_displacement import lag_scores
from scripts.switch_validation import DT, N_SPLITS, splits
from scripts.trajectory_lag import metrics, windows


class TestIndependentDirection(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(20261214)
        self.xy = np.array([[0., 0.], [6., 0.], [12., 0.], [0., 6.], [6., 6.], [12., 6.]])
        self.rates = rng.uniform(.03, 6., size=(12, len(self.xy)))
        self.counts = rng.poisson(.14, (3, 40, len(self.rates)))
        self.counts[:, :2] = 0
        self.model = Heading(self.xy, wide=False)

    def test_population_and_time_reversal_alignment(self):
        c = self.counts[:2]
        active = occupied_bins(c)
        self.assertEqual(active.shape, (2, 2, N_SPLITS, 40))
        for split, groups in enumerate(splits(len(self.rates))):
            for population, ix in enumerate(groups):
                np.testing.assert_array_equal(active[:, population, split], c[..., ix].sum(axis=-1) > 0)
        forward, support = decoded_vectors(self.model, self.xy, self.rates, c, [inputs(x, self.rates) for x in c])
        flipped = c.reshape(2, 5, 8, -1).copy()
        flipped[:, [1, 3]] = flipped[:, [1, 3], ::-1]
        flipped = flipped.reshape(c.shape)
        backward, again = decoded_vectors(self.model, self.xy, self.rates, flipped, [inputs(x, self.rates) for x in flipped])
        signs = np.array([1., -1., 1., -1., 1.])
        np.testing.assert_array_equal(support, again)
        for name in DECODERS:
            np.testing.assert_allclose(backward[name], forward[name]*signs[None, None, None, :, None], atol=1e-10)

    def test_reference_is_other_events_and_both_population_orders(self):
        # Deliberately unequal vectors distinguish population pairing and lags.
        v = np.arange(3*2*2*5*2, dtype=float).reshape(3, 2, 2, 5, 2)/31
        support = np.ones(v.shape[:-1], dtype=bool)
        terms = products(v)
        expected = list(lag_scores(v))
        for j, result in enumerate(contrasts(v, support)):
            _, raw, other = expected[j]
            np.testing.assert_allclose(result["dot"], raw)
            np.testing.assert_allclose(result["other"], other)
            np.testing.assert_allclose(result["dot"], np.mean([terms[f"w{i}{i+j}"] for i in range(5-j)], axis=0))
            for event in range(len(v)):
                same, control = [], []
                for pop in range(2):
                    for split in range(2):
                        for window in range(5-j):
                            a = v[event, pop, split, window]
                            same.append(a @ v[event, 1-pop, split, window+j])
                            for rival in range(len(v)):
                                if rival != event:
                                    control.append(a @ v[rival, 1-pop, split, window+j])
                self.assertAlmostEqual(result["dot"][event], np.mean(same))
                self.assertAlmostEqual(result["other"][event], np.mean(control))
        for result in contrasts(v[:1], support[:1]):
            self.assertTrue(np.isnan(result["other"]).all())

    def test_matches_frozen_heading_and_conditional_scores(self):
        events = list(zip([10, 4, 17], self.counts, strict=True))
        out = evaluate("new", "rat", "day", self.xy, self.rates, events, batch_size=2)
        self.assertEqual({name: len(x) for name, x in out.items()}, {"lags": 45, "orders": 9, "scores": 3})
        batches = [inputs(c, self.rates) for c in self.counts]
        z = windows(self.model, batches)
        totals = self.counts.reshape(3, 5, 8, -1).sum(axis=(2, 3))
        for ref in metrics(z, self.model.u, totals):
            table = out["lags"]
            table = table[(table.decoder == "heading") & (table.lag_ms == ref["lag_ms"])]
            np.testing.assert_allclose(table["dot"], ref["dot"], atol=1e-11)
            np.testing.assert_allclose(table.other, ref["other"], atol=1e-11)
        for row, (a, b, held), c in zip(out["scores"].to_dict("records"), batches, self.counts, strict=True):
            previous = self.model.predict(a, b)
            self.assertAlmostEqual(row["spikes"], held.mean())
            self.assertEqual(row["total"], c.sum())
            self.assertEqual(row["empty_splits"], (held == 0).sum())
            self.assertAlmostEqual(row["redraw"], previous["redraw"].mean())
            self.assertAlmostEqual(row["fixed"], previous["signed"].mean())
            for ms in (24, 96, 192):
                tr, joint = np.split(memory_score(self.model.k, np.concatenate([a, a+b]), np.exp(-1000*DT/ms)), 2)
                self.assertAlmostEqual(row[f"ms{ms}"], (joint-tr).mean())

    def test_silent_counts_and_uninformative_maps(self):
        empty = np.zeros_like(self.counts[:2])
        out = evaluate("new", "rat", "day", self.xy, self.rates, enumerate(empty))
        np.testing.assert_allclose(out["scores"][list(SCORES)], 0., atol=1e-10)
        np.testing.assert_allclose(out["lags"][["dot", "other", "adjusted", "signal_fraction", "occupied_fraction"]], 0., atol=1e-10)
        uniform = np.ones_like(self.rates)
        out = evaluate("new", "rat", "day", self.xy, uniform, enumerate(self.counts))
        np.testing.assert_allclose(out["lags"][["dot", "other", "adjusted"]], 0., atol=1e-10)
        baseline = out["scores"].redraw.to_numpy()[:, None]
        np.testing.assert_allclose(out["scores"][list(SCORES)].to_numpy()-baseline, 0., atol=1e-10)

    def test_rejects_misaligned_inputs(self):
        good = [(1, self.counts[0])]
        for events in [[], good+good, [(1, self.counts[0, :39])], [(1.2, self.counts[0])], [(1, -self.counts[0])]]:
            with self.assertRaises(ValueError):
                evaluate("new", "rat", "day", self.xy, self.rates, events)
        with self.assertRaises(ValueError):
            evaluate("new", "rat", "day", self.xy, self.rates[:, :-1], good)


if __name__ == "__main__":
    unittest.main()
