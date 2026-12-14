"""Check independent units, paired exports and synchronized randomization."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.independent_summary import DECODERS, LAGS, MODELS, TERMS, holm, lag_tables, orientation_draws, prediction_tables, read, validate


def examples():
    lags, orders, scores = [], [], []
    for animal, raw_values in [("a", [.1, .2]), ("b", [.02, .04, .06, .08])]:
        for event, raw in enumerate(raw_values):
            meta = {"task": "wtrack", "animal": animal, "session": "day1", "event": event,
                    "bins": 40, "units": 12, "states": 8, "splits": 5, "total": 20, "spikes": 6., "empty_splits": 0}
            scores.append({**meta, **dict.fromkeys(MODELS, -6.)})
            for decoder, scale in zip(DECODERS, [1., 2., .5], strict=True):
                orders.append({**meta, "decoder": decoder, **dict.fromkeys(TERMS, raw*scale),
                               **{f"other{lag}": .01*scale for lag in LAGS}})
                for lag in LAGS:
                    lags.append({**meta, "decoder": decoder, "lag_ms": lag, "dot": raw*scale,
                                 "other": .01*scale, "adjusted": (raw-.01)*scale,
                                 "signal_fraction": .75, "occupied_fraction": .8})
    return pd.DataFrame(lags), pd.DataFrame(orders), pd.DataFrame(scores)


class TestIndependentSummary(unittest.TestCase):
    def test_equal_animal_weight_and_primary_family(self):
        lags, orders, scores = examples()
        validate(lags, orders, scores)
        by_animal, summary = lag_tables(lags, orders, "wtrack", draws=127)
        row = summary[(summary.decoder == "heading") & (summary.lag_ms == 32)].iloc[0]
        self.assertAlmostEqual(row.raw, .1)
        self.assertAlmostEqual(row.adjusted, .09)
        self.assertAlmostEqual(row.drop_top_1pct, .06)
        self.assertAlmostEqual(row.min_leave_one_animal_out, .04)
        self.assertEqual((row.animals, row.events, row.positive), (2, 6, 2))
        self.assertEqual(row.animal_sign_p_two_sided, .5)
        self.assertEqual(row.animal_sign_holm4, 1.)
        self.assertEqual(summary.primary.sum(), 4)
        self.assertTrue(summary.loc[~summary.primary, "orientation_holm4"].isna().all())
        self.assertEqual(len(by_animal), 2*3*5)

    def test_shared_randomization_and_holm_family_size(self):
        _, orders, _ = examples()
        n = orientation_draws(orders, [20261214, 35], n=511)
        np.testing.assert_allclose(n[:, 1], 2*n[:, 0])
        np.testing.assert_allclose(n[:, 2], .5*n[:, 0])
        np.testing.assert_array_equal(n, orientation_draws(orders, [20261214, 35], n=511))
        np.testing.assert_allclose(holm([.03, .01, .20, .02]), [.06, .04, .20, .06])
        result = holm([.01, np.nan, np.nan, np.nan])
        self.assertEqual(result[0], .04)
        self.assertTrue(np.isnan(result[1:]).all())

    def test_predictions_pool_spikes_inside_animals(self):
        rows = []
        for animal, spikes, gain in [("a", 1, 3), ("a", 3, 1), ("a", 0, 0), ("b", 100, 2)]:
            base = -20*spikes
            row = {"animal": animal, "task": "wtrack", "session": "day1", "spikes": spikes, **dict.fromkeys(MODELS, base)}
            row["ms96"] = base+gain*spikes*np.log(2.)
            rows.append(row)
        _, summary = prediction_tables(pd.DataFrame(rows))
        target = summary[summary.model == "ms96"].iloc[0]
        self.assertAlmostEqual(target.gain_vs_redraw, 1.75)
        self.assertEqual(target.events, 4)
        self.assertEqual(target.positive_gain, 2)

    def test_rounding_cannot_create_orientation_evidence(self):
        lags, orders, _ = examples()
        animal, summary = lag_tables(lags, orders, "wtrack", draws=127)
        # Separately serialized mean products can differ by one rounding step
        # from the products used to reconstruct the exact same orientation.
        lags[["dot", "adjusted"]] += 1e-15
        perturbed_animal, perturbed_summary = lag_tables(lags, orders, "wtrack", draws=127)
        np.testing.assert_array_equal(animal.orientation_p_one_sided, perturbed_animal.orientation_p_one_sided)
        np.testing.assert_array_equal(summary.orientation_p_one_sided, perturbed_summary.orientation_p_one_sided)
        # No information must give p=1 even if the observed residual is tiny
        # and positive while every reconstructed null product is exactly zero.
        orders[list(TERMS)] = 0.
        orders[[f"other{lag}" for lag in LAGS]] = 0.
        lags["dot"] = 1e-16
        lags["other"] = 0.
        lags["adjusted"] = 1e-16
        animal, summary = lag_tables(lags, orders, "wtrack", draws=127)
        self.assertTrue(animal.loc[animal.lag_ms > 0, "orientation_p_one_sided"].eq(1.).all())
        self.assertTrue(summary.loc[summary.lag_ms > 0, "orientation_p_one_sided"].eq(1.).all())

    def test_input_triplets_and_missing_animals_are_explicit(self):
        lags, orders, scores = examples()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            for label, frame in [("lags", lags), ("orders", orders), ("scores", scores)]:
                frame.to_csv(path/("day_"+label+".csv"), index=False)
            _, report = read(path, animals=["a", "b", "excluded"])
            self.assertEqual(report["animals_without_scores"], ["excluded"])
            self.assertEqual(len(report["input_sha256"]), 3)
            self.assertEqual((report["scored_events"], report["scored_sessions"]), (6, 2))
            (path/"day_orders.csv").rename(path/"unpaired_orders.csv")
            with self.assertRaises(ValueError):
                read(path)
        with self.assertRaises(ValueError):
            validate(lags.iloc[1:], orders, scores)
        broken = orders.copy()
        broken.loc[0, "w01"] += .1
        with self.assertRaises(AssertionError):
            validate(lags, broken, scores)
        with self.assertRaises(ValueError):
            validate(lags, orders, scores, animals=["a"])


if __name__ == "__main__":
    unittest.main()
