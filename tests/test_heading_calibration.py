"""Checks for simulated path and cell-identity recovery controls."""

import unittest
from unittest.mock import patch

import numpy as np
from scipy.sparse import csr_matrix

from scripts.heading_calibration import TRUTHS, calibrate, sample_counts, sample_path
from scripts.heading_transfer import Heading
from scripts.switch_validation import splits


class HeadingCalibrationTests(unittest.TestCase):
    def test_path_uses_destination_mode_and_source_column(self):
        h = Heading(np.arange(7)[:, None] * 6.)
        h.prior = np.array([1., 0., 0.])
        h.transition = np.array([[0., 1., 0.]] * 3)
        # Deterministic circular displacements distinguish a transposed kernel
        # and a newly drawn direction on every step.
        plus = csr_matrix(np.roll(np.eye(7), 1, axis=0))
        h.k.drift = (plus, plus.T)
        h.axes = [plus]
        h.other["d120"] = plus
        rng = np.random.default_rng(7)
        for truth in ("d120", "axis", "signed"):
            moves = np.diff(sample_path(h, truth, 40, rng)) % 7
            self.assertIn(moves[0], (1, 6) if truth == "signed" else (1,))
            np.testing.assert_array_equal(moves, moves[0])

    def test_counts_follow_path_and_keep_bin_totals(self):
        rates = np.array([[1., 0.], [0., 8.]])
        c = sample_counts(rates, [1, 0, 1, 0], [5, 3, 0, 1], np.random.default_rng(32))
        np.testing.assert_array_equal(c, [[0, 5], [3, 0], [0, 0], [1, 0]])

    def test_calibration_is_batched_reproducible_and_uses_only_totals(self):
        rng = np.random.default_rng(6)
        h = Heading(np.array([[0., 0.], [6., 0.], [6., 6.]]))
        rates = rng.uniform(0.1, 10., (12, 3))
        c = rng.integers(0, 5, size=(13, 12))
        a, b = next(splits(12))
        with patch.object(h, "predict", wraps=h.predict) as predict:
            rows = calibrate(h, rates, c, 7)
            predict.assert_called_once()
            for ll in predict.call_args.args:
                self.assertEqual(ll.shape, (5, 13, 3))
        self.assertEqual(tuple(r["truth"] for r in rows), TRUTHS)
        for row in rows:
            self.assertEqual(row["spikes"], c[:, b].sum())
            self.assertTrue(all(np.isfinite(row[name]) for name in (*TRUTHS, "whole_dot", "across_dot")))
        for cells in (a, b):
            c[:, cells] = c[:, cells[::-1]]
        self.assertEqual(rows, calibrate(h, rates, c, 7))
        c[:, b] = 0
        for row in calibrate(h, rates, c, 7):
            self.assertEqual(row["spikes"], 0)
            for key in TRUTHS:
                self.assertAlmostEqual(row[key], 0.)
