"""Tests with MATLAB fixtures matching the public Kleinman and Foster archive."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.io import savemat

from scripts.replicate_kleinman import read_session, sessions


class KleinmanTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "Experiment_1" / "Con_1" / "20210524_run1"
        self.path.mkdir(parents=True)
        self.meta = {
            "position": [1., 2., 3., 4., 5., 6.],
            "velocity": [[10., 0.], [10.03, -9.], [10.06, 2.], [10.06, 5100.], [10.09, 0.]],
            "drug": 1, "novel": 0,
        }
        self.write("session_info", self.meta)
        self.write("spike_data", [[10.049, 2, 6], [10.001, 2, 6], [10.048, 2, 9], [10.023, 1, 6]])
        self.write("ripple_events", [[10.01, 10.07, 10.04, 2.]])

    def write(self, name, value):
        savemat(self.path / f"{name}.mat", {name: value})

    def test_recording_and_ids(self):
        self.write("sdes", [[10.05, 10.09, 10.07, 2.], [10., 10.03, 10.02, 1.]])
        s = read_session(self.path)
        self.assertEqual(s["info"]["medication"], "CNO")
        self.assertEqual(s["info"]["novelty"], "familiar")
        self.assertEqual(s["info"]["n_units"], 3)
        self.assertEqual(s["info"]["n_tetrodes"], 2)
        self.assertEqual(s["info"]["n_clusters"], 2)
        np.testing.assert_array_equal(s["spikes"][1], [10.001, 10.049])
        np.testing.assert_array_equal(s["spikes"][2], [10.048])
        np.testing.assert_array_equal(s["ripples"], [[10.01, 10.07]])
        np.testing.assert_array_equal(s["sdes"], [[10., 10.03], [10.05, 10.09]])
        np.testing.assert_array_equal(s["xy"], [[1.], [2.], [4.], [5.]])
        np.testing.assert_array_equal(s["valid"], [True, True, False, True])
        np.testing.assert_array_equal(s["speed"], [0., 9., 5100., 0.])
        self.assertTrue((np.diff(s["time"]) > 0.).all())

    def test_small_terminal_camera_reversal(self):
        self.meta["velocity"] = [[10., 0.], [10.03, 1.], [10.06, 0.], [10.057, 0.], [10.09, 0.]]
        self.write("session_info", self.meta)
        s = read_session(self.path)
        np.testing.assert_array_equal(s["time"], [10., 10.03, 10.06, 10.09])
        self.assertEqual(s["info"]["stationary_backsteps"], 1)
        self.meta["velocity"][3][1] = 5.
        self.write("session_info", self.meta)
        with self.assertRaisesRegex(ValueError, "clock"):
            read_session(self.path)

    def test_only_complete_experiment_one(self):
        for experiment in ("Experiment_1", "Experiment_2"):
            other = self.root / experiment / "Con_1" / "20210525_run1"
            other.mkdir(parents=True)
            for f in self.path.glob("*.mat"):
                if experiment == "Experiment_2" or f.stem != "spike_data":
                    (other / f.name).touch()
        self.assertEqual(sessions(self.root, "Con_1"), [self.path])
        self.assertEqual(read_session(self.path)["sdes"].shape, (0, 2))

    def test_malformed_intervals_and_tracking(self):
        self.write("ripple_events", [[10.07, 10.01, 10.04, 2.]])
        with self.assertRaisesRegex(ValueError, "bounds"):
            read_session(self.path)
        self.write("session_info", {**self.meta, "position": [1., 2.]})
        with self.assertRaisesRegex(ValueError, "incompatible"):
            read_session(self.path)
