"""Synthetic NWB structures for the figure-eight replication."""
import unittest
from typing import ClassVar

import numpy as np

from scripts.replicate_figure8 import _first_maze, _read, _track, _trains


class _Behavior(dict):
    attrs: ClassVar[dict] = {"description": "Recordings: alternation, linearMaze"}


class _Coordinates(np.ndarray):
    attrs: ClassVar[dict] = {"unit": b"cm", "conversion": 0.5, "offset": 1.}


def _fixture():
    t = np.arange(150)/30
    pos = np.stack([20*t, 10*t], axis=-1)
    second = pos+1000.
    camera = {"data": np.vstack([pos, second]).view(_Coordinates), "timestamps": np.r_[t, t+1000.]}
    sleep = {
        "start_time": np.array([0., 2., 2.5, 3., 900.]),
        "stop_time": np.array([2., 2.5, 2.5, 10., 1100.]),
        "label": np.array([b"Awake", b"Non-REM", b"Awake", b"Awake", b"Awake"]),
    }
    events = np.array([[3.1, 3.16], [1.98, 2.02], [2.1, 2.14], [4.95, 5.02],
                       [1., 1.05], [1., 1.05], [1001., 1001.2], [0.5, 0.49]])
    return {
        "processing/behavior": _Behavior({"SubjectPosition/SpatialSeries": camera, "SleepStates": sleep}),
        "processing/ecephys/Ripples": {"start_time": events[:, 0], "stop_time": events[:, 1]},
        "units": {"spike_times_index": np.array([2, 2, 3]), "spike_times": np.array([1., .2, 1005.])},
    }


class TestFigureEight(unittest.TestCase):
    def test_containment_clock_and_units(self):
        d = _read(_fixture())
        self.assertEqual(len(d["time"]), 150)
        self.assertFalse(d["info"]["cell_type_labels"])
        self.assertEqual(d["info"]["maze_recordings"], 2)
        self.assertTrue(d["valid"].all())
        np.testing.assert_allclose(d["xy"].mean(axis=0), 0., atol=1e-10)
        np.testing.assert_allclose(d["speed"][20:-20], np.hypot(10., 5.), atol=1e-8)
        np.testing.assert_allclose(d["ripples"], [[1., 1.05], [3.1, 3.16]])
        np.testing.assert_allclose(d["spikes"][0], [.2, 1.])
        self.assertEqual(len(d["spikes"][1]), 0)
        np.testing.assert_allclose(d["spikes"][2], [1005.])

    def test_artifacts_do_not_create_running_samples(self):
        t = np.arange(200)/30
        t[180:] += 1
        pos = np.stack([np.arange(200)/3, np.zeros(200)], axis=1)
        pos[10:21] = pos[10]
        pos[40] = np.nan
        pos[120] += 1000.
        _, speed, valid, n_held = _track(t, pos)
        self.assertEqual(n_held, 11)
        self.assertFalse(valid[10:21].any())
        self.assertFalse(valid[[40, 119, 120, 121, 179, 180]].any())
        self.assertEqual(speed[~valid].sum(), 0.)
        self.assertTrue(np.isfinite(speed).all())
        self.assertTrue((speed <= 10.001).all())

    def test_clock_and_session_guards(self):
        t = np.r_[np.arange(4), np.arange(4)+600]
        take, n, which = _first_maze(t, b"Recordings: linearMaze, alternation")
        self.assertEqual((n, which), (2, 1))
        np.testing.assert_array_equal(t[take], t[4:])
        self.assertEqual(_first_maze(t[:4], "a, l, t, e, r, n, a, t, i, o, n")[2], 0)
        with self.assertRaises(ValueError):
            _first_maze(np.array([0., 1., 1.]), "alternation")
        with self.assertRaises(ValueError):
            _first_maze(t[:4], "linearMaze")
        with self.assertRaises(ValueError):
            _trains({"spike_times": np.arange(2), "spike_times_index": np.array([2, 1, 2])})
        with self.assertRaises(ValueError):
            _track(t, np.full((8, 2), np.nan))
