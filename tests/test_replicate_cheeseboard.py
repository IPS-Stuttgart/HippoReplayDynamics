"""Native ripple and sorted unit checks for DANDI 001880."""

import importlib.util
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scripts.replicate_cheeseboard import _contained, _read, read_session


class _Dataset:
    def __init__(self, values, unit):
        self.values = np.array(values)
        self.attrs = {"unit": unit}

    def __getitem__(self, key):
        return self.values[key]


def _fixture():
    t = np.arange(10)/10
    series = {
        "PositionSeries": {"timestamps": t, "data": _Dataset(
            [[901., 202.], [1., 2.], [2., 2.], [3., 2.], [30., 60.],
             [np.nan, np.nan], [7., 8.], [8., 8.], [9., 8.], [901., 202.]], b"cm")},
        "VelocitySeries": {"timestamps": t, "data": _Dataset(np.column_stack([t, t, t*10]), "cm/s")},
    }
    return {
        "processing/behavior": {
            "SubjectPosition": series,
            "onMaze": {"start_time": np.array([.6, .1]), "stop_time": np.array([.9, .4])},
        },
        "processing/ecephys/Ripples": {
            "start_time": np.array([.6, .07, .1, .38, .45, .83, .9, .2]),
            "stop_time": np.array([.7, .12, .4, .62, .55, .91, .95, .24]),
        },
        "units": {
            "location": np.array([b"CA1", b"CA1", b"CA3", b"CA1"]),
            "cell_type": np.array([b"Pyramidal Cell", b"Narrow Interneuron", b"Pyramidal Cell", b"Pyramidal Cell"]),
            "spike_times_index": np.array([2, 3, 4, 4], dtype=np.uint32),
            "spike_times": np.array([.3, .1, .42, .55]),
        },
    }


class CheeseboardTests(unittest.TestCase):
    def test_native_intervals_and_spikes(self):
        obj = _fixture()
        result = _read(obj, "CA1")
        self.assertEqual(result["info"]["native_ripples"], 8)
        self.assertEqual(result["info"]["region_units"], 3)
        self.assertEqual(result["info"]["speed_source"], "VelocitySeries")
        np.testing.assert_array_equal(np.flatnonzero(result["valid"]), [1, 2, 3, 6, 7, 8])
        np.testing.assert_allclose(result["xy"][1], [-4., -3.])
        np.testing.assert_allclose(result["speed"], np.arange(10))
        np.testing.assert_allclose(result["ripples"], [[.1, .4], [.2, .24], [.6, .7]])
        self.assertEqual(len(result["spikes"]), 2)
        np.testing.assert_allclose(result["spikes"][0], [.1, .3])
        self.assertEqual(result["spikes"][1].size, 0)
        other = _read(obj, "CA3")
        np.testing.assert_allclose(other["spikes"][0], [.55])

    def test_missing_velocity_and_malformed_data(self):
        obj = _fixture()
        position = obj["processing/behavior"]["SubjectPosition"]
        del position["VelocitySeries"]
        result = _read(obj, "CA1")
        self.assertEqual(result["info"]["speed_source"], "smoothed_position")
        self.assertTrue(np.isfinite(result["speed"]).all())
        self.assertTrue((result["speed"] >= 0).all())
        obj["units"]["spike_times_index"][2] = 2
        with self.assertRaisesRegex(ValueError, "spike trains"):
            _read(obj, "CA1")
        position["PositionSeries"]["data"].attrs["unit"] = "pixels"
        with self.assertRaisesRegex(ValueError, "cm"):
            _read(obj, "CA1")

    def test_interval_containment_with_overlaps(self):
        intervals = np.array([[.1, 1.], [.2, .3], [.8, 1.2]])
        keep = _contained(intervals, np.array([0., .3, .3, .8]), np.array([.25, 1., 1.1, 1.2]))
        np.testing.assert_array_equal(keep, [False, True, False, True])

    @unittest.skipUnless(importlib.util.find_spec("h5py"), "requires h5py")
    def test_hdf5_interface(self):
        import h5py

        def write(group, entries):
            for name, value in entries.items():
                if isinstance(value, dict):
                    write(group.create_group(name), value)
                elif isinstance(value, _Dataset):
                    group.create_dataset(name, data=value.values).attrs.update(value.attrs)
                else:
                    group[name] = value

        with TemporaryDirectory() as temp:
            p = Path(temp)/"example.nwb"
            with h5py.File(p, "w") as f:
                write(f, _fixture())
            session = read_session(p)
            np.testing.assert_allclose(session["spikes"][0], [.1, .3])
            self.assertEqual(session["info"]["on_maze_ripples"], 3)
