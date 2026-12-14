"""Data-boundary checks for the independent Frank-lab importer."""

import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.io import savemat

from scripts.independent_download import PAPER_BLOB
from scripts.independent_frank import iter_sessions, position, prepare, verify_sources


def cells(*values):
    out = np.empty((1, len(values)), dtype=object)
    for i, value in enumerate(values):
        out[0, i] = value
    return out


def empty():
    return np.empty((0, 0))


def nested_epoch(value):
    return cells(empty(), cells(empty(), value))


class TestFrankImporter(unittest.TestCase):
    def test_exact_smoothed_position_field_aliases(self):
        data = np.array([[0., 11., 21., 0., 9., 10., 20., 0., 3.],
                         [.02, 12., 22., 0., 9., 11., 21., 0., 4.],
                         [.04, np.nan, np.nan, 0., 9., 12., 22., 0., 5.]])
        q = SimpleNamespace(_fieldnames=["data", "fields", "cmperpixel"],
                            data=data, cmperpixel=np.array([[1.14]]))
        q.fields = np.array(["time x y dir vel x-sm y-sm dir-sm vel-sm"])
        original, _ = position(q)
        q.fields = np.array(["time x y dir vel smooth-x smooth-y smooth-dir smooth-v"])
        aliases, meta = position(q)
        for field in ("time", "xy", "speed", "valid"):
            np.testing.assert_array_equal(original[field], aliases[field])
        np.testing.assert_array_equal(aliases["xy"], data[:, 5:7])
        np.testing.assert_array_equal(aliases["speed"], [3., 4., 5.])
        np.testing.assert_array_equal(aliases["valid"], [True, True, False])
        self.assertEqual(meta["source_cmperpixel"], 1.14)
        q.fields = np.array(["time x y dir vel smooth-y smooth-x smooth-dir smooth-v"])
        with self.assertRaisesRegex(ValueError, "Unrecognized smoothed position layout"):
            position(q)

    def test_matlab_indices_metadata_and_coordinate_units(self):
        # The populated unit is day 2, epoch 2, tetrode 3, cluster 2. Empty
        # cells at every level must not shift any of these identities.
        with TemporaryDirectory() as directory:
            root = Path(directory)
            t = np.arange(100., 101., .02)
            data = np.column_stack([t, 10+t*0, 20+t*0, t*0, 7+t*0,
                                    11+t*0, 21+t*0, t*0, 8+t*0])
            data[0, 1:3] = np.nan
            data[0, 5:7] = -999.
            pos = {"data": data, "fields": "time x y dir vel x-sm y-sm dir-sm vel-sm", "cmperpixel": .5}
            cluster = {"data": np.column_stack([np.array([100.1, 100.3]), np.ones(2)])}
            tet3 = cells(empty(), cluster, cluster, cluster)
            tet4 = cells(empty(), cluster, cluster)
            spikes = cells(empty(), empty(), tet3, tet4)
            ci3 = cells(empty(), {"type": "principal", "area": "CA1"},
                        {"type": "principal", "area": "CA3"}, {"type": "interneuron", "area": "CA1"})
            ci4 = cells(empty(), {"type": "principal"}, {"type": "principal", "area": "??"})
            info = cells(empty(), empty(), ci3, ci4)
            tetinfo = cells(empty(), empty(), {"area": "CA1"}, {"area": "CA1"})
            for kind, value in (("pos", pos), ("spikes", spikes), ("task", {"type": "run", "environment": "TrackA"})):
                savemat(root/f"con{kind}02.mat", {kind: nested_epoch(value)})
            savemat(root/"concellinfo.mat", {"cellinfo": nested_epoch(info)})
            savemat(root/"contetinfo.mat", {"tetinfo": nested_epoch(tetinfo)})
            table = pd.DataFrame({"Animal ID": ["con", "con"], "day": [2, 2], "epoch": [2, 2],
                                  "ripple_number": [7, 9], "start_time": ["0 days 00:01:40.100000001", "0 days 00:01:40.500000001"],
                                  "end_time": ["0 days 00:01:40.300000001", "0 days 00:01:40.700000001"],
                                  "is_classified": [False, True], "actual_speed": [0., 1.], "n_unique_spiking": [2, 3]})
            [(d, meta)] = list(iter_sessions(root, "Conley", "con", table))
            self.assertEqual(d["unit_ids"], ["con_02_02_03_02", "con_02_02_04_02"])
            np.testing.assert_array_equal(d["unit_keys"], [[2, 2, 3, 2], [2, 2, 4, 2]])
            np.testing.assert_array_equal(d["event_ids"], [7, 9])
            self.assertAlmostEqual(d["ripples"][0, 0], 100.100000001, places=10)
            np.testing.assert_array_equal(d["xy"][1], [11., 21.])
            self.assertFalse(d["valid"][0])
            self.assertTrue(d["valid"][1:].all())
            self.assertEqual(meta["area_from_tetinfo"], 1)
            self.assertEqual(meta["nonca1"], 2)
            self.assertEqual(meta["environment"], "TrackA")

    def test_central_counts_and_filtered_unit_identity(self):
        t = np.arange(0., 40., .02)
        intervals = np.array([[10., 10.2], [20., 20.403], [30., 30.12]])
        # Six active units and one empty unit. fit must remove the latter
        # without renumbering surviving unit keys. The two retained ripple
        # windows have exact, deliberately known boundary counts.
        run = np.arange(.01, 40., .1)
        special = np.array([10.02, 10.18, 20.12, 20.28])
        trains = [np.sort(np.r_[run, special]) for _ in range(6)]
        trains.insert(2, np.array([]))
        d = {"time": t, "xy": np.column_stack([30+10*np.sin(t), 30+10*np.cos(t)]),
             "speed": np.full(len(t), 10.), "valid": np.ones(len(t), bool),
             "spikes": trains, "unit_ids": [f"unit{i}" for i in range(7)],
             "unit_keys": np.column_stack([np.ones((7, 3), int), np.arange(7)]),
             "ripples": intervals, "event_ids": np.array([4, 8, 11])}
        meta = {"animal": "Conley", "session": "test", "is_wtrack": True, "task_type": "run"}
        with TemporaryDirectory() as directory:
            qc = prepare(d, meta, directory)
            self.assertEqual(qc["status"], "prepared")
            self.assertEqual(qc["prepared_events"], 2)
            with np.load(Path(directory)/"test.npz", allow_pickle=False) as out:
                self.assertEqual(out["counts"].shape, (2, 40, 6))
                self.assertEqual(out["unit_ids"].tolist(), ["unit0", "unit1", "unit3", "unit4", "unit5", "unit6"])
                np.testing.assert_array_equal(out["event_ids"], [4, 8])
                np.testing.assert_array_equal(out["full_event_bins"], [50, 100])
                np.testing.assert_allclose(out["window_starts"], [10.02, 20.12])
                np.testing.assert_allclose(out["window_ends"], [10.18, 20.28])
                # Count against the saved exact boundaries independently.
                for j, (lo, hi) in enumerate(zip(out["window_starts"], out["window_ends"])):
                    expected = ((trains[0] >= lo) & (trains[0] < hi)).sum()
                    np.testing.assert_array_equal(out["counts"][j].sum(axis=0), np.full(6, expected))
            d["ripples"], d["event_ids"] = intervals[:1], np.array([4])
            self.assertEqual(prepare(d, meta, directory)["status"], "insufficient_long_ripples")

    def test_artifact_integrity_and_required_manifests(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            data = root/"conpos01.mat"
            data.write_bytes(b"mock compact MAT payload")
            csv = root/"replay_info_80.csv"
            csv.write_text("mock source\n")
            with self.assertRaises(FileNotFoundError):
                verify_sources(root, "Conley", csv, require_manifest=True)
            record = {"path": data.name, "bytes": data.stat().st_size, "sha256": hashlib.sha256(data.read_bytes()).hexdigest()}
            (root/"source.json").write_text(json.dumps({"animal": "Conley", "checksum": "md5:"+"a"*32,
                                                         "bytes": 1234, "files": [record]}))
            paper = {"bytes": csv.stat().st_size, "sha256": hashlib.sha256(csv.read_bytes()).hexdigest(), "git_blob": PAPER_BLOB}
            (root/"paper-source.json").write_text(json.dumps(paper))
            checks = verify_sources(root, "Conley", csv, require_manifest=True)
            self.assertTrue(checks["archive_manifest_verified"])
            self.assertTrue(checks["paper_manifest_verified"])
            # Same-size mutation defeats length-only checks but not the hash.
            data.write_bytes(b"X"+data.read_bytes()[1:])
            with self.assertRaisesRegex(ValueError, "integrity failure"):
                verify_sources(root, "Conley", csv, require_manifest=True)


if __name__ == "__main__":
    unittest.main()
