"""Native hc11 loader invariants independent of real downloads."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from scipy.io import savemat

from scripts import switch_hc11 as hc


def test_native_bin_edges_and_phase():
    intervals = np.array([[0, 2], [2, 2.007], [3, 3.018], [4, 4.5], [6, 6.1]])
    trains = [np.array([3., 3.004, 3.016, 3.017]), np.array([])]
    rows = hc._events(trains, intervals, [[2., 5.]], [[0., 4.25], [5., 8.]], 40, 321)
    assert [i for i, _ in rows] == [2]
    np.testing.assert_array_equal(rows[0][1], [[1, 0], [1, 0], [0, 0], [0, 0]])


def test_native_strata_include_silent_events():
    times = np.arange(20)[:, None] + [0., 0.025]
    rows = hc._events([np.array([])], times, [0, 20], [0, 20], 4, 10)
    assert [i // 5 for i, _ in rows] == [0, 1, 2, 3]
    assert all(x.shape == (6, 1) and x.sum() == 0 for _, x in rows)


def test_native_session_map_and_circular_geometry():
    with TemporaryDirectory() as root:
        directory = Path(root) / "Rat" / "Session"
        directory.mkdir(parents=True)
        t = np.arange(1000) / 20
        x = (np.arange(1000) % 101) / 100
        position = {
            "timestamps": t,
            "position": {"lin": x},
            "Epochs": {"MazeEpoch": [0, 50], "POSTEpoch": [50, 60]},
            "behaviorinfo": {"MazeType": "Circular"},
        }
        trains = np.empty(6, dtype=object)
        for i in range(len(trains)):
            trains[i] = np.r_[t[np.abs(x - 0.15 * i) < 0.05], 52.1]
        spikes = {"times": trains, "region": np.array(["CA1"] * 5 + ["CA3"], dtype=object)}
        savemat(directory / "Session.position.behavior.mat", {"position": position})
        savemat(directory / "Session.spikes.cellinfo.mat", {"spikes": spikes})
        savemat(directory / "Session.SleepState.states.mat", {"SleepState": {"ints": {"NREMstate": [51, 56]}}})
        (directory / "Session.ripplesNREM.event.mat").touch()
        session, = hc.sessions(root)
        assert session == "Rat/Session" and hc.period(root, session) == 100.0
        with patch.object(hc, "_ripples", return_value=np.array([[52., 52.12]])):
            centers, rates, events = hc.load(root, session)
        assert centers.shape == (25, 1)
        assert rates.shape == (5, 25) and np.all(rates > 0)
        assert events[0][1].shape == (30, 5) and events[0][1].sum() == 5
