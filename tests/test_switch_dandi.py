"""Checks for the independent POST-NREM MUA cohort."""

import numpy as np

from scripts.switch_dandi import _read_nwb, bursts


def test_detector_excludes_outside_post_and_nrem():
    t = np.concatenate([x + np.arange(38) * 0.003 for x in (0.31, 0.68, 1.2, 20.88)])
    found = bursts([t], [[0., 20.]], [[0., 0.5], [1., 30.]])
    # Exclude the non-NREM burst at 0.68 s and the post-boundary burst at 20.88 s.
    assert found.shape == (2, 2)
    assert np.all(found[:, 0] < [0.31, 1.2])
    assert np.all(found[:, 1] > [0.42, 1.31])
    assert np.all((np.diff(found) >= .1) & (np.diff(found) <= .5))


def test_nwb_series_intervals_and_ragged_units(tmp_path):
    import h5py

    with h5py.File(tmp_path / "fixture.nwb", "w") as f:
        series = f.create_group("processing/behavior/position/linearized_position")
        series.create_dataset("data", data=np.linspace(0., 1.6, 20)).attrs["unit"] = "meters"
        series.create_dataset("starting_time", data=5.).attrs["rate"] = 39.0625
        epochs = f.create_group("intervals/epochs")
        epochs["label"] = ["MAZE", "POST"]
        epochs["start_time"] = [5., 6.]
        epochs["stop_time"] = [6., 31.]
        states = f.create_group("processing/behavior/sleep_states")
        states["label"] = ["NREM", "REM"]
        states["start_time"] = [8., 14.]
        states["stop_time"] = [14., 17.]
        units = f.create_group("units")
        units["spike_times_index"] = [2, 3]
        units["spike_times"] = [12., 5.2, 5.5]
        track, post, non_rem, trains = _read_nwb(f, "Achilles_10252013")
    assert track[2].all() and track[3] == 160. and not track[4]
    np.testing.assert_array_equal(post, [[6., 31.]])
    np.testing.assert_array_equal(non_rem, [[8., 14.]])
    np.testing.assert_array_equal(trains[0], [5.2, 12.])
    np.testing.assert_array_equal(trains[1], [5.5])
