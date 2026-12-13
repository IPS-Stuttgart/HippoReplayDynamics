"""Linear-track adapter for Kleinman and Foster (eLife 2025, 10.7554/eLife.99678).

The public release is 10.6084/m9.figshare.28544036. The analysis uses the
corresponding mattrkleinman/KleinmanFoster_2025_eLife GitHub tree at
f06c9b06ed51210ba25ab5a81b4787f595fa2ce6. Experiment 2 has no spike files
and reuses subjects from Experiment 1. Keep catalogued LFP ripples separate
from the population spike density events used for replay in the paper.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.io import loadmat

REQUIRED = ("session_info.mat", "spike_data.mat", "ripple_events.mat")


def sessions(root, animal):
    """Return only Experiment 1 directories with tracking, single units and SWRs."""
    base = Path(root) / "Experiment_1" / animal
    return sorted(path for path in base.glob("*") if all((path / name).is_file() for name in REQUIRED))


def _read(path, name):
    data = loadmat(path / f"{name}.mat", simplify_cells=True)
    if name not in data:
        raise ValueError(f"{path}: missing MATLAB variable {name}")
    return data[name]


def _table(path, name, ncols):
    table = np.asarray(_read(path, name), dtype=float)
    if table.size == 0:
        return np.empty((0, ncols))
    table = np.atleast_2d(table)
    if table.ndim != 2 or table.shape[1] != ncols:
        raise ValueError(f"{path}: expected {ncols} columns in {name}")
    return table


def _events(path, name):
    table = _table(path, name, 4)
    intervals = table[:, :2]
    if not np.isfinite(intervals).all() or np.any(intervals[:, 0] >= intervals[:, 1]):
        raise ValueError(f"{path}: invalid event bounds in {name}")
    return intervals[np.argsort(intervals[:, 0], kind="stable")]


def _spike_trains(table):
    """Use (cluster, tetrode) keys so a local cluster ID cannot merge two units."""
    if not np.isfinite(table).all() or np.any(table[:, 1:] != np.floor(table[:, 1:])):
        raise ValueError("Nonfinite spike entry or noninteger unit identifier")
    pairs, membership = np.unique(table[:, 1:], axis=0, return_inverse=True)
    membership = membership.reshape(-1)
    order = np.lexsort((table[:, 0], membership))
    stops = np.bincount(membership).cumsum()
    trains = np.split(table[order, 0], stops[:-1]) if len(stops) else []
    return trains, pairs


def read_session(path):
    """Load recorded times in seconds, linear position in cm and speed in cm/s.

    Align position and velocity by their shared MATLAB sample indices. The
    archived position often has a final point without a corresponding time.
    Some camera timestamps differ by only microseconds, with implausible
    speeds exceeding 100,000 cm/s. Mask speeds above 200 cm/s and unusable
    tracking samples. Keep event boundaries and all spike times unchanged.
    """
    path = Path(path)
    metadata = _read(path, "session_info")
    x = np.asarray(metadata["position"], dtype=float).reshape(-1)
    velocity = np.asarray(metadata["velocity"], dtype=float)
    if velocity.ndim != 2 or velocity.shape[1] != 2 or len(velocity) < 2 or len(x)-len(velocity) not in (0, 1):
        raise ValueError(f"{path}: incompatible position and velocity lengths")
    t = velocity[:, 0]
    speed = np.abs(velocity[:, 1])
    x = x[:len(t)]
    # Two Exp_1 files have one 2.933 ms backstep in the last four stationary
    # frames. Drop that sample only. Neither the spike nor event clock changes.
    backwards = np.flatnonzero(np.diff(t) < 0)+1
    if backwards.size == 1:
        j = int(backwards[0])
        if j >= len(t)-4 and t[j-1]-t[j] < .004 and (speed[j-1:j+1] == 0).all():
            t, x, speed = (np.delete(v, j) for v in (t, x, speed))
    if not np.isfinite(t).all() or (np.diff(t) < 0).any():
        raise ValueError(f"{path}: invalid tracking clock")
    # Keep the final sample at a duplicated camera timestamp, ensuring that
    # downstream time weights never treat a zero-duration frame as an interval.
    keep = np.r_[np.diff(t) > 0, True]
    t, x, speed = t[keep], x[keep], speed[keep]
    valid = np.isfinite(x) & np.isfinite(speed) & (speed <= 200.)
    trains, pairs = _spike_trains(_table(path, "spike_data", 3))
    drug, novel = metadata["drug"], metadata["novel"]
    if drug not in (0, 1) or novel not in (0, 1):
        raise ValueError(f"{path}: unknown drug or novelty code")
    info = {
        "group": path.parent.name.split("_")[0],
        "drug": int(drug),
        "novel": int(novel),
        "medication": ("saline", "CNO")[int(drug)],
        "novelty": ("familiar", "novel")[int(novel)],
        "n_units": len(trains),
        "n_clusters": len(np.unique(pairs[:, 0])),
        "n_tetrodes": len(np.unique(pairs[:, 1])),
        "n_bad_tracking": int((~valid).sum()),
        "stationary_backsteps": int(backwards.size),
        "n_duplicate_frames": int((~keep).sum()),
    }
    return {
        "time": t, "xy": x[:, None], "speed": speed, "valid": valid,
        "spikes": trains, "ripples": _events(path, "ripple_events"),
        "sdes": _events(path, "sdes") if (path / "sdes.mat").is_file() else np.empty((0, 2)),
        "info": info,
    }
