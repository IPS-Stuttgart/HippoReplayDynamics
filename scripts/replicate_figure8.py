"""Huszár et al. (2022), DANDI 000552 v0.230630.2304, curated NWB files.

Use camera coordinates on the first tracked figure-eight recording. The
linearized coordinate aliases the two arms. We read native events without
using spike strength to select windows. These NWB files lack cell-type labels,
so all sorted units from the CA1 recordings are returned for map-based QC.

Schema reference: https://edeno.github.io/neurospatial/datasets/huszar_2022/
Data: https://doi.org/10.48324/dandi.000552/0.230630.2304
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d


def _text(value):
    return value.decode() if isinstance(value, bytes) else str(value)


def _first_maze(time, description):
    """Find the first named alternation recording, bounded by camera samples."""
    if time.size < 3 or not np.isfinite(time).all() or not (np.diff(time) > 0).all():
        raise ValueError("expected strictly increasing camera timestamps")
    cuts = np.r_[0, np.flatnonzero(np.diff(time) > 60.) + 1, len(time)]
    parts = [s.strip().lower() for s in _text(description).split(":")[-1].split(",")]
    if all(len(s) == 1 for s in parts):
        parts = ["".join(parts)]
    if "alternation" in parts and len(parts) == len(cuts)-1:
        first = parts.index("alternation")
    elif "linear" in "".join(parts) and "alternation" not in "".join(parts):
        raise ValueError("linear recording without a figure-eight maze")
    else:
        # Empty or free-form descriptions in this figure-eight series.
        first = 0
    return slice(cuts[first], cuts[first+1]), len(cuts)-1, first


def _track(time, xy):
    """Mask camera dropouts before smoothing, never across a broken segment."""
    if len(time) < 3 or xy.shape != (len(time), 2):
        raise ValueError("expected camera x,y per frame")
    dt = np.diff(time)
    change = np.diff(xy, axis=0)
    edges = np.r_[0, np.flatnonzero((change != 0.).any(axis=1)) + 1, len(time)]
    lengths = np.diff(edges)
    held = np.repeat(lengths >= 11, lengths)
    broken = (dt > .1) | (np.linalg.norm(change, axis=1) > 300.*dt)
    valid = np.isfinite(xy).all(axis=1) & ~held
    valid[:-1] &= ~broken
    valid[1:] &= ~broken
    speed = np.zeros(len(time))
    boundaries = np.flatnonzero(np.diff(valid.astype(int), prepend=0, append=0))
    for start, stop in boundaries.reshape(-1, 2):
        if stop-start < 3:
            valid[start:stop] = False
            continue
        t = time[start:stop]
        # 100 ms position smoothing SD, physical speed using actual timestamps.
        smoothed = gaussian_filter1d(xy[start:stop], .100/np.median(np.diff(t)), axis=0, mode="nearest")
        speed[start:stop] = np.linalg.norm(np.gradient(smoothed, t, axis=0), axis=1)
    if not valid.any():
        raise ValueError("no usable maze tracking")
    center = (xy[valid].min(axis=0) + xy[valid].max(axis=0)) / 2
    return xy-center, speed, valid, int(held.sum())


def _times(table):
    return np.column_stack([np.asarray(table[key][:], dtype=float).ravel() for key in ("start_time", "stop_time")])


def _events(ripples, sleep, start, stop):
    events = _times(ripples)
    states = _times(sleep)
    awake = np.array([_text(v).strip().lower() == "awake" for v in np.asarray(sleep["label"][:]).ravel()])
    bouts = states[awake & (states[:, 0] < states[:, 1])]
    if len(bouts) == 0:
        raise ValueError("no awake state labels")
    maze = (events[:, 0] >= start) & (events[:, 1] <= stop) & (events[:, 1] > events[:, 0])
    candidates = events[maze]
    keep = np.zeros(len(candidates), dtype=bool)
    for lo, hi in bouts:
        if hi > start and lo < stop:
            keep |= (candidates[:, 0] >= lo) & (candidates[:, 1] <= hi)
    return np.unique(candidates[keep], axis=0), len(events), len(candidates)


def _trains(units):
    ends = np.asarray(units["spike_times_index"][:], dtype=np.int64).ravel()
    spikes = np.asarray(units["spike_times"][:], dtype=float).ravel()
    if not len(ends) or ends[0] < 0 or ends[-1] != len(spikes) or np.any(np.diff(ends) < 0):
        raise ValueError("invalid ragged spike index")
    if not np.isfinite(spikes).all():
        raise ValueError("nonfinite spike time")
    return [np.sort(row) for row in np.split(spikes, ends[:-1])]


def _read(nwb):
    behavior = nwb["processing/behavior"]
    camera = behavior["SubjectPosition/SpatialSeries"]
    data = camera["data"]
    if _text(data.attrs["unit"]).strip().lower() != "cm":
        raise ValueError("expected camera positions in cm")
    times = np.asarray(camera["timestamps"][:], dtype=float).ravel()
    take, n_maze, which = _first_maze(times, behavior.attrs.get("description", ""))
    time = times[take]
    xy = np.asarray(data[take], dtype=float) * float(data.attrs.get("conversion", 1.)) + float(data.attrs.get("offset", 0.))
    xy, speed, valid, n_held = _track(time, xy)
    ripples, n_total, n_on_maze = _events(nwb["processing/ecephys/Ripples"], behavior["SleepStates"], time[0], time[-1])
    spikes = _trains(nwb["units"])
    span = np.ptp(xy[valid], axis=0)
    info = {
        "maze_recordings": n_maze, "selected_recording": which+1, "maze_start_s": float(time[0]),
        "maze_stop_s": float(time[-1]), "tracking_hz": float(1./np.median(np.diff(time))),
        "span_x_cm": float(span[0]), "span_y_cm": float(span[1]), "held_frames": n_held,
        "on_maze_samples": len(time), "valid_samples": int(valid.sum()), "n_units": len(spikes),
        "region": "CA1", "region_units": len(spikes), "speed_source": "smoothed_position",
        "cell_type_labels": False, "native_ripples": n_total, "on_maze_ripples": n_on_maze,
        "awake_tracked_ripples": len(ripples),
    }
    return {"time": time, "xy": xy, "speed": speed, "spikes": spikes, "valid": valid,
            "ripples": ripples, "info": info}


def read_session(path):
    """Load one behavior+ecephys NWB. Coordinates are cm, timestamps are seconds."""
    import h5py

    with h5py.File(path, "r") as nwb:
        return _read(nwb)
