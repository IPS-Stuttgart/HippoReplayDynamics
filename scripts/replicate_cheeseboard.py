"""Read the DANDI 001880 Huszár et al. cheeseboard recordings.

The camera does not see the holding box. Use only tracked onMaze visits
for the arena centre, and preserve the native ripple boundaries within them.
Dataset DOI 10.48324/dandi.001880/0.261007.1849. See also the dataset guide
at https://edeno.github.io/neurospatial/datasets/huszar_2026/.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d


def _intervals(group):
    pairs = np.column_stack([np.asarray(group[key][:], dtype=float).ravel() for key in ("start_time", "stop_time")])
    if not np.isfinite(pairs).all() or (pairs[:, 1] < pairs[:, 0]).any():
        raise ValueError("Invalid event intervals")
    pairs = pairs[pairs[:, 1] > pairs[:, 0]]
    return pairs[np.argsort(pairs[:, 0], kind="stable")]


def _contained(visits, starts, stops=None):
    """Contain each point or whole event in one visit, including start and excluding stop."""
    if len(visits) == 0:
        return np.zeros(len(starts), dtype=bool)
    idx = np.searchsorted(visits[:, 0], starts, side="right") - 1
    end = np.maximum.accumulate(visits[:, 1])[idx]
    return (idx >= 0) & ((starts < end) if stops is None else (stops <= end))


def _label(v):
    return (v.decode("utf8") if isinstance(v, bytes) else str(v)).strip().lower()


def _data(series):
    raw = series["data"]
    scale = float(raw.attrs.get("conversion", 1))
    offset = float(raw.attrs.get("offset", 0))
    return np.asarray(raw[:], dtype=float) * scale + offset, _label(raw.attrs["unit"])


def _speed(position, t, xy, valid, visits):
    """Read the stored scalar speed, or reconstruct speed within contiguous visits."""
    if "VelocitySeries" in position:
        series = position["VelocitySeries"]
        v, unit = _data(series)
        clock = np.asarray(series["timestamps"][:], dtype=float).ravel()
        if unit == "cm/s" and v.shape == (len(t), 3) and np.array_equal(t, clock):
            usable = np.isfinite(v[:, 2]) & (v[:, 2] >= 0)
            if (v[valid & usable, 2] > 0).any():
                return np.where(usable, v[:, 2], 0.), valid & usable, "VelocitySeries"
    # Never differentiate across home-cage periods, gaps or invalid fixes.
    active = np.flatnonzero(valid)
    which = np.searchsorted(visits[:, 0], t[active], side="right")
    cut = (np.diff(active) != 1) | (np.diff(t[active]) > .10) | (np.diff(which) != 0)
    speed = np.zeros(len(t))
    for segment in np.split(active, np.flatnonzero(cut)+1):
        if len(segment) > 1:
            smooth = gaussian_filter1d(xy[segment], sigma=1.5, axis=0, mode="nearest")
            speed[segment] = np.linalg.norm(np.gradient(smooth, t[segment], axis=0), axis=1)
    return speed, valid, "smoothed_position"


def _units(table, region):
    labels = [_label(x) for x in table["location"][:].ravel()]
    types = [_label(x) for x in table["cell_type"][:].ravel()]
    stop = np.asarray(table["spike_times_index"][:], dtype=np.int64).ravel()
    points = np.asarray(table["spike_times"][:], dtype=float).ravel()
    start = np.r_[0, stop[:-1]]
    if not len(stop) or len(labels) != len(stop) or len(types) != len(stop):
        raise ValueError("Misaligned unit labels")
    if stop[-1] != len(points) or (stop < start).any() or not np.isfinite(points).all():
        raise ValueError("Invalid spike trains")
    pyramidal = {"pyramidal cell", "pyramidal", "pyr", "pyramidal neuron"}
    picked = [i for i, label in enumerate(labels) if label == region.lower() and types[i] in pyramidal]
    if not any(x in pyramidal for x in types):
        raise ValueError(f"No recognized pyramidal cell types in {sorted(set(types))}")
    spikes = [np.sort(points[start[i]:stop[i]]) for i in picked]
    return spikes, len(labels), labels.count(region.lower())


def _read(nwb, region):
    b = nwb["processing/behavior"]
    position = b["SubjectPosition"]
    series = position["PositionSeries"]
    t = np.asarray(series["timestamps"][:], dtype=float).ravel()
    xy, unit = _data(series)
    if unit != "cm" or xy.shape != (len(t), 2):
        raise ValueError("Expected two-dimensional position in cm")
    if len(t) < 2 or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError("Invalid tracking timestamps")
    visits = _intervals(b["onMaze"])
    inside = _contained(visits, t)
    valid = inside & np.isfinite(xy).all(axis=1)
    if valid.sum() < 2:
        raise ValueError("Missing on-maze tracking")
    lo, hi = np.percentile(xy[valid], [.5, 99.5], axis=0)
    center = (lo + hi)/2
    xy = xy - center
    speed, valid, source = _speed(position, t, xy, valid, visits)
    ripples = _intervals(nwb["processing/ecephys/Ripples"])
    subset = ripples[_contained(visits, ripples[:, 0], ripples[:, 1])]
    trains, total, local = _units(nwb["units"], region)
    info = {
        "region": region, "n_units": total, "region_units": local, "region_pyramidal": len(trains),
        "native_ripples": len(ripples), "on_maze_ripples": len(subset), "maze_visits": len(visits),
        "tracking_hz": float(1/np.median(np.diff(t))), "speed_source": source,
        "on_maze_samples": int(inside.sum()), "valid_samples": int(valid.sum()),
        "maze_cx_cm": float(center[0]), "maze_cy_cm": float(center[1]),
        "span_x_cm": float(hi[0]-lo[0]), "span_y_cm": float(hi[1]-lo[1]),
        "outside_disc": int((np.linalg.norm(xy[valid], axis=1) > 45).sum()),
    }
    return {"time": t, "xy": xy, "valid": valid, "speed": speed, "spikes": trains,
            "ripples": subset, "info": info}


def read_session(path, region="CA1"):
    """Load one recording. Time is in seconds, position in cm, speed in cm/s.

    The returned valid mask excludes off-maze frames. The caller applies
    running criteria and any spatial or duration filters. The returned spike
    trains retain all timestamps on the original clock.
    """
    import h5py

    if region not in ("CA1", "CA3"):
        raise ValueError("Expected CA1 or CA3")
    with h5py.File(path, "r") as nwb:
        return _read(nwb, region)
