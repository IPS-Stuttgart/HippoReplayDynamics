"""Native hc-11 Webshare POST/NREM ripples for cross-cell switching tests.

Format and RUN unit criteria follow the repository's native maze pilot
(6a491825). This cohort uses pooled-direction CA1 maps and LFP events
without spike-count selection. It differs from MUA-centered PRE/POST cohorts.
Only complete 4 ms bins are used. The caller must apply circular displacements
when period() returns a length.
"""

from __future__ import annotations

from pathlib import Path
from zlib import crc32

import numpy as np
from scipy.io import loadmat
from scipy.ndimage import gaussian_filter1d

DEFAULT_ROOT = Path("/mnt/lexar4tb/datasets/hc11_grosmark_buzsaki/webshare_processed")
DT = 0.004


def sessions(root) -> list[str]:
    """Return rat/session identifiers with native LFP events and metadata."""
    root = Path(root)
    found = []
    for directory in sorted(root.glob("*/*")):
        if not directory.is_dir():
            continue
        suffixes = ("position.behavior.mat", "spikes.cellinfo.mat", "SleepState.states.mat", "ripplesNREM.event.mat")
        missing = [s for s in suffixes if not (directory / f"{directory.name}.{s}").is_file()]
        name = directory.relative_to(root).as_posix()
        if missing:
            print(f"hc11 skip {name}, missing {', '.join(missing)}")
        else:
            found.append(name)
    if not found:
        print("hc11 no complete native POST/NREM sessions")
    return found


def _mat(directory, suffix, variable):
    path = directory / f"{directory.name}.{suffix}.mat"
    return loadmat(path, squeeze_me=True, struct_as_record=False, variable_names=[variable])[variable]


def _inside(start, end, intervals):
    keep = np.zeros_like(start, dtype=bool)
    for lo, hi, *_ in np.atleast_2d(np.asarray(intervals, float)):
        keep |= (start >= lo) & (end <= hi)
    return keep


def _track(directory):
    pos = _mat(directory, "position.behavior", "position")
    times = np.asarray(pos.timestamps, float).ravel()
    xy = np.asarray(pos.position.lin, float).ravel()
    maze = _inside(times, times, pos.Epochs.MazeEpoch) & np.isfinite(times) & np.isfinite(xy)
    if maze.sum() < 10:
        raise ValueError(f"{directory.name} has too few MAZE samples")
    length = float(np.ptp(xy[maze]))
    if length <= 0:
        raise ValueError("Nonpositive track length")
    scale = 100.0 if length < 20.0 else 1.0
    x = (xy - xy[maze].min()) * scale
    length *= scale
    kind = str(pos.behaviorinfo.MazeType).lower()
    if "circular" in kind:
        x %= length
    elif "linear" not in kind:
        raise ValueError(f"Unsupported hc11 maze {kind}")
    return times, x, maze, length, "circular" in kind, pos.Epochs.POSTEpoch


def period(root, session):
    """Return the track circumference in cm or None for a linear track."""
    _, _, _, length, circular, _ = _track(Path(root) / session)
    return length if circular else None


def _ca1(directory):
    data = _mat(directory, "spikes.cellinfo", "spikes")
    regions = np.asarray(data.region, dtype=object).ravel()
    cells = np.asarray(data.times, dtype=object).ravel()
    trains = []
    for area, values in zip(regions, cells, strict=True):
        if "CA1" in str(area).upper():
            spikes = np.asarray(values, float).ravel()
            trains.append(np.sort(spikes[np.isfinite(spikes)]))
    return trains


def _fit(times, x, maze, length, circular, trains):
    """Use only valid MAZE intervals and assign spikes to half-open frames."""
    dt, dx = np.diff(times), np.diff(x)
    if circular:
        dx = (dx + length / 2) % length - length / 2
    valid = maze[:-1] & maze[1:] & (dt > 0) & (dt <= 0.25) & (np.abs(dx) >= 5.0 * dt)
    if not valid.any():
        raise ValueError("No moving MAZE intervals")
    edges = np.linspace(0, length, max(2, int(np.ceil(length / 4))) + 1)
    intervals = np.stack([times[:-1][valid], times[1:][valid]], axis=-1)
    loc = x[:-1][valid]
    mode = "wrap" if circular else "reflect"
    occ = np.histogram(loc, edges, weights=dt[valid])[0]
    occ = gaussian_filter1d(occ, 1.5, mode=mode)
    prior = occ / occ.sum()
    rates, selected = [], []
    for train in trains:
        counts = np.diff(np.searchsorted(train, intervals), axis=1).ravel()
        if counts.sum() < 20:
            continue
        hist = np.histogram(loc, edges, weights=counts.astype(float))[0]
        smooth = gaussian_filter1d(hist, 1.5, mode=mode)
        rate = np.maximum(smooth / np.maximum(occ, 1e-6), 1e-4)
        ratio = rate / (prior @ rate)
        if rate.max() >= 1.0 and prior @ (ratio * np.log2(ratio)) >= 0.1:
            rates.append(rate)
            selected.append(train)
    if len(rates) < 5:
        raise ValueError(f"Only {len(rates)} CA1 units pass MAZE criteria")
    return ((edges[1:] + edges[:-1]) / 2)[:, None], np.stack(rates), selected


def _ripples(directory):
    import h5py

    with h5py.File(directory / f"{directory.name}.ripplesNREM.event.mat", "r") as data:
        times = np.asarray(data["ripplesNREM"]["times"], float)
    if times.ndim != 2 or 2 not in times.shape:
        raise ValueError("Invalid native ripple intervals")
    return times.T if times.shape[0] == 2 else times


def _events(trains, times, post, nrem, limit, seed):
    start, end = times.T
    eligible = np.isfinite(times).all(axis=1) & (end - start >= 2 * DT - 1e-10)
    eligible &= _inside(start, end, post) & _inside(start, end, nrem)
    ids = np.flatnonzero(eligible)
    if not ids.size or limit < 1:
        raise ValueError("No valid hc11 events selected")
    ids = ids[np.argsort(start[ids], kind="stable")]
    rng = np.random.default_rng(seed)
    chosen = [int(rng.choice(group)) for group in np.array_split(ids, min(limit, len(ids)))]
    events = []
    for i in chosen:
        steps = int(np.floor((end[i] - start[i] + 1e-10) / DT))
        edges = start[i] + DT * np.arange(steps + 1)
        counts = np.column_stack([np.diff(np.searchsorted(train, edges)) for train in trains])
        events.append((i, counts))
    print(f"hc11 selected {len(events)}/{len(ids)} eligible POST/NREM from {len(start)} candidate intervals")
    return events


def load(root, session, limit=40, seed=321):
    """Return bin centers (cm), CA1 rates (Hz), and (native index, count matrix)."""
    directory = Path(root) / session
    times, x, maze, length, circular, post = _track(directory)
    centers, rates, trains = _fit(times, x, maze, length, circular, _ca1(directory))
    nrem = _mat(directory, "SleepState.states", "SleepState").ints.NREMstate
    print(f"hc11 {session} CA1 cells={len(trains)} length={length:.2f} cm circular={circular}")
    events = _events(trains, _ripples(directory), post, nrem, limit, seed + crc32(session.encode()))
    return centers, rates, events
