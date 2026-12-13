"""External POST-NREM MUA check on DANDI 000044, version 0.261106.0236.

Grosmark & Buzsaki, Science (2016). DOI 10.48324/dandi.000044/0.261106.0236.
Native ripple labels are absent from this NWB release. Detect population
bursts with a disjoint group of units and never label these events ripples.
The experiment uses range reads of public, version-specific asset blobs.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from zlib import crc32

import numpy as np
from scipy.ndimage import gaussian_filter1d

from scripts.switch_hc11 import _events, _fit, _inside
from scripts.switch_validation import SEED, analyze

VERSION = "0.261106.0236"
ASSETS = {
    "Achilles_10252013": ("170bca2e-c8ef-4a96-bb54-38a6e5dc6d8f", 9745823699),
    "Achilles_11012013": ("4062c448-8063-4339-814e-694898316f1e", 10437759803),
    "Buddy_06272013": ("276a351e-f701-4de8-9e53-9c633f70d02d", 5440961437),
    "Cicero_09012014": ("852e3c46-bea6-4d13-a85e-9a40dd8b1232", 9824661232),
    "Cicero_09102014": ("6dd64378-b98b-4195-a8aa-7db2a9b8a817", 10282435393),
    "Cicero_09172014": ("c486c421-333c-47ba-a5a2-0ad8b86d7978", 9467396450),
    "Gatsby_08022013": ("dcc0eb65-288a-461a-a74d-e25b8aee4c60", 8438208059),
    "Gatsby_08282013": ("685eb9d1-c9a2-4edd-a471-9f521586ea13", 9749171111),
}


# Maze geometry in each versioned asset's Session description.
CIRCULAR = {"Achilles_11012013", "Cicero_09102014", "Gatsby_08282013"}


def _intervals(table, wanted):
    labels = table["label"].asstr()[:].ravel()
    rows = np.column_stack((table["start_time"][:], table["stop_time"][:]))
    keep = np.array([s.lower().replace("-", "").replace("_", "").strip() == wanted for s in labels])
    if not keep.any():
        raise ValueError(f"Missing {wanted} in {np.unique(labels)}")
    return rows[keep]


def _read_nwb(nwb, session):
    behavior = nwb["processing/behavior"]
    series = behavior["position/linearized_position"]
    data = series["data"]
    if data.attrs["unit"] not in ("meters", b"meters"):
        raise ValueError("Expected linearized meters")
    x = 100 * (data[:].reshape(-1).astype(float) * float(data.attrs.get("conversion", 1)) + float(data.attrs.get("offset", 0)))
    if "timestamps" in series:
        times = series["timestamps"][:]
    else:
        rate = float(series["starting_time"].attrs["rate"])
        if not 39 < rate < 40:
            raise ValueError("Unexpected tracking rate")
        times = float(series["starting_time"][()]) + np.arange(len(x)) / rate
    epochs = nwb["intervals/epochs"]
    maze = _inside(times, times, _intervals(epochs, "maze")) & np.isfinite(x)
    post = _intervals(epochs, "post")
    nrem = _intervals(behavior["sleep_states"], "nrem")
    length = float(np.ptp(x[maze]))
    x -= x[maze].min()
    if not 130 < length < 340:
        raise ValueError(f"Invalid MAZE span {length}")
    if session not in ASSETS:
        raise ValueError("Unrecognized session")
    circular = session in CIRCULAR
    if circular:
        x %= length
    units = nwb["units"]
    end = units["spike_times_index"][:].astype(np.int64)
    spikes = units["spike_times"][:]
    if end[-1] != len(spikes) or np.any(np.diff(end) < 0) or not np.isfinite(spikes).all():
        raise ValueError("Invalid spike index or times")
    trains = [np.sort(s) for s in np.split(spikes, end[:-1])]
    return (times, x, maze, length, circular), post, nrem, trains


def stream_session(session):
    import fsspec
    import h5py

    blob, size = ASSETS[session]
    url = f"https://dandiarchive.s3.amazonaws.com/blobs/{blob[:3]}/{blob[3:6]}/{blob}"
    for attempt in range(3):
        try:
            with fsspec.open(url, "rb", block_size=1024**2, cache_type="blockcache", cache_options={"maxblocks": 48}) as stream:
                if stream.size != size:
                    raise ValueError("Unexpected NWB file size")
                with h5py.File(stream, "r") as nwb:
                    return _read_nwb(nwb, session)
        except (OSError, TimeoutError) as exc:
            print(session, "read failure", str(exc), flush=True)
            if attempt == 2:
                raise
            time.sleep(3)


def bursts(detectors, post, nrem):
    """1 ms counts, 15 ms Gaussian SD. Pool POST-NREM mean and SD.

    Contiguous above-mean runs of 100–500 ms with a peak >= mean + 3 SD.
    Do not smooth across NREM boundaries or use scoring neurons for selection.
    """
    windows = []
    spikes = np.sort(np.concatenate(detectors))
    for a, b in post:
        for lo, hi in nrem:
            start, stop = max(a, lo), min(b, hi)
            if stop - start < 0.1:
                continue
            bins = start + np.arange(1 + int(np.floor(1000 * (stop - start)))) / 1000
            counts = np.diff(np.searchsorted(spikes, bins)).astype(float)
            windows.append((start, gaussian_filter1d(counts, 15, mode="reflect")))
    if not windows:
        raise ValueError("POST and NREM do not overlap")
    pooled = np.concatenate([v for _, v in windows])
    mean = pooled.mean()
    high = mean + 3 * pooled.std()
    intervals = []
    for start, v in windows:
        edges = np.flatnonzero(np.diff((v > mean).astype(int), prepend=0, append=0))
        for i, j in edges.reshape(-1, 2):
            if 100 <= j - i <= 500 and v[i:j].max() >= high:
                intervals.append((start + i / 1000, start + j / 1000))
    if not intervals:
        raise ValueError("No qualifying POST-NREM MUA bursts")
    return np.asarray(intervals)


def run_session(session, out, limit, status, analyzer=analyze):
    track, post, nrem, trains = stream_session(session)
    seed = SEED + crc32(session.encode())
    rng = np.random.default_rng(seed)
    permutation = rng.permutation(len(trains))
    detect, remaining = np.split(permutation, [len(trains) // 3])
    detector = [trains[i] for i in detect]
    candidates = bursts(detector, post, nrem)
    centers, rates, held = _fit(*track, [trains[i] for i in remaining])
    events = _events(held, candidates, post, nrem, limit, seed + 1)
    period = track[3] if track[4] else None
    status.update(seed=seed, total_units=len(trains), detector_rows=detect.tolist(),
                  scoring_units=len(held), track_cm=track[3], circular=track[4],
                  eligible_mua=len(candidates), selected=len(events), selected_ids=[i for i, _ in events])
    print(session, "units, detection, scoring, candidates, selected",
          len(trains), len(detect), len(held), len(candidates), len(events), flush=True)
    analyzer(session.split("_")[0] + "/" + session, centers, rates, events, "hc11_dandi", out, period)
    status["success"] = True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", choices=ASSETS)
    parser.add_argument("--animal", choices=sorted({s.split("_")[0] for s in ASSETS}))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=40)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    sessions = [s for s in ASSETS if (args.session is None or s == args.session) and (args.animal is None or s.startswith(args.animal + "_"))]
    results = {}
    log = args.out / f"hc11_dandi_{args.session or args.animal or 'all'}.json"
    for session in sessions:
        print("DANDI", session, "POST NREM MUA", flush=True)
        results[session] = {"blob": ASSETS[session][0], "bytes": ASSETS[session][1], "success": False}
        try:
            run_session(session, args.out, args.limit, results[session])
        except (OSError, KeyError, IndexError, TypeError, ValueError, RuntimeError, ArithmeticError) as exc:
            results[session]["error"] = f"{type(exc).__name__} {exc}"
            print(session, "unavailable", results[session]["error"], flush=True)
        report = {"dataset": "DANDI:000044", "version": VERSION, "event_type": "POST NREM MUA", "labels": "processing/behavior/sleep_states", "sessions": results}
        log.write_text(json.dumps(report, indent=2) + "\n")
    if not sessions or not all(row["success"] for row in results.values()):
        raise SystemExit("Incomplete hc11 DANDI coverage, see per-session manifest")


if __name__ == "__main__":
    main()
