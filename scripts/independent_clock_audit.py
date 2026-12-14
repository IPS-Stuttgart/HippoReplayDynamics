"""Independently audit Dudley/Dave timestamps, selected units and prepared counts.

This checks raw MATLAB data directly and never imports the preparation or
decoder helpers. It performs no direction scoring or new event selection.
Run with --raw-root independent_data/data --prepared-root
independent_data/validation --ripple-csv independent_data/data/archive-paper/
replay_info_80.csv --out docs/replay-independent-20261214/clock_audit.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat

ANIMALS = {"Dudley": "dud", "Dave": "dav"}
PAPER_SHA256 = "2bf249d9a9602dc032ce934cb07c59770a6b45f221e54a84176bd1793c1735a0"


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(2**20):
            h.update(chunk)
    return h.hexdigest()


def scalar_text(value):
    a = np.asarray(value)
    if not a.size:
        return ""
    if a.size != 1 or a.dtype.kind not in "US":
        raise ValueError("Unexpected metadata string")
    return str(a.item()).strip()


def metadata(cellinfo, tetinfo, day, epoch, tetrode, unit):
    """Direct original cell indexing; tetrode area is used only if absent."""
    cell = cellinfo[0, day-1][0, epoch-1][0, tetrode-1][0, unit-1]
    if not cell.size:
        return "missing", "missing"
    cell = cell[0, 0]
    kind = scalar_text(cell.type) if hasattr(cell, "type") else "missing"
    area = scalar_text(cell.area) if hasattr(cell, "area") else ""
    if not area and tetinfo is not None:
        t = tetinfo[0, day-1][0, epoch-1][0, tetrode-1]
        if t.size and hasattr(t[0, 0], "area"):
            area = scalar_text(t[0, 0].area)
    return area or "missing", kind


def interval_totals(trains, intervals):
    """Count with direct inequalities, independently of preparation code."""
    return np.asarray([sum(np.count_nonzero((t >= lo) & (t < hi)) for t in trains)
                       for lo, hi in intervals], dtype=np.int64)


def clock_position_errors(position, rows, intervals):
    """Compare source CSV location/speed to raw position on its 2 ms time grid.

    The publication averages interpolated position during speed <= 4 cm/s.
    This independent interpolation is an alignment check, not a reconstruction
    of its linearized-position masks or a new analysis inclusion rule.
    """
    data = position.data
    if data.shape[1] != 9:
        raise ValueError("Expected the documented nine-column position table")
    xy_errors, speed_errors = [], []
    for (_, row), (lo, hi) in zip(rows.iterrows(), intervals, strict=True):
        ticks = np.arange(np.ceil(lo*500), np.floor(hi*500)+1)/500
        values = np.column_stack([np.interp(ticks, data[:, 0], data[:, column]) for column in (5, 6, 8)])
        values = values[np.isfinite(values).all(axis=1) & (values[:, 2] <= 4.)]
        if not len(values):
            raise ValueError("No valid tracking samples for a published event")
        mean = values.mean(axis=0)
        xy_errors.append(float(np.linalg.norm(mean[:2]-row[["actual_x_position", "actual_y_position"]].to_numpy(dtype=float))))
        speed_errors.append(float(abs(mean[2]-row.actual_speed)))
    return xy_errors, speed_errors


def audit_animal(animal, raw_root, prepared_root, publication):
    prefix = ANIMALS[animal]
    raw = Path(raw_root)/f"archive-{animal}"
    prepared = Path(prepared_root)/f"prepared-{animal}"
    source = json.loads((raw/"source.json").read_text())
    if source["animal"] != animal:
        raise ValueError("Archive animal mismatch")
    files = {f["path"]: f for f in source["files"]}
    loaded, hashes = {}, {}

    def mat(name, variable):
        if name not in loaded:
            path = raw/name
            digest = sha256(path)
            if name not in files or digest != files[name]["sha256"] or path.stat().st_size != files[name]["bytes"]:
                raise ValueError(f"Raw source checksum mismatch: {path}")
            loaded[name] = loadmat(path, squeeze_me=False, struct_as_record=False)[variable]
            hashes[name] = digest
        return loaded[name]

    cells = mat(f"{prefix}cellinfo.mat", "cellinfo")
    tets = mat(f"{prefix}tetinfo.mat", "tetinfo") if f"{prefix}tetinfo.mat" in files else None
    qc = json.loads((prepared/f"{animal}_qc.json").read_text())
    if not qc["completed"] or qc["failure"]:
        raise ValueError("Incomplete prepared cohort")
    paths = sorted(prepared.glob("*.npz"))
    if len(paths) != qc["prepared_sessions"]:
        raise ValueError("Prepared session count mismatch")
    sessions, all_events, xy_errors, speed_errors = [], [], [], []
    elements, central_total, full_total = 0, 0, 0
    for path in paths:
        with np.load(path, allow_pickle=False) as pack:
            meta = json.loads(pack["metadata"].item())
            day, epoch = int(meta["day"]), int(meta["epoch"])
            source_rows = publication[(publication["Animal ID"] == prefix) & (publication.day == day) & (publication.epoch == epoch)]
            rows = source_rows.set_index("ripple_number").loc[pack["event_ids"]]
            exact = np.column_stack([pd.to_timedelta(rows[c]).dt.total_seconds().to_numpy() for c in ("start_time", "end_time")])
            if not np.array_equal(exact[:, 0], pack["starts"]) or not np.array_equal(exact[:, 1], pack["ends"]):
                raise ValueError(f"Publication interval mismatch: {path}")
            bins = np.floor((exact[:, 1]-exact[:, 0]+1e-9)/.004).astype(int)
            starts = exact[:, 0]+.004*((bins-40)//2)
            if not np.array_equal(starts, pack["window_starts"]) or not np.array_equal(starts+.160, pack["window_ends"]):
                raise ValueError(f"Frozen window phase mismatch: {path}")
            central = np.column_stack([pack["window_starts"], pack["window_ends"]])
            spikes = mat(f"{prefix}spikes{day:02d}.mat", "spikes")[0, day-1][0, epoch-1]
            position = mat(f"{prefix}pos{day:02d}.mat", "pos")[0, day-1][0, epoch-1][0, 0]
            if (exact[:, 0] < position.data[0, 0]).any() or (exact[:, 1] > position.data[-1, 0]).any():
                raise ValueError("Published event outside the source epoch clock")
            groups, catalog, source_time_anomalies = defaultdict(list), {}, []
            for ti, tetrode in enumerate(spikes.ravel(), 1):
                for ui, unit in enumerate(tetrode.ravel(), 1):
                    if not unit.size or not unit[0, 0].data.size:
                        continue
                    train = np.asarray(unit[0, 0].data[:, 0], dtype=float)
                    if not np.isfinite(train).all():
                        raise ValueError(f"Nonfinite source spike timestamps: {animal} {day}/{epoch}/{ti}/{ui}")
                    reversals = int((np.diff(train) < 0).sum())
                    if reversals:
                        source_time_anomalies.append({"unit_key": [day, epoch, ti, ui], "reversed_adjacent_timestamps": reversals})
                    area, kind = metadata(cells, tets, day, epoch, ti, ui)
                    groups[f"{area}/{kind}"].append(train)
                    catalog[(day, epoch, ti, ui)] = (train, area, kind)
            # Independently assign each spike to its source camera interval.
            # Reconstruct the frozen running-spike criterion without using the
            # importer's interval or cell-selection helpers.
            pos_data = position.data
            time = pos_data[:, 0]
            valid = np.isfinite(pos_data[:, [1, 2, 5, 6, 8]]).all(axis=1) & (pos_data[:, 8] >= 0)
            run = (valid[:-1] & valid[1:] & (np.diff(time) > 0) & (np.diff(time) <= .10)
                   & (pos_data[:-1, 8] >= 5.) & (pos_data[:-1, 8] <= 200.))
            all_ripples = np.column_stack([pd.to_timedelta(source_rows[c]).dt.total_seconds().to_numpy()
                                           for c in ("start_time", "end_time")])
            for lo, hi in all_ripples:
                run &= ~((time[:-1] < hi) & (time[1:] > lo))
            run_seconds = float(np.diff(time)[run].sum())
            running_spikes, expected_keys = {}, set()
            for key, (train, area, kind) in catalog.items():
                if area.upper() != "CA1" or kind.lower() != "principal":
                    continue
                at = np.searchsorted(time, train, side="right")-1
                at = at[(at >= 0) & (at < len(run))]
                count = int(run[at].sum())
                running_spikes[key] = count
                if count >= 20:
                    expected_keys.add(key)
            actual_keys = {tuple(int(v) for v in key) for key in pack["unit_keys"]}
            if expected_keys != actual_keys or abs(run_seconds-meta["run_seconds"]) > 1e-8:
                raise ValueError(f"Running-spike selection mismatch: {path}")
            selected = []
            reconstructed = np.zeros_like(pack["counts"])
            indexed_offsets, indexed_excess, indexed_spikes = [], [], 0
            for j, key in enumerate(pack["unit_keys"]):
                train, area, kind = catalog[tuple(int(v) for v in key)]
                if area.upper() != "CA1" or kind.lower() != "principal":
                    raise ValueError("Prepared unit is not a source CA1 principal cell")
                if (np.diff(train) < 0).any():
                    raise ValueError("Prepared unit has unsorted source timestamps")
                expected_id = prefix+"_"+"_".join(f"{int(v):02d}" for v in key)
                if pack["unit_ids"][j] != expected_id:
                    raise ValueError("Prepared unit identifier mismatch")
                # The spike table independently stores the camera frame index
                # associated with each spike, providing a second clock check.
                source_unit = spikes[0, int(key[2])-1][0, int(key[3])-1][0, 0]
                if "posindex" not in scalar_text(source_unit.fields):
                    raise ValueError("Expected source spike-to-camera indices")
                at = source_unit.data[:, 6]-1
                valid_index = np.isfinite(at) & (at == np.floor(at)) & (at >= 0) & (at < len(time)-1)
                index = at[valid_index].astype(int)
                offset = train[valid_index]-time[index]
                excess = np.maximum(0., np.maximum(-offset, train[valid_index]-time[index+1]))
                indexed_offsets.extend(offset.tolist())
                indexed_excess.extend(excess.tolist())
                indexed_spikes += len(offset)
                selected.append(train)
                for e, lo in enumerate(starts):
                    edges = lo+.004*np.arange(41)
                    inside = train[(train >= edges[0]) & (train < edges[-1])]
                    reconstructed[e, :, j] = np.histogram(inside, bins=edges)[0]
            if not np.array_equal(reconstructed, pack["counts"]):
                raise ValueError(f"Raw-vs-prepared count mismatch: {path}")
            n = len(rows)
            center_counts = reconstructed.sum(axis=(1, 2))
            retained_full = interval_totals(selected, exact)
            all_trains = [t for group in groups.values() for t in group]
            all_full = interval_totals(all_trains, exact)
            ca1 = [train for train, area, kind in catalog.values() if area.upper() == "CA1" and kind.lower() == "principal"]
            ca1_full, ca1_center = interval_totals(ca1, exact), interval_totals(ca1, central)
            dx, dv = clock_position_errors(position, rows, exact)
            xy_errors.extend(dx)
            speed_errors.extend(dv)
            elements += reconstructed.size
            central_total += int(center_counts.sum())
            full_total += int(retained_full.sum())
            session = {"session": meta["session"], "events": n, "source_ca1_principal_units": len(ca1),
                       "retained_ca1_units": len(selected), "count_elements_checked": reconstructed.size,
                       "running_spike_selection_verified": True, "independent_run_seconds": run_seconds,
                       "source_ca1_running_spikes": {"_".join(map(str, key)): value for key, value in running_spikes.items()},
                       "excluded_ca1_units_below_20_running_spikes": [list(key) for key in running_spikes if key not in actual_keys],
                       "raw_count_mismatches": 0, "max_source_interval_error_s": 0.,
                       "retained_central_spikes": int(center_counts.sum()), "retained_full_event_spikes": int(retained_full.sum()),
                       "empty_central_events": int((center_counts == 0).sum()),
                       "source_position_time_range_s": position.data[[0, -1], 0].tolist(),
                       "source_spike_time_range_s": [float(min(t.min() for t in all_trains)), float(max(t.max() for t in all_trains))],
                       "spikes_with_valid_source_camera_index": indexed_spikes,
                       "spike_minus_indexed_camera_time_min_s": min(indexed_offsets),
                       "spike_minus_indexed_camera_time_max_s": max(indexed_offsets),
                       "spike_time_outside_indexed_camera_interval_max_s": max(indexed_excess),
                       "unselected_source_time_anomalies": source_time_anomalies,
                       "position_error_max_cm": max(dx), "speed_error_max_cm_s": max(dv),
                       "source_groups": {name: {"units": len(trains), "full_event_spikes": int(interval_totals(trains, exact).sum()),
                                                 "central_spikes": int(interval_totals(trains, central).sum())} for name, trains in groups.items()},
                       "prepared_sha256": sha256(path)}
            sessions.append(session)
            for e, (event, row) in enumerate(rows.iterrows()):
                all_events.append({"session": meta["session"], "event": int(event), "start_s": float(exact[e, 0]),
                                   "end_s": float(exact[e, 1]), "window_start_s": float(central[e, 0]), "window_end_s": float(central[e, 1]),
                                   "retained_ca1_central_spikes": int(center_counts[e]), "retained_ca1_full_spikes": int(retained_full[e]),
                                   "all_ca1_principal_central_spikes": int(ca1_center[e]), "all_ca1_principal_full_spikes": int(ca1_full[e]),
                                   "all_sorted_full_spikes": int(all_full[e]), "publication_multiunit_spikes": int(row.n_total_spikes),
                                   "publication_active_tetrodes": int(row.n_unique_spiking),
                                   "position_error_cm": dx[e], "speed_error_cm_s": dv[e]})
    if len(all_events) != qc["prepared_events"]:
        raise ValueError("Prepared event total mismatch")
    return {"animal": animal, "sessions_audited": len(sessions), "events_audited": len(all_events),
            "raw_count_elements_checked": elements, "raw_count_mismatches": 0,
            "retained_central_spikes": central_total, "retained_full_event_spikes": full_total,
            "empty_central_events": sum(e["retained_ca1_central_spikes"] == 0 for e in all_events),
            "all_source_ca1_central_spikes": sum(e["all_ca1_principal_central_spikes"] for e in all_events),
            "publication_multiunit_spikes": sum(e["publication_multiunit_spikes"] for e in all_events),
            "position_error_median_cm": float(np.median(xy_errors)), "position_error_max_cm": max(xy_errors),
            "speed_error_median_cm_s": float(np.median(speed_errors)), "speed_error_max_cm_s": max(speed_errors),
            "raw_source_files_sha256": hashes, "sessions": sessions, "events": all_events}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw-root", type=Path, required=True)
    p.add_argument("--prepared-root", type=Path, required=True)
    p.add_argument("--ripple-csv", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    digest = sha256(args.ripple_csv)
    if digest != PAPER_SHA256:
        raise ValueError("Publication CSV differs from the frozen source")
    publication = pd.read_csv(args.ripple_csv)
    animals = {name: audit_animal(name, args.raw_root, args.prepared_root, publication) for name in ANIMALS}
    result = {"audit": "independent direct raw-MAT counts and source clock comparison", "paper_sha256": digest,
              "measurement_note": "Publication n_unique_spiking counts active tetrodes; n_total_spikes sums clusterless multiunit indicators across CA1/CA2/CA3 and the full event's immobile samples. Neither is the retained sorted CA1 principal-cell count.",
              "position_check_note": "Raw smoothed position is independently interpolated on the publication's 2ms grid and averaged at speed <=4cm/s solely for clock verification.",
              "source_code_commit": "f2d2b3cc55968fe7d94d3109621b2772cdbb2c0a",
              "source_code_paths": ["src/analysis.py", "src/load_data.py", "src/parameters.py", "scripts/run_by_epoch.py"],
              "animals": animals}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True)+"\n")
    for result in animals.values():
        print(json.dumps({k: v for k, v in result.items() if k not in ("raw_source_files_sha256", "sessions", "events")}, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
