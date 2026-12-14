"""Prepare published Frank-lab W-track ripples for independent validation.

Run with ``python -m scripts.independent_frank --root extracted --animal Conley
--ripple-csv replay_info_80.csv --out prepared``. This stage writes rate maps,
central 160 ms spike counts and explicit coverage/QC; it does not score a
directional effect. The publication's decoded class labels are never consulted.

MATLAB cells retain their original one-based day/epoch/tetrode/cluster indices.
Position data are already in centimetres: cmperpixel is provenance, not another
scale factor. A raw missing tracking coordinate remains invalid even when the
stored smoothed coordinate has been extrapolated to a finite value.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat

from scripts.replicate_direction import fit, make_counts
from scripts.switch_validation import DT

PREFIXES = {"Bond": "bon", "Chapati": "cha", "Conley": "con",
            "Corriander": "Cor", "Dave": "dav", "Dudley": "dud",
            "Egypt": "egy", "Frank": "fra", "Government": "gov", "Remy": "remy"}
W_TRACKS = {"tracka", "trackb", "wtracka", "wtrackb", "wtrack", "w-track"}
WINDOW_SECONDS = .160
WINDOW_BINS = 40


def _text(value, label):
    """Read a scalar MATLAB string without stringifying arbitrary arrays."""
    while isinstance(value, np.ndarray) and value.dtype == object and value.size == 1:
        value = value.flat[0]
    if isinstance(value, np.ndarray) and not value.size:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, np.ndarray) and value.dtype.kind in "US":
        if not value.size:
            return ""
        flat = value.reshape(-1)
        if len(flat) == 1:
            return str(flat[0]).strip()
        if all(len(str(v)) == 1 for v in flat):
            return "".join(str(v) for v in flat).strip()
    raise ValueError(f"{label}: expected a scalar MATLAB string")


def _cell(value, index, label, *, optional=False):
    """Select an original one-based MATLAB cell index, never dropping empties."""
    if not isinstance(value, np.ndarray) or value.dtype != object or value.ndim != 2 or 1 not in value.shape:
        raise ValueError(f"{label}: expected a MATLAB row/column cell vector")
    if index < 1 or index > value.size:
        if optional:
            return None
        raise ValueError(f"{label}: index {index} absent (size {value.size})")
    result = value.reshape(-1, order="F")[index-1]
    if isinstance(result, np.ndarray) and not result.size:
        if optional:
            return None
        raise ValueError(f"{label}: index {index} is empty")
    return result


def _struct(value, label):
    while isinstance(value, np.ndarray) and value.dtype == object and value.size == 1:
        value = value.flat[0]
    if not hasattr(value, "_fieldnames"):
        raise ValueError(f"{label}: expected a scalar MATLAB struct")
    return value


def _epoch(value, day, epoch, label, *, optional=False):
    days = _cell(value, day, label, optional=optional)
    return None if days is None else _cell(days, epoch, f"{label} day {day}", optional=optional)


class MatFiles:
    def __init__(self, root, prefix):
        self.root, self.prefix = Path(root), prefix

    def find(self, kind, day=None, *, optional=False):
        suffix = "" if day is None else f"{day:02d}"
        name = f"{self.prefix}{kind}{suffix}.mat"
        paths = sorted(self.root.rglob(name))
        if not paths and optional:
            return None
        if len(paths) != 1:
            raise FileNotFoundError(f"Expected exactly one {name} under {self.root}; found {len(paths)}")
        return paths[0]

    def load(self, kind, day=None, *, optional=False):
        path = self.find(kind, day, optional=optional)
        if path is None:
            return None
        data = loadmat(path, squeeze_me=False, struct_as_record=False)
        if kind not in data:
            raise ValueError(f"{path}: missing variable {kind}")
        return data[kind]


def _digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(2**20):
            h.update(chunk)
    return h.hexdigest()


def verify_sources(root, animal, csv_path, *, require_manifest=False):
    """Verify extracted bytes and published CSV against download-stage manifests.

    The source.json file is emitted only after the downloader verifies the
    complete archive against Zenodo. This check then verifies every compact
    file used by preparation after transfer through workflow artifacts.
    """
    root, csv_path = Path(root), Path(csv_path)
    manifests = []
    for path in root.rglob("source.json"):
        manifest = json.loads(path.read_text())
        if manifest.get("animal") == animal:
            manifests.append((path, manifest))
    if len(manifests) > 1:
        raise ValueError(f"Multiple source manifests for {animal}")
    if not manifests and require_manifest:
        raise FileNotFoundError(f"Missing verified archive source.json for {animal}")
    out = {"archive_manifest_verified": False, "paper_manifest_verified": False}
    if manifests:
        path, manifest = manifests[0]
        records = manifest.get("files", [])
        if not records or not manifest.get("checksum", "").startswith("md5:") or not manifest.get("bytes", 0) > 0:
            raise ValueError("Invalid archive source manifest")
        verified = set()
        for item in records:
            name = Path(item["path"])
            if name.name != str(name) or name.is_absolute():
                raise ValueError("Extracted manifest paths must be simple filenames")
            member = path.parent/name
            if member.resolve() in verified:
                raise ValueError("Duplicate extracted file in manifest")
            if not member.is_file() or member.stat().st_size != item["bytes"] or _digest(member) != item["sha256"]:
                raise ValueError(f"Extracted source integrity failure: {member}")
            verified.add(member.resolve())
        prefix = PREFIXES[animal]
        pattern = re.compile(rf"^{re.escape(prefix)}(cellinfo|tetinfo|(?:pos|spikes|task)\d+)\.mat$")
        unverified = [p for p in root.rglob(f"{prefix}*.mat") if pattern.fullmatch(p.name) and p.resolve() not in verified]
        if unverified:
            raise ValueError(f"Unverified analysis files present: {[str(p) for p in unverified]}")
        out.update(archive_manifest_verified=True, archive_checksum=manifest["checksum"],
                   archive_bytes=manifest["bytes"], extracted_files_verified=len(verified))
    paper_path = csv_path.parent/"paper-source.json"
    if paper_path.exists():
        paper = json.loads(paper_path.read_text())
        if not csv_path.is_file() or csv_path.stat().st_size != paper["bytes"] or _digest(csv_path) != paper["sha256"]:
            raise ValueError("Published ripple CSV integrity failure")
        from scripts.independent_download import PAPER_BLOB
        if paper["git_blob"] != PAPER_BLOB:
            raise ValueError("Unrecognized published ripple CSV version")
        out.update(paper_manifest_verified=True, paper_sha256=paper["sha256"], paper_git_blob=paper["git_blob"])
    elif require_manifest:
        raise FileNotFoundError("Missing paper-source.json alongside ripple CSV")
    return out


def _seconds(values, label):
    """Publication CSV boundaries are pandas timedeltas, not rounded durations."""
    if pd.api.types.is_numeric_dtype(values):
        out = pd.to_numeric(values, errors="raise").to_numpy(dtype=float)
    else:
        out = pd.to_timedelta(values, errors="raise").dt.total_seconds().to_numpy()
    if not np.isfinite(out).all():
        raise ValueError(f"{label}: nonfinite time")
    return out


def ripple_table(table):
    """Normalize published rows, retaining every class and original ripple ID.

    Source eligibility columns, when used, remain separate from the complete
    candidate intervals so all candidates are excluded from map fitting.
    """
    frame = pd.read_csv(table) if isinstance(table, (str, Path)) else table.copy()
    if "Animal ID" in frame:
        frame = frame.rename(columns={"Animal ID": "animal"})
    required = {"animal", "day", "epoch", "ripple_number", "start_time", "end_time", "actual_speed", "n_unique_spiking"}
    missing = required-set(frame.columns)
    if missing:
        raise ValueError(f"Ripple table missing columns: {sorted(missing)}")
    frame["animal"] = frame["animal"].astype(str).str.strip().str.lower()
    for column in ("day", "epoch", "ripple_number"):
        value = pd.to_numeric(frame[column], errors="raise").to_numpy(dtype=float)
        if not np.isfinite(value).all() or (value != np.floor(value)).any() or (value < (0 if column == "ripple_number" else 1)).any():
            raise ValueError(f"Ripple table invalid {column}")
        frame[column] = value.astype(np.int64)
    frame["start"] = _seconds(frame["start_time"], "start_time")
    frame["end"] = _seconds(frame["end_time"], "end_time")
    if (frame["end"] <= frame["start"]).any():
        raise ValueError("Ripple intervals must have positive duration")
    if frame.duplicated(["animal", "day", "epoch", "ripple_number"]).any():
        raise ValueError("Duplicate ripple identifiers in publication CSV")
    # These are properties of the frozen publication CSV, not added filters.
    for column, low, high in (("actual_speed", 0., 4.), ("n_unique_spiking", 2., np.inf)):
        value = pd.to_numeric(frame[column], errors="raise").to_numpy(dtype=float)
        if not np.isfinite(value).all() or (value < low).any() or (value > high).any():
            raise ValueError(f"Publication source eligibility invariant violated: {column}")
        frame[column] = value
    if "duration" in frame:
        supplied = pd.to_numeric(frame["duration"], errors="raise").to_numpy(dtype=float)
        if not np.isfinite(supplied).all() or not np.allclose(supplied, frame["end"]-frame["start"], atol=2e-8, rtol=0):
            raise ValueError("Published duration does not match exact start/end")
    return frame.sort_values(["animal", "day", "epoch", "start", "ripple_number"], kind="stable")


def position(struct):
    q = _struct(struct, "pos")
    if not hasattr(q, "data") or not hasattr(q, "fields"):
        raise ValueError("pos must contain data and fields")
    data = np.asarray(q.data, dtype=float)
    fields = _text(q.fields, "pos.fields").split()
    if data.ndim != 2 or data.shape[1] not in (5, 9) or len(data) < 2:
        raise ValueError(f"Unexpected pos.data shape {data.shape}")
    if fields[:5] != ["time", "x", "y", "dir", "vel"]:
        raise ValueError(f"Unrecognized position field layout {fields}")
    if data.shape[1] == 9:
        # Both exact spellings occur in the public Frank-lab archives. The
        # authors' position reader uses the same columns 5, 6, 8 for both.
        smooth_fields = (("x-sm", "y-sm", "dir-sm", "vel-sm"),
                         ("smooth-x", "smooth-y", "smooth-dir", "smooth-v"))
        if tuple(fields[5:]) not in smooth_fields:
            raise ValueError(f"Unrecognized smoothed position layout {fields}")
        xy, speed = data[:, 5:7], data[:, 8]
    else:
        if len(fields) != 5:
            raise ValueError(f"Unrecognized raw position layout {fields}")
        xy, speed = data[:, 1:3], data[:, 4]
    time = data[:, 0]
    if not np.isfinite(time).all() or (np.diff(time) <= 0).any():
        raise ValueError("Position timestamps must be finite and strictly increasing")
    valid = np.isfinite(data[:, 1:3]).all(axis=1) & np.isfinite(xy).all(axis=1) & np.isfinite(speed) & (speed >= 0)
    if not valid.any():
        raise ValueError("No valid tracking samples")
    meta = {"position_columns": "smoothed" if data.shape[1] == 9 else "raw",
            "position_field_layout": " ".join(fields),
            "position_scale": "already_cm", "tracking_samples": len(time),
            "valid_tracking_samples": int(valid.sum()), "time_start": float(time[0]), "time_end": float(time[-1])}
    if hasattr(q, "cmperpixel"):
        scale = np.asarray(q.cmperpixel, dtype=float)
        if scale.size != 1 or not np.isfinite(scale).all() or float(scale.item()) <= 0:
            raise ValueError("Invalid cmperpixel metadata")
        meta["source_cmperpixel"] = float(scale.item())
    return {"time": time, "xy": xy, "speed": speed, "valid": valid}, meta


def _units(spikes, cellinfo, tetinfo, prefix, day, epoch):
    trains, ids, keys = [], [], []
    qc = {"clusters_with_data": 0, "missing_cell_metadata": 0, "nonprincipal": 0,
          "nonca1": 0, "missing_area": 0, "area_from_tetinfo": 0, "ca1_principal": 0}
    if not isinstance(spikes, np.ndarray) or spikes.dtype != object:
        raise ValueError("spikes epoch must be a MATLAB cell vector")
    for tet in range(1, spikes.size+1):
        clusters = _cell(spikes, tet, "spikes tetrode", optional=True)
        if clusters is None:
            continue
        for unit in range(1, clusters.size+1):
            raw = _cell(clusters, unit, f"spikes tetrode {tet} cluster", optional=True)
            if raw is None:
                continue
            raw = _struct(raw, f"spikes tetrode {tet} cluster {unit}")
            if not hasattr(raw, "data"):
                raise ValueError(f"Spike cluster {tet}/{unit} missing data")
            values = np.asarray(raw.data, dtype=float)
            if not values.size:
                continue
            if values.ndim != 2 or values.shape[1] < 1:
                raise ValueError(f"Spike cluster {tet}/{unit} invalid data shape")
            qc["clusters_with_data"] += 1
            ci = _cell(cellinfo, tet, "cellinfo tetrode", optional=True)
            ci = None if ci is None else _cell(ci, unit, "cellinfo cluster", optional=True)
            if ci is None:
                qc["missing_cell_metadata"] += 1
                continue
            ci = _struct(ci, "cellinfo cluster")
            if not hasattr(ci, "type") or not _text(ci.type, "cellinfo.type"):
                qc["missing_cell_metadata"] += 1
                continue
            if _text(ci.type, "cellinfo.type").lower() != "principal":
                qc["nonprincipal"] += 1
                continue
            area = _text(ci.area, "cellinfo.area") if hasattr(ci, "area") else ""
            if not area and tetinfo is not None:
                ti = _cell(tetinfo, tet, "tetinfo tetrode", optional=True)
                if ti is not None:
                    ti = _struct(ti, "tetinfo tetrode")
                    if hasattr(ti, "area"):
                        area = _text(ti.area, "tetinfo.area")
                        if area:
                            qc["area_from_tetinfo"] += 1
            if not area:
                qc["missing_area"] += 1
                continue
            if area.upper() != "CA1":
                qc["nonca1"] += 1
                continue
            times = values[:, 0]
            if not np.isfinite(times).all() or (np.diff(times) < 0).any():
                raise ValueError(f"Spike times for {tet}/{unit} must be finite and sorted")
            trains.append(times)
            ids.append(f"{prefix.lower()}_{day:02d}_{epoch:02d}_{tet:02d}_{unit:02d}")
            keys.append((day, epoch, tet, unit))
    qc["ca1_principal"] = len(trains)
    return trains, ids, np.asarray(keys, dtype=np.int64).reshape(-1, 4), qc


def iter_sessions(root, animal, prefix, table):
    """Yield (data, metadata) for every epoch present in the published table.

    A file/schema error is fatal to the iterator; no missing epoch is silently
    skipped. Non-W-track tasks remain visible in metadata for coverage reports.
    """
    rows = ripple_table(table)
    rows = rows[rows["animal"] == prefix.lower()]
    if rows.empty:
        raise ValueError(f"No published epochs for {animal}/{prefix}")
    files = MatFiles(root, prefix)
    cells = files.load("cellinfo")
    tets = files.load("tetinfo", optional=True)
    for day, by_day in rows.groupby("day", sort=True):
        day = int(day)
        pos, spikes, tasks = (files.load(kind, day) for kind in ("pos", "spikes", "task"))
        for epoch, by_epoch in by_day.groupby("epoch", sort=True):
            epoch = int(epoch)
            session = f"{prefix.lower()}_{day:02d}_{epoch:02d}"
            task = _struct(_epoch(tasks, day, epoch, "task"), "task")
            if not hasattr(task, "type"):
                raise ValueError(f"{session}: missing task.type")
            task_type = _text(task.type, "task.type")
            environment = _text(task.environment, "task.environment") if hasattr(task, "environment") else ""
            if task_type.lower() == "run" and not environment:
                raise ValueError(f"{session}: running epoch lacks task.environment")
            d, tracking = position(_epoch(pos, day, epoch, "pos"))
            ci = _epoch(cells, day, epoch, "cellinfo")
            ti = None if tets is None else _epoch(tets, day, epoch, "tetinfo", optional=True)
            trains, ids, keys, unit_qc = _units(_epoch(spikes, day, epoch, "spikes"), ci, ti, prefix, day, epoch)
            intervals = by_epoch[["start", "end"]].to_numpy(dtype=float)
            meta = {"animal": animal, "prefix": prefix, "session": session, "day": day, "epoch": epoch,
                    "task_type": task_type, "environment": environment, "is_wtrack": environment.lower() in W_TRACKS,
                    "published_events": len(by_epoch), "published_speed_max": float(by_epoch["actual_speed"].max()),
                    "published_active_tetrodes_min": float(by_epoch["n_unique_spiking"].min()), **tracking, **unit_qc}
            d.update(spikes=trains, unit_ids=ids, unit_keys=keys, ripples=intervals,
                     event_ids=by_epoch["ripple_number"].to_numpy(dtype=np.int64),
                     event_table=by_epoch.copy(), info=meta)
            yield d, meta


def prepare(d, meta, out):
    """Fit frozen maps and save every eligible central 160 ms event, without caps."""
    qc = dict(meta)
    lengths = np.diff(d["ripples"], axis=1).ravel()
    eligible = (lengths >= WINDOW_SECONDS-1e-9) & (lengths <= 1.+1e-9)
    qc["duration_eligible_events"] = int(eligible.sum())
    qc.update(duration_min_seconds=float(lengths.min()), duration_max_seconds=float(lengths.max()),
              events_below_160ms=int((lengths < WINDOW_SECONDS-1e-9).sum()),
              events_above_1s=int((lengths > 1.+1e-9).sum()),
              events_outside_position_times=int(((d["ripples"][:, 0] < d["time"][0]) |
                                                (d["ripples"][:, 1] > d["time"][-1])).sum()))
    if not meta["is_wtrack"] or meta["task_type"].lower() != "run":
        return {**qc, "status": "excluded_task", "prepared_events": 0}
    if not eligible.any():
        return {**qc, "status": "no_long_ripples", "prepared_events": 0}
    if eligible.sum() < 2:
        return {**qc, "status": "insufficient_long_ripples", "prepared_events": 0}
    fitted, fit_qc = fit(d, "figure8")
    qc.update(fit_qc)
    if fitted is None:
        return {**qc, "status": "insufficient_running_or_units", "prepared_events": 0}
    xy, rates, trains = fitted
    unit_lookup = {id(train): i for i, train in enumerate(d["spikes"])}
    indices = np.asarray([unit_lookup[id(train)] for train in trains], dtype=int)
    intervals = d["ripples"][eligible]
    # Preserve the frozen decoder's bin phase: build complete 4 ms bins from
    # each published start, then take the central 40 of those complete bins.
    # A geometric midpoint would introduce a new phase of up to one bin.
    full_bins = np.floor((intervals[:, 1]-intervals[:, 0]+1e-9)/DT).astype(np.int64)
    starts = intervals[:, 0]+DT*((full_bins-WINDOW_BINS)//2)
    counts = np.asarray([make_counts(trains, start, start+WINDOW_SECONDS) for start in starts], dtype=np.int64)
    if counts.shape != (len(intervals), WINDOW_BINS, len(rates)) or abs(WINDOW_BINS*DT-WINDOW_SECONDS) > 1e-12:
        raise ValueError(f"Invalid prepared count matrix: {counts.shape}")
    qc.update(status="prepared", prepared_events=len(intervals), total_spikes=int(counts.sum()),
              nonempty_events=int((counts.sum(axis=(1, 2)) > 0).sum()),
              unit_ids=[d["unit_ids"][i] for i in indices],
              window_phase="central 40 complete 4ms bins anchored at published start",
              event_filters="published W-track rows; all decoded classes; duration 160ms to 1s")
    path = Path(out)/f"{meta['session']}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, xy=xy, rates=rates, counts=counts,
                        event_ids=d["event_ids"][eligible], starts=intervals[:, 0], ends=intervals[:, 1],
                        full_event_bins=full_bins,
                        window_starts=starts, window_ends=starts+WINDOW_SECONDS,
                        unit_ids=np.asarray(qc["unit_ids"]), unit_keys=d["unit_keys"][indices],
                        metadata=np.asarray(json.dumps(qc, sort_keys=True)))
    qc["npz"] = path.name
    return qc


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--animal", choices=tuple(PREFIXES), required=True)
    p.add_argument("--ripple-csv", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--require-manifest", action="store_true", help="Require verified archive and paper download manifests")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows, failure, provenance = [], None, {}
    try:
        provenance = verify_sources(args.root, args.animal, args.ripple_csv, require_manifest=args.require_manifest)
        for d, meta in iter_sessions(args.root, args.animal, PREFIXES[args.animal], args.ripple_csv):
            rows.append(prepare(d, meta, args.out))
            print(json.dumps({key: value for key, value in rows[-1].items() if key != "unit_ids"}, sort_keys=True), flush=True)
    except (OSError, ValueError, KeyError) as error:
        failure = f"{type(error).__name__}: {error}"
    summary = {"animal": args.animal, "source_csv": str(args.ripple_csv), "sessions": rows,
               "completed": failure is None, "failure": failure,
               "source_verification": provenance,
               "prepared_sessions": sum(q["status"] == "prepared" for q in rows),
               "prepared_events": sum(q["prepared_events"] for q in rows)}
    (args.out/f"{args.animal}_qc.json").write_text(json.dumps(summary, indent=2, sort_keys=True)+"\n")
    if failure:
        raise RuntimeError(failure)


if __name__ == "__main__":
    main()
