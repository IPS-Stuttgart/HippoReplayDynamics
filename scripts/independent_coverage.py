"""Reconcile every declared animal, prepared epoch and scored ripple.

This audit retains legitimate zero-event animals. A successful cohort requires
one completed final QC per declared animal; a missing or failed job is not an
exclusion. Prepared files are checked when present, and --prepared-required
requires the complete preparation artifacts as well as the score exports.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.independent_download import PAPER_BLOB, PAPER_COMMIT
from scripts.independent_summary import validate

PAPER_SHA256 = "2bf249d9a9602dc032ce934cb07c59770a6b45f221e54a84176bd1793c1735a0"
STATUSES = ("prepared", "no_long_ripples", "insufficient_long_ripples",
            "insufficient_running_or_units", "excluded_task")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def integer(value, label):
    require(isinstance(value, int) and not isinstance(value, bool) and value >= 0,
            f"Invalid nonnegative integer {label}")
    return value


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(2**20):
            result.update(chunk)
    return result.hexdigest()


def tables(inputs, animal, epochs, hashes):
    """Check export completeness and reconcile event counts with the QC."""
    expected = {q["session"]: q for q in epochs if q["status"] == "prepared"}
    frames = {}
    for kind in ("lags", "orders", "scores"):
        paths = sorted(inputs.rglob(f"{animal}_{kind}.csv"))
        require(len(paths) == bool(expected), f"{animal}: missing, duplicate or unexpected {kind} export")
        if paths:
            path = paths[0]
            hashes[path.relative_to(inputs).as_posix()] = digest(path)
            frames[kind] = pd.read_csv(path)
    if not expected:
        return None
    validate(frames["lags"], frames["orders"], frames["scores"], [animal])
    scores = frames["scores"]
    require(set(scores.animal) == {animal} and set(scores.task) == {"wtrack"}, f"{animal}: export identity mismatch")
    require(set(scores.session) == set(expected), f"{animal}: scored epoch mismatch")
    for session, frame in scores.groupby("session"):
        q = expected[session]
        require(len(frame) == q["prepared_events"], f"{animal}/{session}: scored event count mismatch")
        require(frame.units.eq(q["units"]).all() and frame.states.eq(q["states"]).all(), f"{animal}/{session}: map size mismatch")
        require(int(frame.total.sum()) == q["total_spikes"], f"{animal}/{session}: spike total mismatch")
    return scores


def check_pack(path, animal, q, scores):
    """Check the event identities and counts behind each saved score."""
    with np.load(path, allow_pickle=False) as pack:
        meta = json.loads(pack["metadata"].item())
        require(meta["animal"] == animal and meta["session"] == q["session"], f"{path.name}: prepared identity mismatch")
        for field in ("prepared_events", "units", "states", "total_spikes"):
            require(meta[field] == q[field], f"{path.name}: prepared {field} mismatch")
        counts, ids = pack["counts"], pack["event_ids"]
        require(counts.shape == (q["prepared_events"], 40, q["units"]), f"{path.name}: prepared count shape mismatch")
        require(np.issubdtype(counts.dtype, np.integer) and (counts >= 0).all(), f"{path.name}: invalid prepared counts")
        require(ids.shape == (q["prepared_events"],) and np.issubdtype(ids.dtype, np.integer)
                and len(np.unique(ids)) == len(ids), f"{path.name}: invalid prepared event IDs")
        require(pack["rates"].shape == (q["units"], q["states"]) and pack["xy"].shape == (q["states"], 2),
                f"{path.name}: prepared map shape mismatch")
        frame = scores[scores.session == q["session"]].set_index("event")
        require(set(frame.index) == set(ids), f"{path.name}: score event IDs differ from preparation")
        np.testing.assert_array_equal(frame.loc[ids, "total"].to_numpy(), counts.sum(axis=(1, 2)))


def audit(inputs, animals, *, prepared_required=False):
    inputs = Path(inputs)
    animals = sorted(animals)
    require(inputs.is_dir(), "Input directory does not exist")
    require(animals and len(animals) == len(set(animals)), "Declared animals must be nonempty and unique")
    candidates = {animal: {"final": [], "prepared": []} for animal in animals}
    for path in sorted(inputs.rglob("*_qc.json")):
        q = json.loads(path.read_text())
        animal = q.get("animal")
        require(animal in candidates, f"Unexpected QC animal {animal}")
        require(path.name == f"{animal}_qc.json", f"Unexpected QC filename {path.name}")
        final = "scored_events" in q or "prepared_sha256" in q
        require(not final or {"scored_events", "prepared_sha256"}.issubset(q), f"{animal}: incomplete final QC")
        candidates[animal]["final" if final else "prepared"].append((path, q))

    hashes, packs, session_rows, animal_rows = {}, {}, [], []
    expected_npz = set()
    for animal in animals:
        group = candidates[animal]
        require(len(group["final"]) == 1, f"{animal}: expected exactly one final scored QC, found {len(group['final'])}")
        path, q = group["final"][0]
        hashes[path.relative_to(inputs).as_posix()] = digest(path)
        require(q.get("completed") is True and q.get("failure") is None, f"{animal}: preparation did not complete successfully")
        source = q.get("source_verification", {})
        require(source.get("archive_manifest_verified") is True and source.get("paper_manifest_verified") is True,
                f"{animal}: source verification incomplete")
        require(source.get("paper_git_blob") == PAPER_BLOB and source.get("paper_sha256") == PAPER_SHA256,
                f"{animal}: unexpected published ripple catalog")
        require(re.fullmatch(r"md5:[0-9a-f]{32}", source.get("archive_checksum", "")) is not None,
                f"{animal}: invalid source archive checksum")
        require(integer(source.get("archive_bytes"), "archive_bytes") > 0
                and integer(source.get("extracted_files_verified"), "extracted_files_verified") > 0,
                f"{animal}: empty source archive")
        require(len(group["prepared"]) <= 1, f"{animal}: duplicate preparation QC")
        require(not prepared_required or group["prepared"], f"{animal}: missing preparation QC")
        if group["prepared"]:
            original_path, original = group["prepared"][0]
            hashes[original_path.relative_to(inputs).as_posix()] = digest(original_path)
            require(original == {k: v for k, v in q.items() if k not in ("scored_events", "prepared_sha256")},
                    f"{animal}: preparation and final QC disagree")

        epochs = q.get("sessions")
        require(isinstance(epochs, list) and epochs, f"{animal}: no source epochs recorded")
        names = [e.get("session") for e in epochs]
        require(all(isinstance(n, str) and n for n in names) and len(names) == len(set(names)), f"{animal}: duplicate or missing source epochs")
        for epoch in epochs:
            session = epoch["session"]
            require(epoch.get("animal") == animal and epoch.get("status") in STATUSES, f"{animal}/{session}: invalid epoch metadata")
            fields = ("published_events", "duration_eligible_events", "events_below_160ms", "events_above_1s", "prepared_events")
            for field in fields:
                integer(epoch.get(field), f"{animal}/{session}/{field}")
            require(epoch["published_events"] == sum(epoch[f] for f in ("duration_eligible_events", "events_below_160ms", "events_above_1s")),
                    f"{animal}/{session}: duration coverage mismatch")
            if epoch["status"] == "prepared":
                require(epoch["prepared_events"] == epoch["duration_eligible_events"] >= 2, f"{animal}/{session}: incomplete event preparation")
                require(integer(epoch.get("units"), "units") >= 5 and integer(epoch.get("states"), "states") >= 1,
                        f"{animal}/{session}: insufficient prepared map")
                require(epoch.get("run_seconds", 0) >= 20, f"{animal}/{session}: insufficient running time")
                require(epoch.get("npz") == session+".npz", f"{animal}/{session}: inconsistent prepared filename")
            else:
                require(epoch["prepared_events"] == 0, f"{animal}/{session}: excluded epoch has prepared events")
            session_rows.append({k: v for k, v in epoch.items() if not isinstance(v, (list, dict))})

        prepared = [e for e in epochs if e["status"] == "prepared"]
        total = sum(e["prepared_events"] for e in epochs)
        require(integer(q.get("prepared_sessions"), "prepared_sessions") == len(prepared)
                and integer(q.get("prepared_events"), "prepared_events") == total
                and integer(q.get("scored_events"), "scored_events") == total, f"{animal}: cohort count mismatch")
        recorded = q.get("prepared_sha256")
        require(isinstance(recorded, dict) and set(recorded) == {e["npz"] for e in prepared}, f"{animal}: prepared checksum manifest mismatch")
        scores = tables(inputs, animal, epochs, hashes)
        for epoch in prepared:
            filename, expected = epoch["npz"], recorded[epoch["npz"]]
            require(re.fullmatch(r"[0-9a-f]{64}", expected) is not None, f"{animal}: invalid prepared checksum")
            require(filename not in expected_npz, f"Duplicate prepared filename {filename}")
            expected_npz.add(filename)
            paths = sorted(inputs.rglob(filename))
            require(len(paths) <= 1 and (paths or not prepared_required), f"{animal}: missing or duplicate prepared file {filename}")
            record = {"animal": animal, "session": epoch["session"], "recorded_sha256": expected, "verified": bool(paths)}
            if paths:
                pack_path = paths[0]
                actual = digest(pack_path)
                require(actual == expected, f"{animal}: prepared file checksum mismatch for {filename}")
                key = pack_path.relative_to(inputs).as_posix()
                hashes[key] = actual
                check_pack(pack_path, animal, epoch, scores)
                record.update(path=key, bytes=pack_path.stat().st_size)
            packs[filename] = record

        counts = Counter(e["status"] for e in epochs)
        row = {"animal": animal, "scored": total > 0, "published_sessions": len(epochs),
               "published_events": sum(e["published_events"] for e in epochs),
               "duration_eligible_events": sum(e["duration_eligible_events"] for e in epochs),
               "prepared_sessions": len(prepared), "prepared_events": total, "scored_events": total,
               "excluded_duration_eligible_events": sum(e["duration_eligible_events"] for e in epochs if e["status"] != "prepared"),
               "total_spikes": sum(e.get("total_spikes", 0) for e in prepared),
               "nonempty_events": sum(e.get("nonempty_events", 0) for e in prepared),
               "exclusion_reasons": "; ".join(f"{s}={counts[s]}" for s in STATUSES if s != "prepared" and counts[s]),
               "archive_checksum": source["archive_checksum"], "archive_bytes": source["archive_bytes"],
               "extracted_files_verified": source["extracted_files_verified"],
               **{f"sessions_{status}": counts[status] for status in STATUSES}}
        for field in ("units", "states", "run_seconds"):
            values = [e[field] for e in prepared]
            row[field+"_min"] = min(values) if values else None
            row[field+"_max"] = max(values) if values else None
        for field in ("tracking_samples", "valid_tracking_samples"):
            row[field] = sum(e.get(field, 0) for e in epochs)
        animal_rows.append(row)

    present_npz = {path.name for path in inputs.rglob("*.npz")}
    require(present_npz.issubset(expected_npz), f"Unexpected prepared files {sorted(present_npz-expected_npz)}")
    session_frame = pd.DataFrame(session_rows).sort_values(["animal", "day", "epoch", "session"])
    first = ["animal", "session", "day", "epoch", "status"]
    session_frame = session_frame[first+sorted(set(session_frame.columns)-set(first))]
    animal_frame = pd.DataFrame(animal_rows)
    manifest = {"declared_animals": animals, "complete_animals": animals,
                "animals_with_scores": [r["animal"] for r in animal_rows if r["scored"]],
                "animals_without_scores": [r["animal"] for r in animal_rows if not r["scored"]],
                "prepared_files_required": prepared_required, "input_sha256": hashes, "prepared_files": packs,
                "source_paper_commit": PAPER_COMMIT, "source_paper_blob": PAPER_BLOB, "source_paper_sha256": PAPER_SHA256,
                "scored_sessions": int(animal_frame.prepared_sessions.sum()), "scored_events": int(animal_frame.scored_events.sum())}
    return session_frame, animal_frame, manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--animals", nargs="+", required=True)
    parser.add_argument("--prepared-required", action="store_true")
    args = parser.parse_args()
    sessions, animals, provenance = audit(args.inputs, args.animals, prepared_required=args.prepared_required)
    args.out.mkdir(exist_ok=True, parents=True)
    sessions.to_csv(args.out/"coverage_sessions.csv", index=False, float_format="%.12g")
    animals.to_csv(args.out/"coverage_animals.csv", index=False, float_format="%.12g")
    (args.out/"provenance.json").write_text(json.dumps(provenance, indent=2, sort_keys=True)+"\n")
    print(animals[["animal", "published_events", "duration_eligible_events", "prepared_sessions", "scored_events", "exclusion_reasons"]].to_string(index=False))


if __name__ == "__main__":
    main()
