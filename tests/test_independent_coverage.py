"""Detect missing animals, incomplete exports and altered preparation files."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.independent_coverage import PAPER_SHA256, audit
from scripts.independent_download import PAPER_BLOB
from scripts.independent_summary import DECODERS, LAGS, MODELS, TERMS


def fixture(root, animal, *, scored):
    final = root/f"validation-{animal}"
    prepared = root/f"prepared-{animal}"
    final.mkdir()
    prepared.mkdir()
    session = animal.lower()+"_01_02"
    epoch = {"animal": animal, "session": session, "day": 1, "epoch": 2,
             "status": "prepared" if scored else "insufficient_long_ripples",
             "published_events": 5, "duration_eligible_events": 2 if scored else 1,
             "events_below_160ms": 3 if scored else 4, "events_above_1s": 0,
             "prepared_events": 2 if scored else 0}
    hashes = {}
    if scored:
        epoch.update(units=5, states=2, run_seconds=100., total_spikes=400,
                     nonempty_events=2, npz=session+".npz")
        ids = np.array([4, 9])
        np.savez_compressed(prepared/epoch["npz"], metadata=np.asarray(json.dumps(epoch)),
                            counts=np.ones((2, 40, 5), dtype=np.int64), event_ids=ids,
                            xy=np.ones((2, 2)), rates=np.ones((5, 2)))
        hashes[epoch["npz"]] = hashlib.sha256((prepared/epoch["npz"]).read_bytes()).hexdigest()
        lags, orders, scores = [], [], []
        for event in ids:
            meta = {"task": "wtrack", "animal": animal, "session": session, "event": event,
                    "bins": 40, "units": 5, "states": 2, "splits": 5, "total": 200,
                    "spikes": 40., "empty_splits": 0}
            scores.append({**meta, **dict.fromkeys(MODELS, -100.)})
            for decoder in DECODERS:
                orders.append({**meta, "decoder": decoder, **dict.fromkeys(TERMS, 0.),
                               **{f"other{lag}": 0. for lag in LAGS}})
                for lag in LAGS:
                    lags.append({**meta, "decoder": decoder, "lag_ms": lag,
                                 "dot": 0., "other": 0., "adjusted": 0.,
                                 "signal_fraction": 1., "occupied_fraction": 1.})
        for name, rows in (("lags", lags), ("orders", orders), ("scores", scores)):
            pd.DataFrame(rows).to_csv(final/f"{animal}_{name}.csv", index=False)
    q = {"animal": animal, "completed": True, "failure": None, "sessions": [epoch],
         "prepared_sessions": 1 if scored else 0, "prepared_events": 2 if scored else 0,
         "source_verification": {"archive_manifest_verified": True, "paper_manifest_verified": True,
                                 "paper_git_blob": PAPER_BLOB, "paper_sha256": PAPER_SHA256,
                                 "archive_checksum": "md5:"+"a"*32, "archive_bytes": 100,
                                 "extracted_files_verified": 5}}
    (prepared/f"{animal}_qc.json").write_text(json.dumps(q))
    q.update(scored_events=q["prepared_events"], prepared_sha256=hashes)
    (final/f"{animal}_qc.json").write_text(json.dumps(q))
    return final, prepared


class TestIndependentCoverage(unittest.TestCase):
    def test_explicit_exclusion_and_complete_prepared_event_audit(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixture(root, "Conley", scored=False)
            fixture(root, "Dudley", scored=True)
            sessions, animals, provenance = audit(root, ["Dudley", "Conley"], prepared_required=True)
            self.assertEqual(len(sessions), 2)
            self.assertEqual(animals.set_index("animal").loc["Conley", "scored_events"], 0)
            self.assertEqual(animals.set_index("animal").loc["Conley", "excluded_duration_eligible_events"], 1)
            self.assertEqual(provenance["animals_without_scores"], ["Conley"])
            self.assertEqual(provenance["animals_with_scores"], ["Dudley"])
            self.assertEqual(provenance["scored_events"], 2)
            self.assertTrue(all(p["verified"] for p in provenance["prepared_files"].values()))
            self.assertEqual(len(provenance["input_sha256"]), 8)

    def test_missing_failed_or_duplicated_animal_cannot_be_an_exclusion(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            final, _ = fixture(root, "Conley", scored=False)
            with self.assertRaisesRegex(ValueError, "Dudley.*final scored QC"):
                audit(root, ["Conley", "Dudley"])
            qpath = final/"Conley_qc.json"
            original = qpath.read_text()
            broken = json.loads(original)
            broken["completed"] = False
            qpath.write_text(json.dumps(broken))
            with self.assertRaisesRegex(ValueError, "did not complete"):
                audit(root, ["Conley"])
            qpath.write_text(original)
            duplicate = root/"duplicate"
            duplicate.mkdir()
            (duplicate/qpath.name).write_text(original)
            with self.assertRaisesRegex(ValueError, "exactly one final scored QC"):
                audit(root, ["Conley"])

    def test_missing_exports_and_altered_prepared_files_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            final, prepared = fixture(root, "Dudley", scored=True)
            path = next(prepared.glob("*.npz"))
            data = path.read_bytes()
            path.write_bytes(data+b"x")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                audit(root, ["Dudley"], prepared_required=True)
            path.write_bytes(data)
            orders = final/"Dudley_orders.csv"
            orders.unlink()
            with self.assertRaisesRegex(ValueError, "orders export"):
                audit(root, ["Dudley"])

    def test_prepared_required_cannot_silently_drop_source_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _, prepared = fixture(root, "Dudley", scored=True)
            next(prepared.glob("*.npz")).unlink()
            _, _, manifest = audit(root, ["Dudley"])
            self.assertFalse(next(iter(manifest["prepared_files"].values()))["verified"])
            with self.assertRaisesRegex(ValueError, "missing or duplicate prepared file"):
                audit(root, ["Dudley"], prepared_required=True)


if __name__ == "__main__":
    unittest.main()
