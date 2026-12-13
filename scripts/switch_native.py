"""Attempt the published Buzsaki Lab hc-11 MAT resources in a temporary job directory."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import HTTPRedirectHandler, build_opener

# The five sessions with published Webshare ripplesNREM tables.
NAMES = ("Achilles_10252013", "Achilles_11012013", "Cicero_09012014", "Cicero_09102014", "Cicero_09172014")
BASE = "https://buzsakilab.nyumc.org/datasets/GrosmarkAD/"
MAT_FILES = ("ripplesNREM.event", "position.behavior", "spikes.cellinfo", "SleepState.states")


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def fetch(root: Path, name: str) -> dict:
    if name not in NAMES:
        raise ValueError("Unknown session")
    relative = Path(name.split("_")[0]) / name
    destination = root / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError("Session destination already exists")
    metadata = {}
    client = build_opener(_NoRedirect)
    with TemporaryDirectory(dir=destination.parent) as temporary:
        for suffix in MAT_FILES:
            filename = f"{name}.{suffix}.mat"
            url = BASE + relative.as_posix() + "/" + filename
            with client.open(url, timeout=12) as response:
                if response.status != 200:
                    raise ValueError(f"Unexpected HTTP status {response.status}")
                data = response.read(192 * 1024 * 1024 + 1)
                if len(data) > 192 * 1024 * 1024 or not data.startswith((b"MATLAB ", b"\x89HDF\r\n\x1a\n")):
                    raise ValueError(f"Invalid or oversized file {filename}")
            (Path(temporary) / filename).write_bytes(data)
            metadata[filename] = {"url": url, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        Path(temporary).rename(destination)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    status = {}
    for name in NAMES:
        try:
            status[name] = {"files": fetch(args.root, name)}
            print(name, "native catalog acquired")
        except (OSError, ValueError) as exc:
            print(name, type(exc).__name__, str(exc))
            status[name] = {"unavailable": str(exc)}
    (args.out / "hc11_download.json").write_text(json.dumps(status, indent=2) + "\n")
    if not any("files" in item for item in status.values()):
        raise SystemExit("No native MAT session available from the public Webshare")


if __name__ == "__main__":
    main()
