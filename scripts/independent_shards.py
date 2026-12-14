"""Download large archive ranges on separate runners and verify ordered reunion.

download writes only chunk.bin and chunk.json. combine obtains its own run's
read-only GitHub artifacts, holds one ZIP on disk, and streams its member into
the existing complete-archive MD5 and selective tar extraction path.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.independent_download import PREFIX, RECORD, extract, open_url

BLOCK = 2**20
MAX_ZIP_BYTES = 3_000_000_000


def source_url(animal):
    return f"https://zenodo.org/api/records/5587779/files/{animal}.tar.gz/content"


def bounds(size, parts, index):
    if not (isinstance(size, int) and 1 <= parts <= size and 0 <= index < parts):
        raise ValueError("Invalid archive partition")
    return size*index//parts, size*(index+1)//parts-1


def part_identity(animal, archive, parts, index):
    start, end = bounds(int(archive["size"]), parts, index)
    return {"format": 1, "animal": animal, "parts": parts, "index": index,
            "start": start, "end": end, "bytes": end-start+1,
            "archive_bytes": int(archive["size"]), "archive_checksum": archive["checksum"],
            "source": source_url(animal)}


def download_part(animal, archive, parts, index, out, *, opener=None, attempts=8, retry_wait=None):
    """Resume interrupted responses at the exact byte already written and hashed."""
    opener = urllib.request.urlopen if opener is None else opener
    retry_wait = time.sleep if retry_wait is None else retry_wait
    identity = part_identity(animal, archive, parts, index)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    temporary = out/"chunk.part"
    digest, written = hashlib.sha256(), 0
    with temporary.open("wb") as target:
        for attempt in range(attempts):
            start = identity["start"]+written
            request = urllib.request.Request(identity["source"], headers={
                "Range": f"bytes={start}-{identity['end']}", "Accept-Encoding": "identity",
                "User-Agent": "HippoReplayDynamics/1.0"})
            try:
                with opener(request, timeout=180) as response:
                    expected_range = f"bytes {start}-{identity['end']}/{identity['archive_bytes']}"
                    if response.status != 206 or response.headers.get("Content-Range", "").strip() != expected_range:
                        raise ValueError("Source did not return the exact requested HTTP range")
                    length = response.headers.get("Content-Length")
                    if length is not None and int(length) != identity["bytes"]-written:
                        raise ValueError("Source range Content-Length mismatch")
                    if response.headers.get("Content-Encoding", "identity").lower() != "identity":
                        raise ValueError("Unexpected source content encoding")
                    while True:
                        remaining = identity["bytes"]-written
                        block = response.read(min(BLOCK, remaining+1))
                        if not block:
                            break
                        if len(block) > remaining:
                            raise ValueError("Source range exceeded its declared bounds")
                        target.write(block)
                        digest.update(block)
                        written += len(block)
                    if written != identity["bytes"]:
                        raise EOFError("Truncated source range")
                break
            except (OSError, EOFError):
                if attempt+1 == attempts or written == identity["bytes"]:
                    raise
                print(f"Retrying part {index} at relative byte {written}", flush=True)
                retry_wait(min(8., 2.**attempt))
        else:
            raise OSError("Source range retries exhausted")
    if temporary.stat().st_size != identity["bytes"]:
        raise ValueError("Written shard size does not match the requested range")
    temporary.replace(out/"chunk.bin")
    manifest = {**identity, "sha256": digest.hexdigest()}
    (out/"chunk.json").write_text(json.dumps(manifest, indent=2, sort_keys=True)+"\n")
    print(json.dumps(manifest, sort_keys=True), flush=True)
    return manifest


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, message, headers, new_url):
        return None


def github_request(url, token):
    return urllib.request.Request(url, headers={"Authorization": f"Bearer {token}",
                                  "Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28",
                                  "User-Agent": "HippoReplayDynamics/1.0"})


def list_artifacts(repository, run_id, animal, parts, token):
    wanted = {f"archive-part-{animal}-{i}" for i in range(parts)}
    found = {}
    for page in range(1, 101):
        url = f"https://api.github.com/repos/{repository}/actions/runs/{run_id}/artifacts?per_page=100&page={page}"
        with urllib.request.urlopen(github_request(url, token), timeout=180) as response:
            batch = json.load(response)["artifacts"]
        for artifact in batch:
            name = artifact["name"]
            if name in wanted:
                if name in found or artifact.get("expired"):
                    raise ValueError("Duplicate or expired shard artifact")
                if artifact.get("workflow_run", {}).get("id", run_id) != run_id:
                    raise ValueError("Artifact belongs to another workflow run")
                found[name] = artifact
        if len(batch) < 100:
            break
    if set(found) != wanted:
        raise ValueError(f"Missing shard artifacts: {sorted(wanted-set(found))}")
    return [found[f"archive-part-{animal}-{i}"] for i in range(parts)]


def artifact_location(repository, artifact_id, token, *, redirect_opener=None):
    """Read the authenticated API redirect without forwarding its credentials."""
    redirect_opener = urllib.request.build_opener(NoRedirect()).open if redirect_opener is None else redirect_opener
    request = github_request(f"https://api.github.com/repos/{repository}/actions/artifacts/{artifact_id}/zip", token)
    try:
        with redirect_opener(request, timeout=180) as response:
            if response.status not in (302, 303, 307):
                raise ValueError("Expected an artifact download redirect")
            location = response.headers.get("Location", "")
    except urllib.error.HTTPError as error:
        if error.code not in (302, 303, 307):
            raise
        location = error.headers.get("Location", "")
        error.close()
    parsed = urllib.parse.urlsplit(location)
    if parsed.scheme != "https" or not parsed.netloc or parsed.username or parsed.password:
        raise ValueError("Unsafe or missing artifact download location")
    return location


def fetch_artifact(repository, artifact, token, path):
    if int(artifact.get("size_in_bytes", 0)) > MAX_ZIP_BYTES:
        raise ValueError("Shard ZIP exceeds the disk bound")
    url = artifact_location(repository, int(artifact["id"]), token)
    digest, size = hashlib.sha256(), 0
    # This is deliberately a fresh unsigned request to the blob URL.
    request = urllib.request.Request(url, headers={"User-Agent": "HippoReplayDynamics/1.0"})
    with urllib.request.urlopen(request, timeout=180) as response, Path(path).open("wb") as target:
        if response.status != 200:
            raise ValueError("Artifact blob response was not HTTP 200")
        while block := response.read(BLOCK):
            size += len(block)
            if size > MAX_ZIP_BYTES:
                raise ValueError("Shard ZIP exceeds the disk bound")
            digest.update(block)
            target.write(block)
    if artifact.get("size_in_bytes") is not None and size != int(artifact["size_in_bytes"]):
        raise ValueError("Truncated or oversized GitHub artifact ZIP")
    expected = artifact.get("digest")
    actual = "sha256:"+digest.hexdigest()
    if expected and expected != actual:
        raise ValueError("GitHub artifact ZIP digest mismatch")
    return {"id": artifact["id"], "name": artifact["name"], "zip_bytes": size, "zip_sha256": digest.hexdigest(),
            "github_digest_verified": bool(expected)}


class ShardReader:
    """One ZIP at a time; stream its member, validate it, delete it, then advance."""

    def __init__(self, animal, archive, artifacts, fetcher, *, temporary_root=None):
        self.animal, self.archive, self.artifacts, self.fetcher = animal, archive, artifacts, fetcher
        self.temporary = TemporaryDirectory(dir=temporary_root)
        self.zip_path = Path(self.temporary.name)/"current.zip"
        self.index, self.position, self.member_read = 0, 0, 0
        self.zip, self.member, self.manifest, self.digest = None, None, None, None
        self.provenance = []
        self.closed = False

    def _open(self):
        artifact = self.artifacts[self.index]
        fetched = self.fetcher(artifact, self.zip_path)
        if self.zip_path.stat().st_size > MAX_ZIP_BYTES:
            raise ValueError("Shard ZIP exceeds the disk bound")
        self.zip = zipfile.ZipFile(self.zip_path)
        if sorted(self.zip.namelist()) != ["chunk.bin", "chunk.json"]:
            raise ValueError("Unexpected shard ZIP members")
        if self.zip.getinfo("chunk.json").file_size > 65536:
            raise ValueError("Oversized shard manifest")
        manifest = json.loads(self.zip.read("chunk.json"))
        expected = part_identity(self.animal, self.archive, len(self.artifacts), self.index)
        if any(manifest.get(key) != value for key, value in expected.items()):
            raise ValueError("Shard identity, range, size or archive checksum mismatch")
        if not re.fullmatch(r"[0-9a-f]{64}", manifest.get("sha256", "")):
            raise ValueError("Invalid shard payload digest")
        if self.zip.getinfo("chunk.bin").file_size != expected["bytes"]:
            raise ValueError("Shard member size mismatch")
        self.manifest, self.digest, self.member_read = manifest, hashlib.sha256(), 0
        self.member = self.zip.open("chunk.bin")
        self.provenance.append({**fetched, "chunk": manifest})

    def _finish(self):
        if self.member_read != self.manifest["bytes"] or self.digest.hexdigest() != self.manifest["sha256"]:
            raise ValueError("Shard payload size or SHA256 mismatch")
        if self.member.read(1):
            raise ValueError("Unexpected trailing shard payload")
        self.member.close()
        self.zip.close()
        self.member, self.zip = None, None
        self.zip_path.unlink()
        self.index += 1

    def read(self, n=-1):
        if self.closed or not isinstance(n, int) or n < 0:
            raise ValueError("ShardReader requires an open stream and bounded reads")
        n = min(n, int(self.archive["size"])-self.position)
        chunks = []
        while n:
            if self.member is None:
                self._open()
            take = min(n, self.manifest["bytes"]-self.member_read)
            data = self.member.read(take)
            if not data:
                raise EOFError("Truncated shard payload")
            self.digest.update(data)
            self.member_read += len(data)
            self.position += len(data)
            chunks.append(data)
            n -= len(data)
            if self.member_read == self.manifest["bytes"]:
                self._finish()
        return b"".join(chunks)

    def close(self):
        if self.member is not None:
            self.member.close()
        if self.zip is not None:
            self.zip.close()
        self.temporary.cleanup()
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def combine(animal, run_id, parts, out):
    repository, token = os.environ.get("GITHUB_REPOSITORY", ""), os.environ.get("GITHUB_TOKEN", "")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repository) or not token or run_id < 1 or parts < 1:
        raise ValueError("Valid GITHUB_REPOSITORY, GITHUB_TOKEN and run ID are required")
    artifacts = list_artifacts(repository, run_id, animal, parts, token)
    readers = []

    def transport(url, archive):
        reader = ShardReader(animal, archive, artifacts, lambda item, path: fetch_artifact(repository, item, token, path))
        readers.append(reader)
        return reader

    extract(animal, Path(out), transport_factory=transport)
    provenance = {"animal": animal, "repository": repository, "run_id": run_id, "parts": parts,
                  "artifacts": readers[0].provenance}
    (Path(out)/"source-shards.json").write_text(json.dumps(provenance, indent=2, sort_keys=True)+"\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    download = sub.add_parser("download")
    reunion = sub.add_parser("combine")
    for parser in (download, reunion):
        parser.add_argument("--animal", choices=tuple(PREFIX), required=True)
        parser.add_argument("--parts", type=int, default=8)
        parser.add_argument("--out", type=Path, required=True)
    download.add_argument("--index", type=int, required=True)
    reunion.add_argument("--run-id", type=int, required=True)
    args = p.parse_args()
    if args.command == "download":
        with open_url(RECORD) as response:
            metadata = json.load(response)
        archive = next(f for f in metadata["files"] if f["key"] == args.animal+".tar.gz")
        download_part(args.animal, archive, args.parts, args.index, args.out)
    else:
        combine(args.animal, args.run_id, args.parts, args.out)


if __name__ == "__main__":
    main()
