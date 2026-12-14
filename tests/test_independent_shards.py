"""Offline checks for continuous ranges and the bounded shard reunion path."""

import hashlib
import io
import json
import re
import tarfile
import unittest
import urllib.error
import zipfile
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from scripts.independent_download import extract
from scripts.independent_shards import (
    ShardReader,
    artifact_location,
    bounds,
    download_part,
    fetch_artifact,
    part_identity,
)


class Response(io.BytesIO):
    def __init__(self, data, status, headers):
        super().__init__(data)
        self.status, self.headers = status, headers

    def read(self, n=-1):
        # Legal partial socket reads exercise the accumulation paths.
        return super().read(min(n, 3) if n >= 0 else 3)


def archive(data):
    return {"size": len(data), "checksum": "md5:"+hashlib.md5(data).hexdigest()}


def zipped(data, parts, index, change=None):
    metadata = part_identity("Government", archive(data), parts, index)
    payload = data[metadata["start"]:metadata["end"]+1]
    metadata["sha256"] = hashlib.sha256(payload).hexdigest()
    if change:
        change(metadata)
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as z:
        z.writestr("chunk.bin", payload)
        z.writestr("chunk.json", json.dumps(metadata))
    return stream.getvalue()


class TestShards(unittest.TestCase):
    def test_partition_has_no_overlap_or_gap(self):
        intervals = [bounds(101, 8, index) for index in range(8)]
        self.assertEqual(intervals[0][0], 0)
        self.assertEqual(intervals[-1][1], 100)
        self.assertTrue(all(b[0] == a[1]+1 for a, b in pairwise(intervals)))
        self.assertEqual(sum(end-start+1 for start, end in intervals), 101)
        with self.assertRaises(ValueError):
            bounds(101, 8, 8)

    def test_continuous_range_resumes_exact_truncated_offset(self):
        data, requests = bytes(range(101)), []

        def source(request, timeout):
            match = re.fullmatch(r"bytes=(\d+)-(\d+)", request.get_header("Range"))
            start, end = map(int, match.groups())
            requests.append((start, end))
            body = data[start:end+1]
            if len(requests) == 1:
                body = body[:5]
            return Response(body, 206, {"Content-Range": f"bytes {start}-{end}/{len(data)}",
                                       "Content-Length": str(end-start+1)})

        with TemporaryDirectory() as directory:
            meta = download_part("Government", archive(data), 8, 3, directory, opener=source, retry_wait=lambda _: None)
            start, end = bounds(len(data), 8, 3)
            self.assertEqual(requests, [(start, end), (start+5, end)])
            self.assertEqual((Path(directory)/"chunk.bin").read_bytes(), data[start:end+1])
            self.assertEqual(meta["sha256"], hashlib.sha256(data[start:end+1]).hexdigest())
            self.assertFalse((Path(directory)/"chunk.part").exists())

    def test_source_range_mismatch_rejected(self):
        def source(request, timeout):
            return Response(b"abcdef", 200, {"Content-Range": "bytes 0-5/6"})

        with TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                download_part("Government", archive(b"abcdef"), 1, 0, directory, opener=source)
            self.assertFalse((Path(directory)/"chunk.json").exists())

    def test_ordered_reunion_deletes_previous_zip(self):
        data, parts = bytes(range(113)), 8
        artifacts = [{"index": i} for i in range(parts)]
        visited = []

        def fetch(item, path):
            self.assertFalse(path.exists())
            self.assertEqual(list(path.parent.iterdir()), [])
            visited.append(item["index"])
            path.write_bytes(zipped(data, parts, item["index"]))
            return {"id": item["index"]}

        with ShardReader("Government", archive(data), artifacts, fetch) as reader:
            output = b""
            while block := reader.read(19):
                output += block
            self.assertEqual(output, data)
            self.assertEqual(reader.read(19), b"")
            self.assertEqual(len(reader.provenance), parts)
            self.assertFalse(reader.zip_path.exists())
        self.assertEqual(visited, list(range(parts)))

    def test_bad_shard_identity_and_payload_digest_rejected(self):
        for mutate in [lambda m: m.update(start=1), lambda m: m.update(sha256="0"*64)]:
            with self.subTest(mutate=mutate):
                def fetch(item, path, mutate=mutate):
                    path.write_bytes(zipped(b"abcdef", 1, 0, mutate))
                    return {}
                with ShardReader("Government", archive(b"abcdef"), [{}], fetch) as reader, self.assertRaises(ValueError):
                    reader.read(6)

    def test_redirect_credentials_not_forwarded_and_zip_digest_checked(self):
        calls = []

        def redirect(request, timeout):
            calls.append(request)
            raise urllib.error.HTTPError(request.full_url, 302, "Found", {"Location": "https://blob.example/shard?sig=x"}, None)

        location = artifact_location("owner/repo", 123, "secret", redirect_opener=redirect)
        self.assertEqual(location, "https://blob.example/shard?sig=x")
        self.assertEqual(calls[0].get_header("Authorization"), "Bearer secret")
        payload = b"zip-shaped-test-payload"
        metadata = {"id": 123, "name": "part", "size_in_bytes": len(payload),
                    "digest": "sha256:"+hashlib.sha256(payload).hexdigest()}

        def unsigned(request, timeout):
            self.assertIsNone(request.get_header("Authorization"))
            self.assertEqual(request.full_url, location)
            return Response(payload, 200, {})

        with TemporaryDirectory() as directory, patch("scripts.independent_shards.artifact_location", return_value=location), patch("scripts.independent_shards.urllib.request.urlopen", side_effect=unsigned):
            path = Path(directory)/"one.zip"
            self.assertTrue(fetch_artifact("owner/repo", metadata, "secret", path)["github_digest_verified"])
            metadata["digest"] = "sha256:"+"0"*64
            with self.assertRaisesRegex(ValueError, "ZIP digest mismatch"):
                fetch_artifact("owner/repo", metadata, "secret", path)

    def test_shared_extraction_keeps_complete_archive_md5_verification(self):
        stream = io.BytesIO()
        with tarfile.open(fileobj=stream, mode="w:gz") as target:
            for name, payload in (("Government/govpos01.mat", b"compact MAT data"),
                                  ("Government/EEG/goveeg01-1-01.mat", b"omitted EEG")):
                info = tarfile.TarInfo(name)
                info.size = len(payload)
                target.addfile(info, io.BytesIO(payload))
        data, parts = stream.getvalue(), 8
        for bad_md5 in (False, True):
            with self.subTest(bad_md5=bad_md5), TemporaryDirectory() as directory:
                meta = {"key": "Government.tar.gz", **archive(data)}
                if bad_md5:
                    meta["checksum"] = "md5:"+"0"*32

                def fetch(item, path, meta=meta):
                    path.write_bytes(zipped(data, parts, item["index"], lambda m: m.update(archive_checksum=meta["checksum"])))
                    return {}

                def transport(url, source_meta):
                    return ShardReader("Government", source_meta, [{"index": i} for i in range(parts)], fetch)

                response = io.BytesIO(json.dumps({"files": [meta]}).encode())
                with patch("scripts.independent_download.open_url", return_value=response):
                    if bad_md5:
                        with self.assertRaisesRegex(ValueError, "archive integrity check failed"):
                            extract("Government", Path(directory), transport_factory=transport)
                        self.assertFalse((Path(directory)/"source.json").exists())
                    else:
                        extract("Government", Path(directory), transport_factory=transport)
                        self.assertEqual((Path(directory)/"govpos01.mat").read_bytes(), b"compact MAT data")
                        source = json.loads((Path(directory)/"source.json").read_text())
                        self.assertEqual(source["checksum"], archive(data)["checksum"])
                        self.assertEqual(len(source["files"]), 1)


if __name__ == "__main__":
    unittest.main()
