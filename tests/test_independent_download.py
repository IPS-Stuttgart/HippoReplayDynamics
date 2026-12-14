"""Offline transport checks for ordered, bounded, verified HTTP ranges."""

import hashlib
import io
import re
import tarfile
import threading
import unittest
from collections import Counter

from scripts.independent_download import Hashed, RangeReader


class Response:
    def __init__(self, data, start, stop, total, *, status=206, content_range=None):
        self.data, self.offset = data, 0
        self.status = status
        self.headers = {"Content-Range": content_range or f"bytes {start}-{stop}/{total}",
                        "Content-Length": str(stop-start+1)}

    def read(self, n):
        # A transport may return short reads without reaching EOF.
        piece = self.data[self.offset:self.offset+min(n, 3)]
        self.offset += len(piece)
        return piece

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class Server:
    def __init__(self, data, mutate=None):
        self.data, self.mutate = data, mutate
        self.requests, self.attempts = [], Counter()
        self.lock, self.eight = threading.Lock(), threading.Event()

    def __call__(self, request, timeout):
        match = re.fullmatch(r"bytes=(\d+)-(\d+)", request.get_header("Range"))
        if match is None:
            raise AssertionError("Missing or invalid request range")
        start, stop = map(int, match.groups())
        if not (0 <= start <= stop < len(self.data)):
            raise AssertionError("Requested bytes outside archive")
        with self.lock:
            self.requests.append((start, stop))
            self.attempts[start] += 1
            attempt = self.attempts[start]
            if len(self.requests) == 8:
                self.eight.set()
        response = Response(self.data[start:stop+1], start, stop, len(self.data))
        if self.mutate:
            self.mutate(response, start, attempt)
        return response


class TestParallelRanges(unittest.TestCase):
    def test_order_short_reads_final_range_and_prefetch_bound(self):
        data = bytes(range(251))*9
        second = threading.Event()
        completed = []

        def finish_out_of_order(response, start, attempt):
            if start == 0:
                self.assertTrue(second.wait(2))
            elif start == 64:
                second.set()
            completed.append(start)

        server = Server(data, finish_out_of_order)
        with RangeReader("https://example.test/data", len(data), workers=4,
                         chunk_size=64, opener=server) as reader:
            self.assertTrue(server.eight.wait(2))
            self.assertEqual(len(server.requests), 8)
            output = reader.read(1)
            self.assertEqual(len(server.requests), 8)
            output += reader.read(63)
            self.assertEqual(len(server.requests), 8)
            while part := reader.read(71):
                output += part
            self.assertEqual(output, data)
            self.assertEqual(reader.read(1), b"")
        self.assertLess(completed.index(64), completed.index(0))
        self.assertEqual(sorted(server.requests), [(s, min(len(data)-1, s+63)) for s in range(0, len(data), 64)])

    def test_bad_status_metadata_and_oversized_body_rejected(self):
        changes = [lambda r: setattr(r, "status", 200),
                   lambda r: r.headers.update({"Content-Range": "bytes 0-5/99"}),
                   lambda r: r.headers.update({"Content-Length": "99"}),
                   lambda r: setattr(r, "data", r.data+b"X")]
        for change in changes:
            with self.subTest(change=change):
                server = Server(b"abcdef", lambda r, s, a: change(r))
                with RangeReader("https://example.test/data", 6, workers=1, chunk_size=8, opener=server) as reader:
                    with self.assertRaises(ValueError):
                        reader.read()

    def test_truncated_chunk_retries_without_duplicating_bytes(self):
        def truncate_first(response, start, attempt):
            if attempt == 1:
                response.data = response.data[:-1]

        server = Server(b"abcdef", truncate_first)
        with RangeReader("https://example.test/data", 6, workers=1, chunk_size=8,
                         opener=server, retry_wait=lambda _: None) as reader:
            self.assertEqual(reader.read(), b"abcdef")
        self.assertEqual(server.attempts[0], 2)
        server = Server(b"abcdef", lambda r, s, a: setattr(r, "data", r.data[:-1]))
        with RangeReader("https://example.test/data", 6, workers=1, chunk_size=8,
                         opener=server, retries=2, retry_wait=lambda _: None) as reader:
            with self.assertRaises(EOFError):
                reader.read()
        self.assertEqual(server.attempts[0], 2)

    def test_existing_tar_and_whole_archive_hash_path(self):
        archive = io.BytesIO()
        with tarfile.open(fileobj=archive, mode="w:gz") as target:
            for name, payload in (("animal/a.mat", b"abc"*900), ("animal/b.mat", b"xyz"*1300)):
                info = tarfile.TarInfo(name)
                info.size = len(payload)
                target.addfile(info, io.BytesIO(payload))
        data = archive.getvalue()
        server = Server(data)
        with RangeReader("https://example.test/data", len(data), workers=4, chunk_size=31, opener=server) as reader:
            hashed = Hashed(reader)
            with tarfile.open(fileobj=hashed, mode="r|gz", bufsize=512) as source:
                names = [(entry.name, source.extractfile(entry).read()) for entry in source]
            while hashed.read(512):
                pass
            self.assertEqual(hashed.total, len(data))
            self.assertEqual(hashed.digest.hexdigest(), hashlib.md5(data).hexdigest())
        self.assertEqual(names, [("animal/a.mat", b"abc"*900), ("animal/b.mat", b"xyz"*1300)])


if __name__ == "__main__":
    unittest.main()
