"""Extract compact Frank-lab files while hashing each complete public archive."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import tarfile
import threading
import time
import urllib.request
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PREFIX = {"Conley": "con", "Dudley": "dud", "Corriander": "Cor", "Bond": "bon", "Dave": "dav", "Chapati": "cha",
          "Frank": "fra", "Egypt": "egy", "Government": "gov"}
RECORD = "https://zenodo.org/api/records/5587779"
PAPER_COMMIT = "f2d2b3cc55968fe7d94d3109621b2772cdbb2c0a"
PAPER_BLOB = "5df3fa6968d5b65a2bc42fa84cdbbe9828214b8d"


def open_url(url):
    for attempt in range(5):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "HippoReplayDynamics/1.0"}), timeout=180)
        except OSError:
            if attempt == 4:
                raise
            time.sleep(3*(attempt+1))


class Hashed:
    def __init__(self, source):
        self.source = source
        self.digest = hashlib.md5()
        self.total = 0

    def read(self, n=-1):
        block = self.source.read(n)
        self.total += len(block)
        self.digest.update(block)
        return block


class RangeReader:
    """Ordered, bounded parallel HTTP ranges for one immutable archive.

    At most eight 8 MiB chunks are buffered or in flight. Returned bytes retain
    archive order and pass through the same complete-file MD5 and tar reader
    as a single HTTP stream. Responses that ignore or alter Range are rejected.
    """

    def __init__(self, url, size, *, workers=4, chunk_size=8*2**20,
                 prefetch=8, retries=5, opener=None, retry_wait=None):
        if not (isinstance(size, int) and size > 0 and 1 <= workers <= prefetch
                and chunk_size > 0 and prefetch > 0 and retries > 0):
            raise ValueError("Invalid parallel-range configuration")
        self.url, self.size, self.chunk_size = url, size, chunk_size
        self.prefetch, self.retries = prefetch, retries
        self.opener = urllib.request.urlopen if opener is None else opener
        self.retry_wait = time.sleep if retry_wait is None else retry_wait
        self.pool = ThreadPoolExecutor(max_workers=workers)
        self.stopped = threading.Event()
        self.pending, self.next_start = deque(), 0
        self.buffer, self.offset, self.position = b"", 0, 0
        self._fill()

    def _fill(self):
        # A current partially consumed chunk occupies one of the eight slots.
        slots = self.prefetch-int(self.offset < len(self.buffer))
        while len(self.pending) < slots and self.next_start < self.size:
            start = self.next_start
            stop = min(self.size, start+self.chunk_size)-1
            self.pending.append(self.pool.submit(self._fetch, start, stop))
            self.next_start = stop+1

    def _fetch(self, start, stop):
        expected = stop-start+1
        request = urllib.request.Request(self.url, headers={
            "User-Agent": "HippoReplayDynamics/1.0", "Accept-Encoding": "identity",
            "Range": f"bytes={start}-{stop}"})
        for attempt in range(self.retries):
            if self.stopped.is_set():
                raise OSError("Parallel range reader closed")
            try:
                with self.opener(request, timeout=180) as response:
                    if response.status != 206:
                        raise ValueError(f"Range response status {response.status}, expected 206")
                    wanted = f"bytes {start}-{stop}/{self.size}"
                    if response.headers.get("Content-Range", "").strip() != wanted:
                        raise ValueError(f"Range response mismatch: expected {wanted}")
                    declared = response.headers.get("Content-Length")
                    if declared is not None and int(declared) != expected:
                        raise ValueError("Range Content-Length mismatch")
                    if response.headers.get("Content-Encoding", "identity").lower() != "identity":
                        raise ValueError("Unexpected HTTP content encoding")
                    payload = bytearray()
                    while len(payload) <= expected:
                        if self.stopped.is_set():
                            raise OSError("Parallel range reader closed")
                        block = response.read(min(2**20, expected+1-len(payload)))
                        if not block:
                            break
                        payload.extend(block)
                    if len(payload) < expected:
                        raise EOFError(f"Truncated HTTP range {start}-{stop}")
                    if len(payload) > expected:
                        raise ValueError("Oversized HTTP range body")
                    return bytes(payload)
            except (OSError, EOFError):
                if attempt+1 == self.retries or self.stopped.is_set():
                    raise
                self.retry_wait(min(8., 2.**attempt))
        raise AssertionError("Unreachable range retry state")

    def read(self, n=-1):
        if self.stopped.is_set():
            raise ValueError("Read from closed parallel range reader")
        if n is None or n < 0:
            n = self.size-self.position
        n = min(n, self.size-self.position)
        chunks = []
        while n:
            if self.offset == len(self.buffer):
                self.buffer, self.offset = b"", 0
                self._fill()
                if not self.pending:
                    raise EOFError("Missing prefetched archive range")
                self.buffer = self.pending.popleft().result()
            take = min(n, len(self.buffer)-self.offset)
            chunks.append(self.buffer[self.offset:self.offset+take])
            self.offset += take
            self.position += take
            n -= take
        return b"".join(chunks)

    def close(self):
        self.stopped.set()
        self.pool.shutdown(wait=True, cancel_futures=True)
        self.pending.clear()
        self.buffer = b""

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def extract(animal, out, *, range_workers=0, transport_factory=None):
    metadata = json.load(open_url(RECORD))
    file = next(f for f in metadata["files"] if f["key"] == animal+".tar.gz")
    out.mkdir(exist_ok=True, parents=True)
    (out/"zenodo-file.json").write_text(json.dumps(file, indent=2)+"\n")
    records, members = [], []
    prefix = PREFIX[animal]
    pattern = re.compile(rf"^{prefix}(cellinfo|tetinfo|(?:pos|spikes|task|candripples|ripples)\d+)\.mat$")
    url = f"https://zenodo.org/records/5587779/files/{animal}.tar.gz?download=1"
    if transport_factory is not None and range_workers:
        raise ValueError("Choose one archive transport")
    transport = (transport_factory(url, file) if transport_factory is not None else
                 RangeReader(url, int(file["size"]), workers=range_workers) if range_workers else open_url(url))
    with transport as stream:
        source = Hashed(stream)
        with tarfile.open(fileobj=source, mode="r|gz", bufsize=2**20) as archive:
            for entry in archive:
                members.append({"path":entry.name,"bytes":entry.size})
                p = Path(entry.name)
                if entry.isfile() and len(p.parts) == 2 and pattern.fullmatch(p.name):
                    payload = archive.extractfile(entry).read()
                    if len(payload) != entry.size:
                        raise OSError("truncated member")
                    (out/p.name).write_bytes(payload)
                    records.append({"path":p.name,"bytes":len(payload),"sha256":hashlib.sha256(payload).hexdigest()})
                    print(p.name, len(payload), "downloaded MB", round(source.total/1e6), flush=True)
        while source.read(2**20):
            pass
        if source.total != file["size"] or "md5:"+source.digest.hexdigest() != file["checksum"]:
            raise ValueError("archive integrity check failed")
    (out/"source.json").write_text(json.dumps({"animal":animal,"url":url,"record":RECORD,"checksum":file["checksum"],
                                              "bytes":file["size"],"files":records,"members":members,
                                              "range_workers":range_workers},indent=2)+"\n")
    print(animal, "archive verified", len(records), "compact files", source.total, flush=True)


def paper(out):
    import pandas as pd
    out.mkdir(parents=True, exist_ok=True)
    url = f"https://raw.githubusercontent.com/Eden-Kramer-Lab/replay_trajectory_paper/{PAPER_COMMIT}/Processed-Data/replay_info_80.csv"
    data = open_url(url).read()
    digest = hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()
    if digest != PAPER_BLOB:
        raise ValueError("different published ripple file")
    path = out/"replay_info_80.csv"
    path.write_bytes(data)
    (out/"paper-source.json").write_text(json.dumps({"url":url,"git_blob":digest,"sha256":hashlib.sha256(data).hexdigest(),
                                                   "bytes":len(data)},indent=2)+"\n")
    frame = pd.read_csv(path)
    print(frame.columns.tolist(), flush=True)
    print(frame.iloc[:2].to_string(), flush=True)
    keep = [c for c in frame if any(k in c.lower() for k in ("animal", "day", "epoch", "time", "duration", "tetrode", "actual_speed"))]
    frame[keep].to_csv(out/"ripple_metadata.csv",index=False)
    print(frame[keep].describe(include="all").to_string(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("animal",choices=[*PREFIX,"paper"])
    p.add_argument("--out",type=Path,default=Path("data"))
    p.add_argument("--range-workers",type=int,default=0,choices=range(9),
                   help="Opt into checked parallel HTTP ranges (4 recommended); 0 keeps one stream")
    a = p.parse_args()
    paper(a.out) if a.animal == "paper" else extract(a.animal,a.out,range_workers=a.range_workers)
