"""Extract compact Frank-lab files while hashing each complete public archive."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import tarfile
import time
import urllib.request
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


def extract(animal, out):
    metadata = json.load(open_url(RECORD))
    file = next(f for f in metadata["files"] if f["key"] == animal+".tar.gz")
    out.mkdir(exist_ok=True, parents=True)
    (out/"zenodo-file.json").write_text(json.dumps(file, indent=2)+"\n")
    records, members = [], []
    prefix = PREFIX[animal]
    pattern = re.compile(rf"^{prefix}(cellinfo|tetinfo|(?:pos|spikes|task|candripples|ripples)\d+)\.mat$")
    url = f"https://zenodo.org/records/5587779/files/{animal}.tar.gz?download=1"
    with open_url(url) as stream:
        source = Hashed(stream)
        with tarfile.open(fileobj=source, mode="r|gz", bufsize=2**20) as archive:
            for entry in archive:
                members.append({"path":entry.name,"bytes":entry.size})
                p = Path(entry.name)
                if entry.isfile() and len(p.parts) == 2 and pattern.fullmatch(p.name):
                    payload = archive.extractfile(entry).read()
                    if len(payload) != entry.size:
                        raise IOError("truncated member")
                    (out/p.name).write_bytes(payload)
                    records.append({"path":p.name,"bytes":len(payload),"sha256":hashlib.sha256(payload).hexdigest()})
                    print(p.name, len(payload), "downloaded MB", round(source.total/1e6), flush=True)
        while source.read(2**20):
            pass
        if source.total != file["size"] or "md5:"+source.digest.hexdigest() != file["checksum"]:
            raise ValueError("archive integrity check failed")
    (out/"source.json").write_text(json.dumps({"animal":animal,"url":url,"record":RECORD,"checksum":file["checksum"],
                                              "bytes":file["size"],"files":records,"members":members},indent=2)+"\n")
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
    a = p.parse_args()
    paper(a.out) if a.animal == "paper" else extract(a.animal,a.out)
