"""Inspect Frank-lab archive headers and compact MATLAB metadata in Actions."""

import argparse
import hashlib
import json
import re
import tarfile
import time
import urllib.request
from pathlib import Path

import numpy as np
from scipy.io import loadmat


def describe(x, depth=0):
    out = {"type": type(x).__name__}
    if isinstance(x, np.ndarray):
        out.update(shape=list(x.shape), dtype=str(x.dtype))
        if x.size and depth < 5:
            if x.dtype == object or x.dtype.names:
                out["samples"] = [describe(v, depth+1) for v in x.ravel()[:2]]
            elif x.size < 30:
                out["values"] = x.tolist()
            elif np.issubdtype(x.dtype, np.number):
                out["range"] = [float(np.nanmin(x)), float(np.nanmax(x))]
                if x.ndim == 2:
                    out["first_rows"] = x[:2].tolist()
    elif hasattr(x, "_fieldnames"):
        out["fields"] = {n: describe(getattr(x, n), depth+1) for n in x._fieldnames} if depth < 6 else x._fieldnames
    elif isinstance(x, (str, int, float)):
        out["value"] = x
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("animal")
    p.add_argument("--all", action="store_true")
    args = p.parse_args()
    root = Path("probe")
    root.mkdir(exist_ok=True)
    url = f"https://zenodo.org/records/5587779/files/{args.animal}.tar.gz?download=1"
    records, selected, report = [], [], {}
    request = urllib.request.Request(url, headers={"User-Agent": "HippoReplayDynamics/1.0"})
    with urllib.request.urlopen(request, timeout=180) as source, tarfile.open(fileobj=source, mode="r|gz") as archive:
        for i, member in enumerate(archive):
            records.append({"path": member.name, "bytes": member.size})
            print(member.name, member.size, flush=True)
            if member.isfile() and re.search(r"(spikes|pos|task|tetinfo|cellinfo|candripples)\d*\.mat$", member.name):
                content = archive.extractfile(member).read()
                path = root/Path(member.name).name
                path.write_bytes(content)
                selected.append({"name":path.name, "bytes":len(content), "sha256":hashlib.sha256(content).hexdigest()})
                data = loadmat(path, squeeze_me=True, struct_as_record=False)
                report[path.name] = {k:describe(v) for k,v in data.items() if not k.startswith("_")}
                (root/"schema.json").write_text(json.dumps(report,indent=2,default=str))
            (root/"members.json").write_text(json.dumps({"source":url,"members":records,"selected":selected},indent=2))
            if not args.all and (i >= 40 or time.monotonic() - started > 120):
                break


if __name__ == "__main__":
    started = time.monotonic()
    main()
