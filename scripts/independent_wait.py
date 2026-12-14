"""Wait for a specific data artifact before a dependent Actions job."""

import argparse
import json
import os
import time
import urllib.request


def read(path):
    req = urllib.request.Request("https://api.github.com/repos/"+os.environ["GITHUB_REPOSITORY"]+path,
                                 headers={"Authorization": "Bearer "+os.environ["GITHUB_TOKEN"],
                                          "Accept": "application/vnd.github+json"})
    with urllib.request.urlopen(req,timeout=60) as response:
        return json.load(response)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=int)
    p.add_argument("artifact")
    a = p.parse_args()
    for attempt in range(165):
        artifacts = read(f"/actions/runs/{a.run}/artifacts?per_page=100")
        if any(r["name"] == a.artifact and not r["expired"] for r in artifacts["artifacts"]):
            print(a.artifact,"ready",flush=True)
            break
        run = read(f"/actions/runs/{a.run}")
        if run["status"] == "completed":
            raise RuntimeError("Data run completed without the requested artifact")
        if attempt % 3 == 0:
            print(a.artifact,"waiting for verified archive",flush=True)
        time.sleep(20)
    else:
        raise TimeoutError("Data artifact was not ready in 55 minutes")
