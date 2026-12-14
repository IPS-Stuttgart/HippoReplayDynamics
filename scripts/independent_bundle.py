"""Pack, verify and safely restore the nine-animal processed input artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import stat
import zipfile
from pathlib import Path, PurePosixPath

FORMAT = "hipporeplay-independent-processed-inputs-v1"
ZIP_NAME = "processed_inputs.zip"
ANIMALS = ("Bond", "Chapati", "Conley", "Corriander", "Dave", "Dudley", "Egypt", "Frank", "Government")
CANONICAL = {f"{kind}-{animal}" for kind in ("prepared", "validation") for animal in ANIMALS}
TIMESTAMP = (1980, 1, 1, 0, 0, 0)


def file_record(path):
    digest, size = hashlib.sha256(), 0
    with Path(path).open("rb") as stream:
        while chunk := stream.read(2**20):
            digest.update(chunk)
            size += len(chunk)
    return {"bytes": size, "sha256": digest.hexdigest()}


def safe_name(name):
    if not isinstance(name, str) or not name or "\\" in name or "\0" in name or ":" in name:
        raise ValueError(f"Unsafe bundle path: {name!r}")
    path = PurePosixPath(name)
    if not path.parts or path.is_absolute() or path.as_posix() != name or any(part in (".", "..") for part in path.parts):
        raise ValueError(f"Unsafe bundle path: {name!r}")
    if path.parts[0] not in CANONICAL:
        raise ValueError(f"Noncanonical artifact path: {name}")
    return path


def input_tree(root):
    root = Path(root)
    if root.is_symlink() or not root.is_dir():
        raise ValueError("Inputs must be a directory, not a symlink")
    directories, files = set(), {}
    for name in sorted(CANONICAL):
        artifact = root/name
        if artifact.is_symlink() or not artifact.is_dir():
            raise ValueError(f"Missing canonical artifact directory or symlink: {artifact}")
        directories.add(name)
        for path in sorted(artifact.rglob("*")):
            relative = path.relative_to(root).as_posix()
            safe_name(relative)
            if path.is_symlink():
                raise ValueError(f"Symlinks are not allowed: {relative}")
            if path.is_dir():
                directories.add(relative)
            elif path.is_file():
                files[relative] = path
            else:
                raise ValueError(f"Unsupported filesystem entry: {relative}")
    return sorted(directories), files


def zip_info(name, directory=False):
    info = zipfile.ZipInfo(name+("/" if directory else ""), TIMESTAMP)
    info.create_system = 3
    mode = stat.S_IFDIR | 0o755 if directory else stat.S_IFREG | 0o644
    info.external_attr = mode << 16
    if directory:
        info.external_attr |= 0x10
    return info


def pack(inputs, out, run_id, commit):
    if run_id < 1 or not re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", commit):
        raise ValueError("A positive workflow run ID and full lowercase commit SHA are required")
    directories, paths = input_tree(inputs)
    out = Path(out)
    if out.is_symlink():
        raise ValueError("Bundle destination must not be a symlink")
    out.mkdir(parents=True, exist_ok=True)
    temporary = out/(ZIP_NAME+".tmp")
    if temporary.is_symlink() or (out/ZIP_NAME).is_symlink() or (out/"bundle.json").is_symlink():
        raise ValueError("Bundle output files must not be symlinks")
    records = {}
    entries = [(name+"/", True) for name in directories]+[(name, False) for name in paths]
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for name, directory in sorted(entries):
            if directory:
                archive.writestr(zip_info(name[:-1], True), b"", compress_type=zipfile.ZIP_STORED)
            else:
                payload = paths[name].read_bytes()
                records[name] = {"bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}
                archive.writestr(zip_info(name), payload, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    temporary.replace(out/ZIP_NAME)
    record = file_record(out/ZIP_NAME)
    manifest = {"format": FORMAT, "run_id": run_id, "commit": commit, "zip_name": ZIP_NAME,
                "zip_bytes": record["bytes"], "zip_sha256": record["sha256"],
                "directories": directories, "files": records}
    (out/"bundle.json").write_text(json.dumps(manifest, indent=2, sort_keys=True)+"\n")
    return manifest


def inspect_bundle(bundle):
    bundle = Path(bundle)
    if bundle.is_symlink() or (bundle/"bundle.json").is_symlink() or (bundle/ZIP_NAME).is_symlink():
        raise ValueError("Bundle files must not be symlinks")
    manifest = json.loads((bundle/"bundle.json").read_text())
    if manifest.get("format") != FORMAT or manifest.get("zip_name") != ZIP_NAME:
        raise ValueError("Unrecognized bundle format")
    if (type(manifest.get("run_id")) is not int or manifest["run_id"] < 1
            or not re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", manifest.get("commit", ""))):
        raise ValueError("Invalid bundle source run or commit")
    record = file_record(bundle/ZIP_NAME)
    if record != {"bytes": manifest["zip_bytes"], "sha256": manifest["zip_sha256"]}:
        raise ValueError("Bundle ZIP size or SHA256 mismatch")
    directories, files = manifest["directories"], manifest["files"]
    if not isinstance(directories, list) or not isinstance(files, dict) or len(set(directories)) != len(directories):
        raise ValueError("Invalid bundle membership manifest")
    if not CANONICAL.issubset(directories) or set(directories) & set(files):
        raise ValueError("Missing canonical artifact directories or conflicting entries")
    for name in [*directories, *files]:
        path = safe_name(name)
        for parent in path.parents:
            if parent.as_posix() != "." and parent.as_posix() not in directories:
                raise ValueError(f"Undeclared parent directory: {name}")
    expected_names = {name+"/" for name in directories} | set(files)
    with zipfile.ZipFile(bundle/ZIP_NAME) as archive:
        names = archive.namelist()
        if len(set(names)) != len(names) or set(names) != expected_names:
            raise ValueError("Bundle ZIP membership differs from manifest")
        for info in archive.infolist():
            mode = info.external_attr >> 16
            if stat.S_ISLNK(mode):
                raise ValueError("Bundle ZIP contains a symlink")
            if info.is_dir():
                if info.file_size:
                    raise ValueError("Directory member contains data")
                continue
            expected = files[info.filename]
            if (not isinstance(expected.get("bytes"), int) or expected["bytes"] < 0
                    or not re.fullmatch(r"[0-9a-f]{64}", expected.get("sha256", ""))
                    or info.file_size != expected["bytes"]):
                raise ValueError(f"Invalid file manifest or ZIP size: {info.filename}")
            digest, size = hashlib.sha256(), 0
            with archive.open(info) as stream:
                while chunk := stream.read(2**20):
                    digest.update(chunk)
                    size += len(chunk)
                    if size > expected["bytes"]:
                        raise ValueError("Bundle member exceeded its declared size")
            if size != expected["bytes"] or digest.hexdigest() != expected["sha256"]:
                raise ValueError(f"Bundle member integrity failure: {info.filename}")
    return manifest


def verify_tree(inputs, manifest):
    directories, paths = input_tree(inputs)
    if set(directories) != set(manifest["directories"]) or set(paths) != set(manifest["files"]):
        raise ValueError("Canonical input tree membership differs from bundle")
    for name, path in paths.items():
        if file_record(path) != manifest["files"][name]:
            raise ValueError(f"Canonical input file differs from bundle: {name}")


def unpack(bundle, out):
    manifest = inspect_bundle(bundle)
    out = Path(out)
    if out.is_symlink() or (out.exists() and (not out.is_dir() or any(out.iterdir()))):
        raise ValueError("Unpack destination must be absent or an empty directory")
    out.mkdir(parents=True, exist_ok=True)
    for name in sorted(manifest["directories"], key=lambda value: (len(PurePosixPath(value).parts), value)):
        (out/name).mkdir()
    with zipfile.ZipFile(Path(bundle)/ZIP_NAME) as archive:
        for name in sorted(manifest["files"]):
            with archive.open(name) as source, (out/name).open("xb") as target:
                shutil.copyfileobj(source, target, length=2**20)
    verify_tree(out, manifest)
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    create = sub.add_parser("pack")
    create.add_argument("--inputs", type=Path, required=True)
    create.add_argument("--out", type=Path, required=True)
    create.add_argument("--run-id", type=int, required=True)
    create.add_argument("--commit", required=True)
    check = sub.add_parser("verify")
    check.add_argument("--inputs", type=Path, required=True)
    check.add_argument("--bundle", type=Path, required=True)
    restore = sub.add_parser("unpack")
    restore.add_argument("--bundle", type=Path, required=True)
    restore.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.command == "pack":
        manifest = pack(args.inputs, args.out, args.run_id, args.commit)
    elif args.command == "verify":
        manifest = inspect_bundle(args.bundle)
        verify_tree(args.inputs, manifest)
    else:
        manifest = unpack(args.bundle, args.out)
    print(json.dumps({"command": args.command, "files": len(manifest["files"]),
                      "directories": len(manifest["directories"]), "zip_bytes": manifest["zip_bytes"],
                      "zip_sha256": manifest["zip_sha256"], "run_id": manifest["run_id"], "commit": manifest["commit"]}, sort_keys=True))


if __name__ == "__main__":
    main()
