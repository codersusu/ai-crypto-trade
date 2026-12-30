"""Manual, flat-only handoff. No keys, settings, live caches or external writes."""

from __future__ import annotations

import argparse
import json
import os
import re
import tempfile
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

from foundation import Store, Invalid, SPEC, encode, require, sha, now
from verify import audit

DOMAINS = {
    "identity",
    "bootstrap",
    "universe",
    "rank",
    "opening",
    "closes",
    "decision",
    "range",
    "start",
    "result",
    "session",
    "shadow",
    "revision",
}


def safe(key):
    return (
        re.fullmatch(r"[a-zA-Z0-9_-]+(?:/[a-zA-Z0-9_-]+)*", key)
        and key.split("/")[0] in DOMAINS
    )


def closed(s):
    check = audit(s)
    require(
        check["sessions"] and all(z["closed"] for z in check["sessions"]),
        "active or absent session",
    )
    require(len(s.keys("result")) == len(check["sessions"]), "result count")
    return check


def write(s, path):
    require(
        not path.exists() and s.home not in path.resolve().parents,
        "choose a new path outside the ledger",
    )
    with s.lock():
        checked = closed(s)
        hashes = {}
        with tempfile.TemporaryDirectory(dir=path.parent) as temp:
            bundle = Path(temp) / "bundle"
            with ZipFile(bundle, "x", compression=ZIP_STORED) as archive:
                for p in sorted(s.home.rglob("*.json.gz")):
                    k = p.relative_to(s.home).as_posix()[:-8]
                    if not safe(k):
                        continue
                    require(
                        not p.is_symlink() and s.home in p.resolve().parents,
                        "external input",
                    )
                    s.get(k)
                    raw = p.read_bytes()
                    hashes[k] = sha(raw)
                    archive.writestr(k + ".json.gz", raw)
                body = dict(
                    version=1, created=now(), spec=SPEC, files=hashes, summary=checked
                )
                archive.writestr("manifest.json", encode(body))
            os.link(bundle, path)
    return dict(
        records=len(hashes),
        sessions=len(checked["sessions"]),
        bytes=path.stat().st_size,
    )


def restore(path, dest):
    require(not dest.exists() and not dest.is_symlink(), "destination must not exist")
    with (
        tempfile.TemporaryDirectory(dir=dest.parent) as temp,
        ZipFile(path, "r") as archive,
    ):
        s = Store(Path(temp) / "stage")
        names = archive.namelist()
        require(
            len(names) == len(set(names)) and "manifest.json" in names,
            "manifest missing or duplicate",
        )
        plan = json.loads(archive.read("manifest.json"))
        require(plan["version"] == 1 and plan["spec"] == SPEC, "different experiment")
        require(
            set(names) == {"manifest.json"} | {k + ".json.gz" for k in plan["files"]},
            "extra or absent records",
        )
        for key, digest in plan["files"].items():
            require(safe(key), "invalid record path")
            raw = archive.read(key + ".json.gz")
            require(sha(raw) == digest, "file differs " + key)
            target = s.path(key)
            target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            with target.open("xb") as f:
                f.write(raw)
                f.flush()
                os.fsync(f.fileno())
            s.get(key)
        result = closed(s)
        if result != plan["summary"]:
            raise Invalid("replay or software differs; use the original release")
        require(not dest.exists(), "destination occupied")
        os.rename(s.home, dest)
        return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("save", "restore"))
    p.add_argument("--state", required=True, type=Path)
    p.add_argument("--file", required=True, type=Path)
    args = p.parse_args()
    if args.action == "save":
        require(args.state.is_dir(), "missing input")
        print(encode(write(Store(args.state), args.file)).decode())
    else:
        print(encode(restore(args.file, args.state)).decode())
