"""First deployment only. Transport sealed NY8 records, never worker settings."""

import base64
import json
import tempfile
from pathlib import Path

from checkpoint import safe
from foundation import M, START, Store, encode, now, require, sha, target
from verify import audit
from window import prefix

LIMIT = 6 * 1024 * 1024
ROOT = prefix(START)
ENTRY = f"{ROOT}/leg/{target(START)}"
PENDING = f"temp/{ROOT}/marks"


def eligible(key):
    return key == PENDING or safe(key)


def anchor(s):
    return sha(s.path(ENTRY).read_bytes())


def check_open(s, pinned):
    require(anchor(s) == pinned, "entry mismatch")
    days = audit(s)["sessions"]
    require(len(days) == 1, "initial session only")
    d = days[0]
    require(
        d["day"] == str(START)
        and d["current_code"]
        and d["legs"] == 1
        and d["paired_orders"] == 1
        and not d["closed"],
        "not the sealed first entry",
    )
    require(
        target(START) + 2 * M < now() < target(START, True) - 5 * M,
        "outside transfer window",
    )
    require(s.keys(ROOT + "/book") == [f"{ROOT}/book/{target(START)}"], "exit started")


def snapshot(s, pinned):
    with s.lock():
        check_open(s, pinned)
        files = {}
        for file in sorted(s.home.rglob("*.json.gz")):
            key = file.relative_to(s.home).as_posix()[:-8]
            if not eligible(key):
                continue
            require(
                not file.is_symlink() and s.home in file.resolve().parents,
                "external file",
            )
            s.get(key)
            files[key] = base64.b64encode(file.read_bytes()).decode("ascii")
        body = encode({"at": now(), "records": files})
        require(len(body) <= LIMIT, "oversize snapshot")
        return body


def install(dest, body, pinned):
    require(
        len(body) <= LIMIT and not dest.exists() and not dest.is_symlink(),
        "invalid target",
    )
    obj = json.loads(body)
    require(-5000 <= now() - obj["at"] < 90000, "stale snapshot")
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        s = Store(Path(tmp) / "stage")
        for key, raw in obj["records"].items():
            require(eligible(key), "unexpected record")
            p = s.path(key)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(base64.b64decode(raw, validate=True))
            s.get(key)
        check_open(s, pinned)
        receipt = {
            "accepted": now(),
            "source": obj["at"],
            "digest": sha(body),
            "records": len(obj["records"]),
        }
        s.put("handover", receipt)
        require(not dest.exists() and not dest.is_symlink(), "already initialized")
        s.home.rename(dest)
        return receipt
