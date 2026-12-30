"""Independent state directory and immutable input ledger for the NY8 observer."""

from __future__ import annotations

import contextlib
import fcntl
import gzip
import hashlib
import json
import math
import os
import re
import secrets
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent
UTC = timezone.utc
D = 86_400_000
M = 60_000
SPEC = "904b81a5e6a32abfd78c424fdf2a67b64b62de7ccadfdf886081fd02252bf05a"
DOC = "cc174ed3ff622b93c2ff3a13e88bb42a305361f9a39255921eb102f181f3bb6b"


class Invalid(RuntimeError):
    """Stop instead of silently substituting missing evidence."""


def require(cond, label):
    if not cond:
        raise Invalid(label)


def sha(body):
    return hashlib.sha256(body).hexdigest()


def encode(obj):
    return json.dumps(
        obj, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":")
    ).encode()


def frozen():
    content = (ROOT / "freeze.json").read_bytes()
    require(
        sha(content) == SPEC and sha((ROOT / "PROTOCOL.md").read_bytes()) == DOC,
        "frozen files changed",
    )
    return json.loads(content)


F = frozen()
NY = ZoneInfo(F["zone"])
MAJORS = tuple(F["majors"])
START = date.fromisoformat(F["first_day"])


def now():
    return time.time_ns() // 1_000_000


def stamp(ms):
    return (
        datetime.fromtimestamp(ms / 1000, UTC)
        .isoformat(timespec="milliseconds")
        .replace("+00:00", "Z")
    )


def session(ms):
    return datetime.fromtimestamp(ms / 1000, NY).date()


def midnight(day):
    return int(datetime(day.year, day.month, day.day, tzinfo=UTC).timestamp() * 1000)


def decision(day):
    return int(
        datetime.combine(
            day, datetime.strptime(F["clock"], "%H:%M").time(), tzinfo=NY
        ).timestamp()
        * 1000
    )


def target(day, out=False):
    return decision(day) + (F["entry_minutes"] + out * F["hold_minutes"]) * M


def weekdays(end, n):
    days = []
    while len(days) < n:
        end -= timedelta(days=1)
        if end.weekday() in F["weekdays"]:
            days.append(end)
    return list(reversed(days))


def money(v):
    x = float(v)
    require(math.isfinite(x) and x > 0, "invalid positive number")
    return x


class Store:
    """Write once. Atomic, fsynced, checksummed records. No shared daily state."""

    def __init__(self, path):
        self.home = Path(path).expanduser().resolve()
        self.home.mkdir(parents=True, exist_ok=True, mode=0o700)

    @contextlib.contextmanager
    def lock(self):
        with (self.home / "ny8.lock").open("a+") as f:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as ex:
                raise Invalid("another NY8 process owns this state") from ex
            yield

    def path(self, name):
        require(
            bool(re.fullmatch(r"[a-zA-Z0-9_/-]+", name)) and not name.startswith("/"),
            "unsafe key",
        )
        return self.home / (name + ".json.gz")

    def get(self, name):
        try:
            raw = gzip.decompress(self.path(name).read_bytes())
        except FileNotFoundError:
            return None
        check, body = raw.split(b"\n", 1)
        require(sha(body).encode() == check, "record checksum " + name)
        record = json.loads(body)
        require(
            record["key"] == name and record["spec"] == SPEC, "record mismatch " + name
        )
        return record["value"]

    def put(self, name, value, replace=False):
        # Only transient heartbeat or a work-in-progress cache is replaceable.
        if replace:
            require(
                name in {"health", "status", "live_mark", "progress"}
                or name.startswith("temp/"),
                "immutable " + name,
            )
        dest = self.path(name)
        dest.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        content = encode(dict(key=name, spec=SPEC, at=now(), value=value))
        raw = gzip.compress(
            sha(content).encode() + b"\n" + content, compresslevel=3, mtime=0
        )
        temp = dest.parent / ("." + dest.name + "-" + secrets.token_hex(5))
        with temp.open("xb") as f:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        if replace:
            os.replace(temp, dest)
        else:
            try:
                os.link(temp, dest)
            finally:
                temp.unlink()
        fd = os.open(dest.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
        return value

    def keys(self, prefix):
        d = self.path(prefix + "/index").parent
        return sorted(
            str(p.relative_to(self.home))[:-8]
            for p in d.glob("*.json.gz")
            if not p.name.startswith(".")
        )

    def status(self, stage, **extra):
        data = dict(stage=stage, time=stamp(now()), spec=SPEC, **extra)
        self.put("health", data, replace=True)
        print(encode(data).decode(), flush=True)
