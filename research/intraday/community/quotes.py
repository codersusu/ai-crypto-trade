"""Replay streamed public quote days into time-indexed snapshots.

The check shows whether vendor bytes and implementation match. It cannot
establish actual order priority. Raw exchange messages are never committed.
"""

from __future__ import annotations

import argparse
import csv
from datetime import date, timedelta
from email.utils import parsedate_to_datetime
import hashlib
import json
from pathlib import Path
import shutil
import subprocess as sp
import tempfile
import time
import urllib.error
import urllib.request
import numpy as np
import zstandard as zstd

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "cache"
OUT = CACHE / "quotes"
V1 = ROOT.parent
D0 = date(2021, 1, 1)
D1 = date(2026, 12, 1)
V0, VEND = date(2023, 5, 16), date(2024, 3, 31)
HISTORY = "https://data.binance.vision/data/futures/um/"
FREE = "https://datasets.tardis.dev/v1/binance-futures/"
ANCHORS = ("BTCUSDT", "ETHUSDT")
WIDTH = 62
DELAYS = np.r_[0, 100, 500, np.arange(1, 60) * 1000]
assert len(DELAYS) == WIDTH
DAY = 86_400_000


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def compile_tool(name):
    src = ROOT / f"{name}.cpp"
    CACHE.mkdir(exist_ok=True, parents=True)
    binary = CACHE / (name + "_" + sha(src)[:12])
    if not binary.exists():
        sp.run(
            [
                "g++",
                "-std=c++17",
                "-Wall",
                "-Wextra",
                "-O3",
                "-o",
                str(binary),
                str(src),
            ],
            check=True,
        )
    return binary


def epoch_ms(d):
    return (d - date(1970, 1, 1)).days * DAY


def cal(a, b):
    for i in range((b - a).days):
        yield a + timedelta(days=i)


def targets(provider):
    if provider == "um":
        for d in cal(V0, VEND):
            for j, s in enumerate(ANCHORS):
                yield d, s, j + 1
    elif provider == "td":
        for d in cal(D0, D1):
            if d.day == 1:
                for j, s in enumerate(ANCHORS):
                    yield d, s, j + 1
    elif provider == "rank":
        for table in ("book_days", "book_extension"):
            with (V1 / f"tables/{table}.csv").open() as f:
                for r in csv.DictReader(f):
                    yield date.fromisoformat(r["day"][:10]), r["symbol"], int(r["rank"])
    else:
        raise ValueError(provider)


def rate_delay(header, attempt, now):
    """Honor Retry-After or use a conservative backoff when it is absent."""
    minimum = 60 * 2**attempt
    if not header:
        return minimum
    try:
        wait = int(header)
    except ValueError:
        try:
            then = parsedate_to_datetime(header)
            if then.tzinfo is None:
                return minimum
            wait = int(then.timestamp() - now) + 1
        except (ValueError, TypeError, OverflowError):
            return minimum
    return max(minimum, wait)


def fetch(url, folder, checksum=True, known=None, timeout=140):
    """Temporary archive, optional publisher digest, no API credentials."""
    path = folder / "source"
    if known is not None and known.exists():
        return known, sha(known), known.stat().st_size
    for n in range(5):
        try:
            if checksum:
                with urllib.request.urlopen(url + ".CHECKSUM", timeout=30) as f:
                    expected = f.read(4096).split()[0].decode("ascii")
            with (
                urllib.request.urlopen(url, timeout=timeout) as f,
                path.open("wb") as out,
            ):
                digest = hashlib.sha256()
                while block := f.read(1024 * 1024):
                    digest.update(block)
                    out.write(block)
            dg = digest.hexdigest()
            if checksum and dg != expected:
                raise ValueError(f"{url} remote checksum mismatch")
            return path, dg, path.stat().st_size
        except Exception as e:
            if isinstance(e, urllib.error.HTTPError) and e.code in (403, 404, 451):
                raise
            if n == 4:
                raise
            wait = 2**n
            if isinstance(e, urllib.error.HTTPError) and e.code == 429:
                wait = rate_delay(e.headers.get("Retry-After"), n, time.time())
                if wait > 900:
                    print(
                        "rate limited, stopping for at least",
                        wait,
                        "seconds",
                        flush=True,
                    )
                    raise
                print("rate limited, retry in seconds", wait, flush=True)
            time.sleep(wait)
    raise RuntimeError(url)


def runscan(binary, archive, args, gz):
    read = (["gzip", "-cd"] if gz else ["unzip", "-p"]) + [str(archive)]
    with sp.Popen(read, stdout=sp.PIPE, stderr=sp.DEVNULL) as stream:
        try:
            out = sp.run(
                [str(binary), *map(str, args)], stdin=stream.stdout, capture_output=True
            )
        finally:
            stream.stdout.close()
        code = stream.wait()
    if out.returncode:
        raise ValueError(out.stderr[:250])
    if code:
        raise ValueError("archive error " + str(code))
    return out


def stem(provider, d, s):
    return OUT / f"{provider}_{d}_{s}"


def arrays(path):
    b = zstd.ZstdDecompressor().decompress(path.read_bytes())
    a = np.frombuffer(b, dtype="<f8").reshape(6, -1).T
    return a[:-1440].reshape(1440, WIDTH, 6), a[-1440:]


def store(out):
    a = np.frombuffer(out, dtype="<f8").reshape(1440 * (WIDTH + 1), 6)
    packed = zstd.ZstdCompressor(level=4).compress(a.T.copy().tobytes())
    return packed, a[:-1440].reshape(1440, WIDTH, 6), a[-1440:]


def get(provider, d, s, rank, binary):
    base = stem(provider, d, s)
    f, j = base.with_suffix(".zst"), base.with_suffix(".json")
    stamp = sha(ROOT / "bookscan.cpp")
    if j.exists() and f.exists():
        rec = json.loads(j.read_text())
        if rec["parser"] == stamp and rec["derived"] == sha(f):
            return rec
    td = provider != "um"
    raw = f"{s}-bookTicker-{d}.zip"
    url = (
        FREE + f"book_ticker/{d:%Y/%m/%d}/{s}.csv.gz"
        if td
        else HISTORY + f"daily/bookTicker/{s}/" + raw
    )
    key = dict(provider=provider, day=str(d), symbol=s, rank=rank, url=url)
    known = V1 / "cache/book" / f"{d}_{s}_book_ticker.csv.gz" if td else None
    with tempfile.TemporaryDirectory(dir=CACHE) as tmp:
        file, h, size = fetch(url, Path(tmp), not td, known)
        z = runscan(binary, file, [epoch_ms(d), int(td)], td)
    stats = list(map(int, z.stderr.split()))
    packed, a, y = store(z.stdout)
    stats = dict(
        zip(
            ("messages", "accepted", "invalid", "reversals", "repeats", "outside"),
            stats,
            strict=True,
        )
    )
    t = epoch_ms(d) * 1000 + np.arange(1440)[:, None] * 60_000_000 + DELAYS * 1000
    if (a[:, :, 0] > t).any() or (y[:, 1] > t[:, 0] + 900000).any():
        raise ValueError("time boundary")
    age = t - a[:, :, 0]
    ok = age <= 5_000_000
    spread = 20000 * (a[ok, 4] - a[ok, 2]) / (a[ok, 4] + a[ok, 2])
    rec = dict(
        **key,
        bytes=size,
        sha256=h,
        **stats,
        stale=int((~ok).sum()),
        median_spread=float(np.median(spread)),
        p95_spread=float(np.quantile(spread, 0.95)),
        parser=stamp,
        derived=hashlib.sha256(packed).hexdigest(),
    )
    f.write_bytes(packed)
    j.write_text(json.dumps(rec))
    return rec


def history(providers, retry=False):
    OUT.mkdir(exist_ok=True, parents=True)
    binary = compile_tool("bookscan")
    for provider in providers:
        rows = []
        fails = []
        for i, (d, s, rank) in enumerate(targets(provider)):
            start = time.monotonic()
            if shutil.disk_usage(CACHE).free < 1_100_000_000:
                raise RuntimeError("Reserve disk space")
            try:
                rec = get(provider, d, s, rank, binary)
            except (ValueError, OSError) as exc:
                msg = (provider, str(d), s, str(exc))
                print("error", msg, flush=True)
                fails.append(msg)
                if len(fails) >= 5 and not retry:
                    break
                continue
            rows.append(rec)
            if i % 20 == 0 or time.monotonic() - start > 0.5:
                print(
                    provider,
                    i + 1,
                    d,
                    s,
                    rec["messages"],
                    rec["invalid"],
                    rec["stale"],
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
        print(provider, len(rows), "failed", fails[:5], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("provider", nargs="+", choices=["um", "td", "rank"])
    parser.add_argument("--retry", action="store_true")
    args = parser.parse_args()
    history(args.provider, args.retry)
