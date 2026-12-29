"""Finite public REST timing experiment. No credentials, balances, or orders."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
import urllib.error
import urllib.request

from forward import RANKS, BASE, now, clock, milliseconds

ROOT = Path(__file__).resolve().parent
DEST = ROOT / "cache" / "premium_clock"
FIRST = milliseconds("2026-12-29T17:45:00+00:00")
LAST = milliseconds("2026-12-29T20:00:00+00:00")
CHECK = LAST + 270_000
BLOCK = 300_000
TIMES = tuple(range(FIRST, LAST + 1, BLOCK))
OFFSETS = (100, 1000, 8000, 60000, 118000)
LAGS = (2000, 10000, 62000, 122000)
SYMBOLS = [RANKS[j] + "USDT" for j in (6, 18, 36, 1, 2)]
URL = BASE + "premiumIndexKlines?symbol={}&interval=5m&limit={}"
assert len(TIMES) == 28 and FIRST % BLOCK == 0


def fetch(s, boundary, target, interval=5):
    assert interval in (1, 5)
    period = interval * 60000
    size = (5 if interval == 5 else 18) if target >= 0 else len(TIMES) + 6
    url = URL.replace("interval=5m", f"interval={interval}m").format(s, size)
    sent = now()
    ts = time.monotonic_ns()
    body = b""
    weight, result = -1, "ok"
    try:
        with urllib.request.urlopen(url, timeout=5) as r:
            body = r.read()
            weight = int(r.headers.get("x-mbx-used-weight-1m", -1))
    except urllib.error.HTTPError as ex:
        result = str(ex.code)
    except (TimeoutError, OSError, ValueError) as ex:
        result = type(ex).__name__
    recv = now()
    elapsed = round((time.monotonic_ns() - ts) / 1e6, 3)
    bars = []
    if result == "ok":
        try:
            raw = json.loads(body)
            if not isinstance(raw, list):
                raise ValueError("not bars")
            for row in raw:
                stamp, value = int(row[0]), str(row[4])
                if (
                    stamp % period
                    or int(row[6]) != stamp + period - 1
                    or not abs(float(value)) < 1
                ):
                    raise ValueError("invalid row")
                bars.append((stamp, value))
            if [r[0] for r in bars] != sorted({r[0] for r in bars}):
                raise ValueError("duplicates")
        except (ValueError, KeyError, TypeError, IndexError):
            result = "invalid"
            bars = []
    return dict(
        symbol=s,
        boundary=boundary,
        offset=target,
        sent=sent,
        recv=recv,
        elapsed=elapsed,
        status=result,
        weight=weight,
        size=len(body),
        sha256=hashlib.sha256(body).hexdigest(),
        bars=bars,
    )


def wait_until(target):
    while now() < target:
        time.sleep(max(0, min((target - now()) / 1000, 10)))


def store(out, kind, value):
    out.write(json.dumps({"kind": kind, "value": value}, separators=(",", ":")) + "\n")
    out.flush()


def collect():
    if now() >= LAST + max(OFFSETS):
        raise SystemExit("Observation window closed. See the published receipt table.")
    DEST.mkdir(exist_ok=True, parents=True)
    file = DEST / f"part_{now()}.jsonl"
    with file.open("x") as out, ThreadPoolExecutor(max_workers=8) as pool:
        for t in TIMES:
            if t + max(OFFSETS) < now():
                continue
            for dt in (-28000, -17000, -7000) if t == FIRST else (-7000,):
                if t + dt < now():
                    continue
                wait_until(t + dt)
                try:
                    value = clock()
                except (TimeoutError, OSError, ValueError, KeyError) as ex:
                    store(out, "failed_sync", [now(), type(ex).__name__])
                    if getattr(ex, "code", 0) in (403, 418, 429, 451):
                        return
                else:
                    store(out, "sync", value)
            pending = set()
            for offset in (*OFFSETS, None):
                while pending:
                    delay = (t + offset - now()) / 1000 if offset is not None else None
                    if delay is not None and delay <= 0:
                        break
                    done, pending = wait(
                        pending, timeout=delay, return_when=FIRST_COMPLETED
                    )
                    for job in done:
                        r = job.result()
                        store(out, "sample", r)
                        if r["status"] in ("403", "418", "429", "451"):
                            return
                if offset is None or now() > t + offset + 500:
                    continue
                wait_until(t + offset)
                pending.update(pool.submit(fetch, s, t, offset) for s in SYMBOLS)
            print(
                datetime.fromtimestamp(t / 1000, timezone.utc).isoformat(),
                file.stat().st_size,
                flush=True,
            )
        wait_until(CHECK)
        for s in SYMBOLS:
            value = fetch(s, LAST, -1)
            store(out, "history", value)
            if value["status"] in ("403", "418", "429", "451"):
                return


def read():
    out = {"sync": [], "sample": [], "history": [], "failed_sync": []}
    for path in sorted(DEST.glob("part_*.jsonl")):
        for line in path.read_text().splitlines():
            item = json.loads(line)
            out[item["kind"]].append(item["value"])
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--collect", action="store_true", required=True)
    cli.parse_args()
    collect()
