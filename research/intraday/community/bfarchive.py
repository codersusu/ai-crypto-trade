"""Bitfinex public BTC/ETH perpetual archive. Keep page-level receipts.

Every request has an explicit historical end time. Tied milliseconds are
refetched at a page boundary. Only complete milliseconds are retained.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
from datetime import date, timedelta
import json
import time
import shutil
import urllib.error
import urllib.request
import numpy as np
import orjson
import zstandard as zstd

from quotes import CACHE, ROOT, sha, epoch_ms, D1
from tape import compress, restore

BASE = "https://api-pub.bitfinex.com/v2/"
BF = CACHE / "bitfinex"
JAN = date(2026, 1, 1)
START = date(2025, 9, 1)
COINS = ("BTC", "ETH")
INTERVAL = 4.4
next_request = 0.0


def request(url):
    global next_request
    for attempt in range(6):
        pause = next_request - time.monotonic()
        if pause > 0:
            time.sleep(pause)
        next_request = time.monotonic() + INTERVAL
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": "AITradeLab/1.0 (public market data study)"}
            )
            with urllib.request.urlopen(req, timeout=60) as f:
                raw = f.read()
            y = orjson.loads(raw)
            if isinstance(y, dict) and y.get("error") == "ERR_RATE_LIMIT":
                next_request = time.monotonic() + 95
                continue
            if not isinstance(y, list) or (y and not isinstance(y[0], list)):
                raise ValueError(f"{url} unexpected {str(y)[:120]}")
            return raw, y
        except (OSError, ValueError, http.client.IncompleteRead) as e:
            if attempt == 5 or getattr(e, "code", None) in (403, 404, 451):
                raise
            delay = max(10 * 2**attempt, 95 if getattr(e, "code", None) == 429 else 0)
            print("backoff", delay, url, str(e)[:100], flush=True)
            next_request = time.monotonic() + delay
    raise OSError("rate limited")


def blocks(kind):
    step = timedelta(days=6 if kind == "bars" else 3)
    d = START if kind == "bars" else JAN
    while d < D1:
        yield d, min(d + step, D1)
        d += step


def collect(kind, s, d, end):
    pair = f"t{s}F0:USTF0"
    route, limit, idx = {
        "tape": ("trades/", 10000, 1),
        "bars": ("candles/trade:1m:", 10000, 0),
        "state": ("status/deriv/", 5000, 0),
    }[kind]
    cursor = epoch_ms(d)
    stop = epoch_ms(end)
    receipts = []
    out = []
    while cursor < stop:
        url = (
            BASE
            + f"{route}{pair}/hist?start={cursor}&end={stop - 1}&limit={limit}&sort=1"
        )
        raw, y = request(url)
        assert len(y) <= limit
        if not len(y) and cursor == epoch_ms(d):
            raise ValueError(f"empty {url}")
        ts = np.array([r[idx] for r in y], dtype=np.int64)
        if len(y):
            assert ts[0] >= cursor and ts[-1] < stop and np.all(ts[1:] >= ts[:-1])
        new = int(ts[-1]) if len(y) == limit else stop
        assert new > cursor
        n = int(ts.searchsorted(new))
        if n:
            if kind == "state":
                out.extend(
                    [
                        [
                            r[j] if j < len(r) else None
                            for j in (0, 2, 3, 7, 8, 11, 14, 17, 21, 22)
                        ]
                        for r in y[:n]
                    ]
                )
            else:
                out.extend(y[:n])
        receipts.append(
            dict(
                symbol=s,
                kind=kind,
                day=d.isoformat(),
                until=end.isoformat(),
                start_ms=cursor,
                returned=len(y),
                used=n,
                bytes=len(raw),
                sha256=hashlib.sha256(raw).hexdigest(),
                url=url,
            )
        )
        cursor = new
    return np.asarray(out, dtype=float), receipts


def reduce_trades(x, start, end):
    n = (end - start).days * 86400
    ids, stamp, qty, px = x[:, :4].T
    assert np.isfinite(x).all() and (px > 0).all() and (qty != 0).all()
    assert len(np.unique(ids)) == len(x)
    reversed_id = int(np.sum((np.diff(ids) < 0) & (np.diff(stamp) == 0)))
    # Sorted by execution id within a millisecond. Also record disagreements
    # with API row ordering, later reconciled against minute candles.
    order = np.lexsort((ids, stamp))
    ids, stamp, qty, px = x[order, :4].T
    sec = (stamp.astype("i8") - epoch_ms(start)) // 1000
    assert sec.min() >= 0 and sec.max() < n and np.all(sec[1:] >= sec[:-1])
    q = np.abs(qty)
    value = px * q
    integer = np.rint(px * 10000)
    assert np.max(abs(integer - px * 1e4)) < 1e-4 and integer.max() < 2**31

    def ohlc(index, total, p):
        prices = np.zeros((total, 4))
        key, first = np.unique(index, return_index=True)
        prices[key, 0] = p[first]
        prices[key, 3] = p[np.r_[first[1:] - 1, len(p) - 1]]
        prices[key, 1] = np.maximum.reduceat(p, first)
        prices[key, 2] = np.minimum.reduceat(p, first)
        return prices

    mat = ohlc(sec, n, integer)
    volume = np.bincount(sec, weights=value, minlength=n)
    bars = np.column_stack([mat, np.minimum(volume, 2**31 - 1)]).astype("i4")
    m = sec // 60
    candles = ohlc(m, n // 60, px)
    v = np.stack(
        [
            np.bincount(m, weights=w, minlength=n // 60)
            for w in [
                q,
                value,
                None,
                np.maximum(qty, 0),
                px * np.maximum(qty, 0),
                px * value,
            ]
        ],
        axis=1,
    )
    minute = np.column_stack([candles, v])
    hist = []
    for i in range((end - start).days):
        a, b = sec.searchsorted([i * 86400, (i + 1) * 86400])
        p = integer[a:b].astype("i8")
        if not len(p):
            hist.append(np.zeros(100))
            continue
        j = np.minimum(99, (p - p.min()) * 100 // max(1, p.max() - p.min()))
        hist.append(np.bincount(j, weights=q[a:b], minlength=100))
    assert np.isclose(np.sum(hist), np.sum(q))
    return (
        bars,
        minute,
        np.stack(hist),
        dict(
            ties_out_of_order=reversed_id,
            occupied=int((bars[:, 0] > 0).sum()),
            first_id=int(ids[0]),
            last_id=int(ids[-1]),
        ),
    )


def paths(kind, s, d):
    stem = BF / f"{kind}_{s}_{d}"
    return [stem.with_suffix("." + sfx) for sfx in ("json", "npz", "zst")]


def batch(kind, s, d, end):
    meta, arrays, weave = paths(kind, s, d)
    if meta.exists() and arrays.exists():
        rec = json.loads(meta.read_text())
        if rec["data"] == sha(arrays) and (
            kind != "tape" or weave.exists() and rec["tape"] == sha(weave)
        ):
            return rec
    if shutil.disk_usage(BF).free < 950000000:
        raise OSError("reserve disk")
    x, files = collect(kind, s, d, end)
    rec = dict(
        symbol=s,
        kind=kind,
        day=d.isoformat(),
        until=end.isoformat(),
        pages=len(files),
        rows=len(x),
        code=sha(ROOT / "bfarchive.py"),
        sources=files,
    )
    if kind == "tape":
        sec, m, h, stats = reduce_trades(x, d, end)
        raw = compress(sec)
        assert np.array_equal(restore(raw), sec)
        weave.write_bytes(zstd.ZstdCompressor(level=6).compress(raw))
        rec.update(**stats, tape=sha(weave))
        np.savez_compressed(arrays, minute=m, profile=h)
    else:
        np.savez_compressed(arrays, data=x)
    rec["data"] = sha(arrays)
    meta.write_text(json.dumps(rec))
    return rec


def run(kinds):
    BF.mkdir(exist_ok=True, parents=True)
    for k in kinds:
        for i, (d, end) in enumerate(blocks(k)):
            for s in COINS:
                t = time.monotonic()
                r = batch(k, s, d, end)
                if i % 20 == 0 or time.monotonic() - t > 0.3:
                    print(
                        k,
                        i + 1,
                        d,
                        s,
                        r["pages"],
                        r["rows"],
                        r.get("occupied", 0),
                        round(time.monotonic() - t, 1),
                        flush=True,
                    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kinds", nargs="+", choices=["tape", "state", "bars"])
    run(p.parse_args().kinds)
