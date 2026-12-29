"""Event-triggered replay on every archived five-level update.

Decision uses receipt times. The trade prints and prices of the two contracts
are never interchanged. All timestamps in this module are microseconds.
"""

from __future__ import annotations

import argparse
from datetime import date
import gc
import json
from pathlib import Path
import tempfile
import time

import numpy as np
import pandas as pd

from depth_history import COLUMNS, INDEX, days
from pair_data import SOURCE, load
from pair_core import walk, SIDES, TAKER, EXTRA
from comparison import minimum
from market import csv
from quotes import CACHE, sha, ROOT, epoch_ms
from public_data import T


SECOND = 1_000_000
CYCLE = 8 * 3600 * SECOND
HOLD = 900 * SECOND
LEVEL = 20.0
LAGS = (100, 500, 2000)
CLASSES = ("server", "local")
OUT = CACHE / "micro"
NAMES = ("BTC", "ETH")


def records(row):
    from quotes import fetch

    with tempfile.TemporaryDirectory(dir=CACHE) as tmp:
        for i in range(4):
            path, h, n = fetch(row.url, Path(tmp), False)
            if h == row.sha256 and n == row.bytes:
                break
            if i == 3:
                raise ValueError(f"{row.url} changed or incomplete")
            time.sleep(2**i)
        n = 0
        x = np.empty((row.rows, 22))
        for g in pd.read_csv(path, compression="gzip", chunksize=80_000):
            assert g.columns.tolist() == COLUMNS and (g.symbol == row.symbol).all()
            x[n : n + len(g)] = g.iloc[:, INDEX].to_numpy(dtype=float)
            n += len(g)
    assert n == len(x)
    stamp = epoch_ms(date.fromisoformat(row.day)) * 1000 + np.arange(43200) * 2 * SECOND
    for i in (0, 1):
        assert (np.diff(x[:, i]) >= 0).all()
    j = x[:, 1].searchsorted(stamp, "right") - 1
    z = x[np.maximum(j, 0)].copy()
    z[j < 0] = 0
    np.testing.assert_array_equal(z, load(row.symbol, row.day))
    for k in range(0, n, 100000):
        p = x[k : k + 100000, 2:].reshape(-1, 2, 5, 2)
        assert np.isfinite(p).all() and (p > 0).all()
        assert (p[:, 0, 0, 0] < p[:, 1, 0, 0]).all()
        assert (np.diff(p[:, 0, :, 0], axis=1) < 0).all()
        assert (np.diff(p[:, 1, :, 0], axis=1) > 0).all()
    return x


class Book:
    def __init__(self, x):
        self.stamp = [x[:, i].astype("i8") for i in (0, 1)]
        self.depth = x[:, 2:].reshape(-1, 2, 5, 2)
        self.bid = self.depth[:, 0, 0, 0]
        self.ask = self.depth[:, 1, 0, 0]
        self.mid = (self.bid + self.ask) / 2

    def execution(self, t, clock, side, want, limit):
        a = self.stamp[clock]
        i = a.searchsorted(t, "right") - 1
        if i < 0 or t - a[i] > SECOND:
            return 0, 0.0, 0.0, False
        n, value, last = walk(self.depth[i, int(side > 0)], want, side, 0.5, limit)
        return n, value, last, True

    def release(self, t, clock, side, n, end):
        """Retry at distinct updates only, without reusing exhausted liquidity."""
        if n == 0:
            return 0.0, -1
        a = self.stamp[clock]
        i = a.searchsorted(t, "right") - 1
        if i < 0 or t - a[i] > SECOND:
            i += 1
        value = 0.0
        while n:
            if i >= len(a) or a[i] >= end:
                raise RuntimeError(("unresolved order", t, end, n))
            k = a.searchsorted(a[i], "right") - 1
            q, p, _ = walk(self.depth[k, int(side > 0)], n, side, 0.5)
            n -= q
            value += p
            sent = max(t, a[k])
            i = k + 1
        assert sent < end
        return value, sent


def triggers(books, symbol, epoch):
    times = np.union1d(books[0].stamp[1], books[1].stamp[1])
    active = window = visible = crossed = sized = qualified = 0
    hits = []
    previous = -CYCLE
    for offset in range(0, len(times), 100000):
        t = times[offset : offset + 100000]
        live = (t >= epoch) & (t < epoch + 86400 * SECOND)
        active += live.sum()
        safe = live & (t % CYCLE >= 60 * SECOND) & (t % CYCLE < CYCLE - 3900 * SECOND)
        window += safe.sum()
        a, b = books
        ia, ib = [z.stamp[1].searchsorted(t, "right") - 1 for z in books]
        ok = (
            safe
            & (ia >= 0)
            & (ib >= 0)
            & (t - a.stamp[1][ia] <= SECOND)
            & (t - b.stamp[1][ib] <= SECOND)
        )
        visible += ok.sum()
        mid = (a.mid[ia] + b.mid[ib]) * 0.5
        plus = (b.bid[ib] - a.ask[ia]) * 1e4 / mid
        minus = (a.bid[ia] - b.ask[ib]) * 1e4 / mid
        touch = ok & (np.maximum(plus, minus) >= LEVEL - 1e-10)
        crossed += touch.sum()
        sizes = np.floor(250_000 / np.maximum(a.mid[ia], b.mid[ib]) + 1e-10).astype(
            "i8"
        )
        eligible = (
            touch
            & (sizes > 0)
            & (sizes * 0.001 * a.mid[ia] >= minimum(symbol + "USDT", t // 1000) - 1e-8)
        )
        sized += eligible.sum()
        for j in np.flatnonzero(eligible):
            side = 1 if plus[j] > minus[j] else -1
            u = int(sizes[j])
            now = t[j]
            n1, p1, z1, _ = a.execution(now, 1, side, u, np.inf)
            n2, p2, z2, _ = b.execution(now, 1, -side, u, np.inf)
            edge = (p2 - p1) * side * 1e4 / (u * 0.001 * mid[j])
            if min(n1, n2) != u or edge < LEVEL:
                continue
            qualified += 1
            if now - previous >= 60 * SECOND:
                hits.append(
                    dict(
                        t=int(now),
                        side=side,
                        want=u,
                        edge=edge,
                        bn_visible=p1,
                        bf_visible=p2,
                        age_bn=(now - a.stamp[1][ia[j]]) / 1000,
                        age_bf=(now - b.stamp[1][ib[j]]) / 1000,
                        guard_bn=z1 * (1 + side * 0.0003),
                        guard_bf=z2 * (1 - side * 0.0003),
                    )
                )
            previous = now
    assert len(hits) <= qualified <= sized <= crossed <= visible <= window <= active
    return hits, dict(
        updates=sum(len(m.mid) for m in books),
        timepoints=active,
        safe=window,
        visible=visible,
        touch=crossed,
        size_ok=sized,
        triggers=qualified,
        episodes=len(hits),
    )


def episode(books, e, clock, lag):
    arrival = e["t"] + lag * 1000
    end = (e["t"] // CYCLE + 1) * CYCLE
    assert arrival + HOLD < end
    side = e["side"]
    want = e["want"]
    cap = [e["guard_bn"], e["guard_bf"]]
    entry = np.zeros(2)
    lots = np.zeros(2, dtype=int)
    valid = np.zeros(2, dtype=bool)
    direction = side * SIDES
    for j, q in enumerate(books):
        lots[j], entry[j], _, valid[j] = q.execution(
            arrival, clock, direction[j], want, cap[j]
        )
    paired = lots.min()
    partial = lots - paired
    assert min(partial) == 0 and max(lots) <= want
    left = np.zeros(2)
    last = -1
    done = -1
    for j, q in enumerate(books):
        if partial[j] > 0:
            repair, last = q.release(
                arrival + lag * 1000, clock, -direction[j], partial[j], end
            )
            assert paired == 0 or last < arrival + HOLD
            left[j] += repair
        if paired > 0:
            close, w = q.release(arrival + HOLD, clock, -direction[j], paired, end)
            done = max(done, w)
            left[j] += close
    cash = direction * (left - entry)
    charge = (left + entry) * TAKER
    drift = (left + entry) * EXTRA
    net = cash - charge - drift
    assert np.min(500 + net) > 0
    return dict(
        clock=CLASSES[clock],
        delay=lag,
        valid=int(valid.sum()),
        paired=paired,
        bn_lots=lots[0],
        bf_lots=lots[1],
        residual=partial.sum(),
        full=int(paired == want),
        partial=int(0 < paired < want),
        one=int(paired == 0 and lots.max() > 0),
        missed=int(lots.max() == 0),
        repair_ms=(last - arrival) / 1000 if last >= 0 else np.nan,
        close_extra_ms=(done - arrival - HOLD) / 1000 if done >= 0 else np.nan,
        entry_bn=entry[0],
        entry_bf=entry[1],
        exit_bn=left[0],
        exit_bf=left[1],
        pnl_bn=net[0],
        pnl_bf=net[1],
        turnover=(left + entry).sum(),
        gross=cash.sum(),
        fee=charge.sum(),
        cost=drift.sum(),
        pnl=net.sum(),
    )


def one(c, d, src):
    tag = dict(asset=c, date=str(d))
    base = OUT / f"{c}_{d}"
    out = base.with_suffix(".parquet")
    stamp = base.with_suffix(".json")
    deps = [sha(ROOT / f) for f in ("pair_core.py", "pair_micro.py")] + [
        r.sha256 for r in src
    ]
    if out.exists() and stamp.exists():
        rec = json.loads(stamp.read_bytes())
        if rec["verified"] == deps + [sha(out)]:
            return rec["checks"], pd.read_parquet(out)
    books = [Book(records(r)) for r in src]
    hits, coverage = triggers(books, c, epoch_ms(d) * 1000)
    checks = {**tag, **coverage}
    table = pd.DataFrame(
        [
            {**tag, **e, **episode(books, e, j, k)}
            for e in hits
            for j in (0, 1)
            for k in LAGS
        ]
    )
    table.to_parquet(out, index=False, compression="zstd")
    stamp.write_text(
        json.dumps(
            dict(verified=deps + [sha(out)], checks=checks), default=lambda x: x.item()
        )
    )
    return checks, table


def run(trial):
    source = pd.read_csv(SOURCE)
    ordered = {(x.symbol, x.day): x for x in source.itertuples(index=False)}
    OUT.mkdir(exist_ok=True, parents=True)
    records_, frames = [], []
    for d in days()[:1] if trial else days():
        for c in NAMES:
            before = time.monotonic()
            src = [ordered[s, str(d)] for s in (c + "USDT", c + "F0:USTF0")]
            a, b = one(c, d, src)
            records_.append(a)
            if len(b):
                frames.append(b)
            print(
                d,
                c,
                a["episodes"],
                len(b),
                round(time.monotonic() - before, 1),
                flush=True,
            )
            gc.collect()
    if not trial:
        counts = pd.DataFrame(records_)
        flat = pd.concat(frames, ignore_index=True)
        assert counts.episodes.sum() * 6 == len(flat)
        assert (flat.full + flat.partial + flat.one + flat.missed == 1).all()
        np.testing.assert_allclose(
            flat.pnl, flat.gross - flat.fee - flat.cost, atol=1e-9
        )
        np.testing.assert_allclose(flat.pnl, flat.pnl_bn + flat.pnl_bf, atol=1e-9)
        fees = (flat.entry_bn + flat.exit_bn) * 5.0e-4
        np.testing.assert_allclose(fees, flat.fee, atol=1e-9)
        agg = (
            flat.groupby(["asset", "clock", "delay"])
            .agg(
                episodes=("t", "size"),
                fresh=("valid", lambda x: (x == 2).sum()),
                full=("full", "sum"),
                partial=("partial", "sum"),
                one=("one", "sum"),
                missed=("missed", "sum"),
                repaired=("residual", lambda x: (x > 0).sum()),
                max_repair=("repair_ms", "max"),
                max_retry=("close_extra_ms", "max"),
                gross=("gross", "sum"),
                fee=("fee", "sum"),
                extra=("cost", "sum"),
                net=("pnl", "sum"),
                wins=("pnl", lambda x: (x > 0).sum()),
                worst=("pnl", "min"),
                best=("pnl", "max"),
            )
            .reset_index()
        )
        csv(counts, T / "pair_updates.csv")
        csv(flat, T / "pair_micro.csv.gz")
        csv(agg, T / "pair_micro_totals.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trial", action="store_true")
    run(p.parse_args().trial)
