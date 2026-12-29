"""Prospective paired observations by local information time.
No REST backfill in a signal; no private data, orders or capital allocation.
"""

from __future__ import annotations

import argparse
import gc
import numpy as np
import pandas as pd

from field import A, B, clock_fit, correction, data_view, read, walk
from forward import SYMS, milliseconds
from live_rebuild import rebuild
from market import csv
from public_data import T, SRC, CACHE

BEG = milliseconds("2026-12-29T12:00:00+00:00")
MINUTE = 60000
SOURCES = ("early", "two", "native", "minute", "twomin")
DIRECTIONS = ("flow", "trend")


def signal(q, b, c, o):
    def val(x):
        return np.where((q > 0) & np.isfinite(x), np.sign(x), 0).astype("i1")

    return dict(flow=val(2 * b - q), trend=val(c - o))


def as_received(t, offset, bars, trades):
    start = t[0] - MINUTE
    bar = (
        bars.sort_values("recv", kind="stable")
        .drop_duplicates("open_ms")
        .set_index("open_ms")
        .reindex(t - MINUTE)
    )
    f = bar.recv.to_numpy()
    a = trades[(trades["T"] >= start) & (trades["T"] < t[-1])]
    a = (
        a.sort_values("recv", kind="stable")
        .drop_duplicates("a")
        .sort_values(["T", "a"], kind="stable")
    )
    i = (a["T"].to_numpy("i8") - start) // MINUTE
    x = {k: a[k].to_numpy() for k in ("p", "q", "m", "f", "l", "recv")}
    x["minute"] = i
    native = signal(*(bar[k].to_numpy() for k in ("q", "Q", "c", "o")))
    seen = np.isfinite(f) & np.isfinite(offset) & (f + offset <= t + 30000)
    out = {}
    for source, delay in zip(SOURCES[:2], (500, 2000), strict=True):
        gate = t + delay - offset
        present = f <= gate
        z = rebuild(x, len(t), x["recv"] <= gate[i])
        agg = signal(*(z[k] for k in ("q", "Q", "c", "o")))
        direction = {k: np.where(present, native[k], agg[k]) for k in DIRECTIONS}
        out[source] = (t + delay, direction, present)
    out["native"] = (
        np.where(seen, np.maximum(t, f + offset), t),
        {k: np.where(seen, native[k], 0) for k in DIRECTIONS},
        seen,
    )
    for k, j in (("minute", 1), ("twomin", 2)):
        out[k] = (t + MINUTE * j, *out["two"][1:])
    return out


def eligible(t, shift, marks, book, spec):
    cutoff = t - 1000 - shift
    a = marks.sort_values("recv", kind="stable")
    when = a.recv.to_numpy()
    i = when.searchsorted(cutoff, side="right") - 1
    know = np.isfinite(shift) & (i >= 0) & (cutoff - when[i] <= 10000)
    safe = know & (a["next"].to_numpy()[i] > t + 18 * MINUTE)
    rx = book["rx"]
    j = rx.searchsorted(cutoff, side="right") - 1
    bid, ask = book["bidp"][j, 0], book["askp"][j, 0]
    mid = (bid + ask) / 2
    valid = (
        (j >= 0)
        & (cutoff - rx[j] <= 2000)
        & (ask > bid)
        & (bid > 0)
        & (t - 1000 - book["t"][j] <= 2000)
    )
    size = np.floor(150 / np.where(valid, mid, np.inf) / spec.step + 1e-10) * spec.step
    enough = (
        (size >= spec.minqty - 1e-10)
        & (size <= spec.maxqty + 1e-10)
        & (size * mid >= spec.minnotional - 1e-8)
    )
    allowed = safe & valid & enough
    reasons = dict(
        expected=len(t),
        no_schedule=(~know).sum(),
        near_funding=(know & ~safe).sum(),
        stale_size=(safe & ~valid).sum(),
        rejected=(safe & valid & ~enough).sum(),
        eligible=allowed.sum(),
    )
    assert sum(reasons.values()) == 2 * len(t)
    return size, allowed, reasons


def book_at(target, b, order, stamps, qty, side, depth):
    j = stamps.searchsorted(target, side="right") - 1
    k = order[j]
    good = (j >= 0) & (target >= stamps[j]) & (target - stamps[j] <= 2000)
    bid, ask = b["bidp"][k, 0], b["askp"][k, 0]
    good &= (ask > bid) & (bid > 0)
    px = np.where((side > 0)[:, None], b["askp"][k], b["bidp"][k])
    q = np.where((side > 0)[:, None], b["askq"][k], b["bidq"][k])
    rate, full = walk(px, q * depth, qty)
    return rate, good, full, np.where(good, (ask + bid) * 0.5, np.nan)


def inspect(b, order, stamps, t, ready, qty, side, depth):
    join, ok1, full1, mid1 = book_at(t, b, order, stamps, qty, side, depth)
    leave, ok2, full2, mid2 = book_at(
        t + 15 * MINUTE, b, order, stamps, qty, -side, depth
    )
    want = ready & (side != 0)
    entered = want & ok1 & full1
    pair = entered & ok2 & full2
    ratio = leave / join
    net = np.where(pair, 1e4 * side * (ratio - 1) - 5 * (1 + ratio), np.nan)
    stress = net - (1 + ratio)
    theoretical = np.where(pair, side * (mid2 / mid1 - 1) * 1e4, np.nan)
    costs = np.where(pair, (1 + ratio) * 5, np.nan)
    spread = np.where(pair, side * (join - mid1 + mid2 - leave) / join * 1e4, np.nan)
    assert np.nanmin(spread, initial=0.0) >= -1.0e-7
    counts = dict(
        no_direction=(ready & ~want).sum(),
        wanted=want.sum(),
        stale_entry=(want & ~ok1).sum(),
        small_entry=(want & ok1 & ~full1).sum(),
        stale_exit=(entered & ~ok2).sum(),
        small_exit=(entered & ok2 & ~full2).sum(),
        pairs=pair.sum(),
    )
    assert sum(v for k, v in counts.items() if k != "wanted") == ready.sum()
    return counts, dict(
        want=want,
        side=side,
        pair=pair,
        entry=join,
        exit=leave,
        net=net,
        stress=stress,
        mid=theoretical,
        commission=costs,
        cross=spread,
    )


def stats(v, b, idx):
    own = idx & v["pair"]
    attempted = idx & v["want"] & b["want"]
    common = own & b["pair"]
    same = common & (v["side"] == b["side"])
    y = v["net"][own]
    saved = (
        1.0e4
        * v["side"][same]
        * (b["entry"][same] - v["entry"][same])
        / b["entry"][same]
    )
    net = v["net"][same] - b["net"][same]
    unconditional = v["net"][common] - b["net"][common]
    return dict(
        priced=len(y),
        sum_net=np.sum(y),
        positive=(y > 0).sum(),
        sum_stress=v["stress"][own].sum(),
        sum_mid=v["mid"][own].sum(),
        sum_cross=v["cross"][own].sum(),
        sum_fee=v["commission"][own].sum(),
        dual_decision=attempted.sum(),
        changed=(attempted & (v["side"] != b["side"])).sum(),
        both=common.sum(),
        same=same.sum(),
        entry_saved=saved.sum(),
        sum_difference=net.sum(),
        sum_unconditional=unconditional.sum(),
        entry_abs=np.abs(saved).sum(),
        entry_over1=(saved > 1.0).sum(),
        entry_below1=(saved < -1.0).sum(),
    )


def measure(symbol, grid, clock, frames, inst):
    t = grid
    offset, _ = correction(clock, t - 1000)
    signal_map = as_received(t, offset, frames["bar"], frames["trade"])
    book = data_view(frames["book"].sort_values("recv", kind="stable"))
    qty, allowed, reasons = eligible(t, offset, frames["mark"], book, inst)
    order = np.argsort(book["t"], kind="stable")
    stamps = book["t"][order]
    rows = []
    blocks = []
    hours = t // 3600000
    for direction in DIRECTIONS:
        for onward in (100, 500):
            for depth in (0.5, 1.0):
                res = {}
                for name, (gate, d, official) in signal_map.items():
                    res[name] = inspect(
                        book,
                        order,
                        stamps,
                        gate + onward,
                        allowed,
                        qty,
                        d[direction],
                        depth,
                    )
                baseline = res["two"][1]
                for name, (counts, v) in res.items():
                    gate, d, native = signal_map[name]
                    cfg = dict(
                        symbol=symbol,
                        signal=direction,
                        outbound_ms=onward,
                        depth=depth,
                        policy=name,
                    )
                    rows.append(
                        dict(
                            **cfg,
                            **reasons,
                            **counts,
                            used_official=(native & v["want"]).sum(),
                            decision_wait_ms=(gate - t)[v["want"]].sum(),
                            **stats(v, baseline, np.ones_like(allowed)),
                        )
                    )
                    if onward == 100 and depth == 0.5:
                        for h in np.unique(hours):
                            blocks.append(
                                dict(
                                    **cfg,
                                    hour_utc=pd.Timestamp(h * 3600, unit="s"),
                                    **stats(v, baseline, hours == h),
                                )
                            )
    return rows, blocks


def run(stop):
    final = stop == B
    assert (final or A + 30 * MINUTE < stop <= BEG) and stop % MINUTE == 0
    left = BEG if final else A + 10 * MINUTE
    directory = T if final else CACHE / "preview"
    spec = pd.read_csv(SRC / "filters.csv").set_index("symbol")
    clock = clock_fit(read("sync", stop))
    grid = np.arange(left, stop - 18 * MINUTE + 1, MINUTE)
    data = {k: read(k, stop) for k in ("bar", "mark", "trade", "book")}
    rows = []
    blocks = []
    for s in SYMS:
        frame = {k: v[v.s == s] for k, v in data.items()}
        a, b = measure(s, grid, clock, frame, spec.loc[s])
        rows.extend(a)
        blocks.extend(b)
        print(s, len(grid), "checks", len(a), flush=True)
        del frame
        gc.collect()
    table = pd.DataFrame(rows)
    block = pd.DataFrame(blocks)
    checks = table[(table.outbound_ms == 100) & (table.depth == 0.5)]
    keys = ["symbol", "signal", "policy"]
    for k in ("priced", "same", "entry_saved", "sum_net", "sum_difference"):
        compare = block.groupby(keys)[k].sum().sort_index()
        val = checks.set_index(keys)[k].sort_index()
        np.testing.assert_allclose(compare, val, atol=1.0e-7)
    assert len(table) == 11 * 40
    directory.mkdir(exist_ok=True, parents=True)
    csv(table, directory / "timing_live.csv.gz")
    csv(block, directory / "timing_blocks.csv.gz")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--until", type=milliseconds, default=B)
    run(p.parse_args().until)
