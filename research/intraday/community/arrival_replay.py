"""Arrival-limited bars and independent quote-paired 15-minute opportunities.

No trade account. Targets use exchange time; decisions use the recording
host's clock. 'official' is a look-ahead diagnostic, unavailable in real time.
"""

from __future__ import annotations

import argparse
from datetime import date
import json
import numpy as np
import pandas as pd

from arrival_data import MARKS, load, registry, name
from quotes import CACHE, D0, DELAYS, arrays, epoch_ms, stem, sha
from public_data import T, SRC, spec, acquire
from bars import single
from live_timing import signal
from market import csv
from maker import threshold
from queue_data import table
from panel import panel

BPS = 10000.0
GATES = (400, 900, 1900, 9900, 61900, 121900)
M = np.arange(1, 1440 - 17)
N = len(M)
H = 15
TOL = np.array([1.0e-7] * 5 + [1.0e-4, 0.0, 1.0e-7, 1.0e-4])
PRICE_AND_QTY = (0, 1, 2, 3, 4, 5, 7, 8)
assert N == 1422


def signs(x):
    return signal(x[:, 5], x[:, 8], x[:, 3], x[:, 0])


def quality(x, r):
    # The last minute is deliberately excluded. The next day's local record
    # stream is not part of the archive sample.
    x = x[:-1]
    r = r[:-1]
    valid = np.isfinite(r).all(1)
    target = valid & (r[:, 4] > 0)
    present = x[:, 4] > 0
    common = target & present
    full = np.abs(r[common] - x[common]) <= TOL
    a, b = signs(x), signs(r)
    out = dict(
        official=target.sum(),
        known=valid.sum(),
        available=common.sum(),
        extra=(present & valid & ~target).sum(),
        price_match=full[:, :4].all(1).sum(),
        exact8=full[:, PRICE_AND_QTY].all(1).sum(),
        exact9=full.all(1).sum(),
        close_match=full[:, 3].sum(),
        size_match=full[:, 4].sum(),
        count_match=full[:, 6].sum(),
    )
    for k, j in a.items():
        required = target & (b[k] != 0)
        z = dict(
            target=required.sum(),
            matched=(required & (b[k] == j)).sum(),
            missed=(required & (j == 0)).sum(),
            opposite=(required & (j == -b[k])).sum(),
            added=(valid & ~required & (j != 0)).sum(),
        )
        assert z["target"] == z["missed"] + z["matched"] + z["opposite"]
        out.update({k + "_" + field: count for field, count in z.items()})
    return out


def views(a, d, delay):
    j, r = divmod(delay, 60000)
    idx = np.flatnonzero(DELAYS == r).item()
    times = epoch_ms(d) + M * 60000 + delay
    event = M + j
    assert event[-1] + H < 1440

    def point(b):
        target = (times + (b - event) * 60000) * 1000
        z = a[b, idx]
        age = target - z[:, 0]
        assert (age >= 0).all()
        live = (
            (age <= 2e6)
            & (z[:, 2] > 0)
            & (z[:, 4] > z[:, 2])
            & (z[:, 3] > 0)
            & (z[:, 5] > 0)
        )
        return z, live

    return point(event), point(event + H)


def settlements(fund, mark, delay):
    per_unit = np.zeros(N)
    left = M * 60000 + delay
    stop = left + H * 60000
    for h in np.flatnonzero(np.isfinite(fund[:, 0])):
        at = h * 3600000 + fund[h, 1]
        held = (left < at) & (at <= stop)
        if held.any():
            px = mark[h * 12, 0]
            per_unit[held] += fund[h, 0] * px if px > 0 else np.nan
    return per_unit


def opportunity(closes, side, step, floor, q, charge):
    (a, valid), (b, close_ok) = q
    yes = (side != 0) & (closes > 0)
    requested = np.where(yes, 150.0 / np.where(yes, closes, 1.0), 0.0)
    qty = np.floor(requested / step + 1.0e-10) * step
    long = side > 0
    buy = np.where(long, a[:, 4], a[:, 2])
    sell = np.where(long, b[:, 2], b[:, 4])
    left = np.where(long, a[:, 5], a[:, 3])
    right = np.where(long, b[:, 3], b[:, 5])
    ok = yes & (qty > 0) & (qty * closes + 1.0e-8 >= floor)
    take = ok & valid & (qty <= 0.5 * left + 1.0e-10) & (qty * buy + 1.0e-8 >= floor)
    both = take & close_ok & (qty <= 0.5 * right + 1.0e-10) & np.isfinite(charge)
    # No return is imputed to a failed second leg.
    den = np.where(both, buy, 1.0)
    value = side * (sell - buy) * BPS / den
    funding = -side * charge * BPS / den
    cost = 5.0 * (1 + sell / den)
    return dict(
        side=side,
        signal=yes,
        ready=ok,
        take=take,
        both=both,
        price=value,
        funding=funding,
        commission=cost,
        net=value + funding - cost,
    )


def order_counts(a, reference, base):
    s = a["side"]
    ok = a["both"]
    net = a["net"]
    fields = dict(
        signals=a["signal"].sum(),
        ready=a["ready"].sum(),
        entered=a["take"].sum(),
        paired=ok.sum(),
        price=a["price"][ok].sum(),
        funding=a["funding"][ok].sum(),
        fee=a["commission"][ok].sum(),
        net=net[ok].sum(),
        win=(net[ok] > 0).sum(),
    )

    def change(other, name):
        paired = other["both"] & ok
        same = paired & (s == other["side"])
        lost = other["both"] & ~ok
        added = ok & ~other["both"]
        movement = np.sum(net[same] - other["net"][same])
        for key, value in dict(
            same=same.sum(),
            opposite=(paired & ~same).sum(),
            lost=lost.sum(),
            added=added.sum(),
            difference=movement,
            missed_net=other["net"][lost].sum(),
            added_net=net[added].sum(),
            gap=net[ok].sum() - other["net"][other["both"]].sum(),
        ).items():
            fields[name + "_" + key] = value

    change(base, "two")
    change(reference, "official")
    return fields


def one(info, keys, settle, marks):
    d = date.fromisoformat(info.day)
    s = info.symbol
    rank, idx, step = keys[((d - D0).days, s)]
    assert step == info.step and (
        rank == int(info.group) if info.provider == "rank" else rank <= 2
    )
    raw = load(info)
    archive = spec("m1", s, str(d)[:7])[0]
    dg = sha(archive)
    assert archive.with_suffix(".CHECKSUM").read_text().split()[0] == dg
    x = single("m1", s, str(d)[:7])[0][:1440]
    override = None
    if not np.isfinite(x[:, 3]).any():
        assert d == date(2022, 4, 1) and s in ("FTMUSDT", "ONEUSDT")
        item = acquire("m1", s, str(d))
        x, stats = single("m1", s, str(d))
        assert (
            stats["records"] == 1440
            and stats["missing"] == stats["duplicates"] == stats["invalid"] == 0
        )
        override = dict(**item, monthly_hash=dg, valid=int(np.isfinite(x[:, 3]).sum()))
        dg = item["sha256"]
    assert d.day == 1 and np.isfinite(x[:, 3]).any()
    ref = stem(info.provider, d, s).with_suffix(".zst")
    assert sha(ref) == info.snapshot
    a, _ = arrays(ref)
    group = s[:3] if rank <= 2 else "rank_" + str(rank)
    assert group in ("BTC", "ETH", "rank_6", "rank_18", "rank_36")
    tag = dict(day=info.day, symbol=s, group=group)
    integrity = [
        dict(**tag, ms=g, kline=dg, **quality(raw[:, j], x))
        for j, g in enumerate(MARKS)
    ]
    evaluated = {}
    for gate in GATES:
        delay = gate + 100
        q = views(a, d, delay)
        flows = settlements(settle[idx], marks[idx], delay)
        for label, bars in (("visible", raw[:, MARKS.index(gate)]), ("official", x)):
            for kind, side in signs(bars).items():
                evaluated[kind, label, delay] = opportunity(
                    bars[M - 1, 3], side[M - 1], step, threshold(s, d), q, flows
                )
    records = []
    for (kind, label, delay), z in evaluated.items():
        fields = order_counts(
            z, evaluated[kind, "official", delay], evaluated[kind, label, 2000]
        )
        records.append(dict(**tag, rule=kind, clock=label, ms=delay, **fields))
    return integrity, records, override


def pooled(frame):
    peer = frame.loc[frame["group"].str.startswith("rank_")].copy()
    peer["group"] = "alts"
    return pd.concat([frame, peer], ignore_index=True)


def aggregate(orders):
    # Resample common month-first dates. Keep intraday overlap and all three
    # historical ranks together within each resampled date.
    matrices = {}
    fields = ["group", "rule", "clock", "ms"]
    out = []
    for key, g in pooled(orders).groupby(fields, sort=True):
        x = g.drop(columns=fields + ["symbol"]).groupby("day").sum()
        n = len(x)
        if n not in matrices:
            rng = np.random.default_rng(202612291548)
            matrices[n] = rng.multinomial(n, [1 / n] * n, 5000).astype("f8")
        weights = matrices[n]
        row = dict(zip(fields, key, strict=True), days=n, **x.sum().to_dict())

        def ratio(k, num, den):
            a = np.asarray(num, dtype="f8")
            b = np.asarray(den, dtype="f8")
            if b.sum() == 0:
                row[k] = row[k + "_low"] = row[k + "_high"] = np.nan
                return
            row[k] = a.sum() / b.sum()
            z = weights @ b
            ok = z > 0
            values = (weights @ a)[ok] / z[ok]
            row[k + "_low"], row[k + "_high"] = np.quantile(values, [0.025, 0.975])

        ratio("net_bp", x.net, x.paired)
        ratio("gross_bp", x.net + x.fee, x.paired)
        ratio("stress_bp", x.net - x.fee / 5, x.paired)
        ratio("same_diff_bp", x.two_difference, x.two_same)
        ratio("lost_net_bp", x.official_missed_net, x.official_lost)
        ratio(
            "gap_per_window_bp",
            x.official_gap,
            x.paired * 0.0 + N * (3 if key[0] == "alts" else 1),
        )
        out.append(row)
    return pd.DataFrame(out)


def main(probe=0):
    if probe:
        data = registry().iloc[:probe]
        sources = pd.DataFrame(
            [
                json.loads(name(r.day, r.symbol).with_suffix(".json").read_bytes())
                for r in data.itertuples()
            ]
        )
    else:
        sources = pd.read_csv(SRC / "arrivals.csv.gz")
        raw = registry()
        peers = raw[raw.provider == "rank"]
        anchors = sources[sources.provider == "td"]
        assert len(anchors) > 0
        cutoff = anchors.day.max()
        use = pd.concat([peers, raw[(raw.provider == "td") & (raw.day <= cutoff)]])
        assert len(sources) == len(use)
        assert set(zip(sources.day, sources.symbol)) == set(zip(use.day, use.symbol))
        assert len(sources) == 213 + 2 * anchors.day.nunique()
    keys = table()
    rates = panel("fund")
    marks = panel("mark")
    accuracy, orders, patches = [], [], []
    for i, r in enumerate(sources.itertuples(), 1):
        a, b, patch = one(r, keys, rates, marks)
        if patch is not None:
            patches.append(patch)
        accuracy.extend(a)
        orders.extend(b)
        if i % 20 == 0 or i == len(sources):
            print(i, r.day, r.symbol, len(orders), flush=True)
    quality = pd.DataFrame(accuracy)
    paths = pd.DataFrame(orders)
    result = aggregate(paths)
    counts = counts_by_group(quality)
    if not probe:
        assert (
            len(quality) == len(sources) * len(MARKS)
            and len(paths) == len(sources) * 24
        )
        assert len(counts) == 54 and len(result) == 144
        ok = paths.day <= cutoff
        assert ok.sum() == anchors.day.nunique() * 5 * 24
        common = aggregate(paths[ok])
        acc = counts_by_group(quality[quality.day <= cutoff])
        assert len(acc) == 54 and len(common) == 144
        assert len(patches) == 2
        csv(pd.DataFrame(patches), SRC / "arrival_patch.csv")
        csv(common, T / "arrival_balanced.csv")
        csv(acc, T / "arrival_balanced_accuracy.csv")
    dest = CACHE / "preview" if probe else T
    dest.mkdir(exist_ok=True, parents=True)
    for k, data in (
        ("bars.csv.gz", quality),
        ("orders.csv.gz", paths),
        ("accuracy.csv", counts),
        ("paired.csv", result),
    ):
        csv(data, dest / ("arrival_" + k))


def counts_by_group(quality):
    return (
        pooled(quality.drop(columns=["day", "symbol", "kline"]))
        .groupby(["group", "ms"], as_index=False)
        .sum(numeric_only=True)
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--probe", type=int, default=0)
    main(cli.parse_args().probe)
