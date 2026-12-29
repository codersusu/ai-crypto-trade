"""Audit one bounded public websocket capture. Never submit or cancel an order."""

from __future__ import annotations

import argparse
import gc
import gzip
import io
import json
import time
import urllib.request
import numpy as np
import pandas as pd

from forward import BASE, START, END, DATA, SYMS, COLUMNS, milliseconds, now
from public_data import SRC, T, CACHE, sha
from market import csv

A = milliseconds(START)
B = milliseconds(END)
LAGS = (100, 500, 2000, 60000, 120000)


def paths(k, until):
    return [
        f
        for f in sorted(DATA.glob(f"*/{k}_*.csv.gz"))
        if int(f.stem.split("_")[-1].split(".")[0]) * 600000 < until + 10000
    ]


def read(k, stop):
    parts = []
    for f in paths(k, stop):
        try:
            raw = gzip.decompress(f.read_bytes())
        except EOFError:
            if stop == B:
                raise
            continue
        if not raw:
            continue
        x = pd.read_csv(io.BytesIO(raw))
        assert list(x.columns) == COLUMNS[k]
        if "s" in x:
            x["s"] = x["s"].astype("category")
        parts.append(x)
    return (
        pd.concat(parts, ignore_index=True)
        if parts
        else pd.DataFrame(columns=COLUMNS[k])
    )


def clock_fit(sync):
    # At receipt use the lowest RTT from at most seven already completed probes.
    # Bounds are the local send and receive times, not a statistical guarantee.
    x = sync.sort_values("recv").copy()
    x["low"] = x.server - x.recv
    x["high"] = x.server - x.sent
    x["mid"] = (x.low + x.high) * 0.5
    x["rtt"] = x.recv - x.sent
    assert (x.rtt >= 0).all() and len(x) > 0
    best = [
        j + np.argmin(x.rtt.to_numpy()[j : i + 1])
        for i in range(len(x))
        for j in [max(0, i - 6)]
    ]
    x["pick"] = best
    x["offset"] = x.mid.to_numpy()[best]
    x["uncertainty"] = x.rtt.to_numpy()[best] * 0.5
    return x


def correction(clock, rx):
    idx = clock.recv.to_numpy().searchsorted(rx, side="right") - 1
    shift = np.where(idx >= 0, clock.offset.to_numpy()[idx], np.nan)
    err = np.where(idx >= 0, clock.uncertainty.to_numpy()[idx], np.inf)
    return shift, err


def qs(values, prefix):
    a = np.asarray(values, dtype=float)
    a = a[np.isfinite(a)]
    names = ["p05", "p50", "p95", "p99", "max"]
    q = np.quantile(a, [0.05, 0.5, 0.95, 0.99, 1]) if len(a) else np.full(5, np.nan)
    return {prefix + "_" + n: v for n, v in zip(names, q)}


def check_stream(kind, symbol, x, clock, stop):
    if kind == "bar":
        origin = x.close_ms + 1
    elif kind == "mark":
        origin = x.E
    else:
        origin = x["T"]
    bound = (origin >= A) & (origin < stop)
    key = origin[bound].to_numpy(dtype="i8")
    z = x.loc[bound]
    row = dict(stream=kind, symbol=symbol, rows=len(z))
    if not len(z):
        return row
    e = z.E.to_numpy()
    rx = z.recv.to_numpy()
    delta, uncertainty = correction(clock, rx)
    late = rx + delta - key
    gap = np.diff(rx)
    issue = e - key
    row.update(
        first=int(key.min()),
        last=int(key.max()),
        busy_minutes=len(np.unique(key // 60000)),
        reverse_rx=int((gap < 0).sum()),
        reverse_T=int((np.diff(key) < 0).sum()),
        max_recv_gap_ms=max(gap, default=0),
        over_2s=int((late > 2000).sum()),
        over_10s=int((late > 10000).sum()),
        raw_over_2s=int((rx - key > 2000).sum()),
        low_over_2s=int((late - uncertainty > 2000).sum()),
        high_over_2s=int((late + uncertainty > 2000).sum()),
        clock_missing=int((~np.isfinite(delta)).sum()),
        negative_network=int((rx + delta < e).sum()),
        **qs(issue, "E_T_ms"),
        **qs(rx - e, "recv_E_ms"),
        **qs(rx - key, "recv_T_ms"),
        **qs(rx + delta - e, "corrected_network_ms"),
        **qs(late, "corrected_total_ms"),
    )
    if kind == "book":
        row.update(
            id_nonincrease=int((np.diff(z.u) <= 0).sum()),
            discontinuities=int((z.prev.to_numpy()[1:] != z.u.to_numpy()[:-1]).sum()),
            crossed=int((z.bid1p >= z.ask1p).sum()),
        )
    if kind == "trade":
        row.update(
            id_nonincrease=int((np.diff(z.a) <= 0).sum()),
            discontinuities=int((np.diff(z.a) != 1).sum()),
            constituent_gaps=int((z.f.to_numpy()[1:] != z.l.to_numpy()[:-1] + 1).sum()),
        )
    return row


def rest(symbol, stop):
    path = DATA / "rest"
    path.mkdir(exist_ok=True, parents=True)
    file = path / f"{symbol}_{stop}.json"
    url = (
        BASE
        + f"klines?symbol={symbol}&interval=1m&startTime={A - 60000}&endTime={stop - 60001}&limit=1500"
    )
    if not file.exists():
        for i in range(5):
            try:
                with urllib.request.urlopen(url, timeout=25) as f:
                    raw = f.read()
                result = json.loads(raw)
                assert isinstance(result, list) and result
                file.write_bytes(raw)
                break
            except (OSError, ValueError):
                if i >= 4:
                    raise
                time.sleep(2**i)
    x = pd.DataFrame(
        json.loads(file.read_bytes()),
        columns="open_ms o h l c v close_ms q n V Q ignore".split(),
    )
    assert x.close_ms.is_unique and x.close_ms.between(A - 1, stop - 2).all()
    return x.astype(float), dict(symbol=symbol, url=url, rows=len(x), sha256=sha(file))


def bar_check(symbol, bars, stop):
    final, source = rest(symbol, stop)
    early = bars.sort_values("recv", kind="stable").drop_duplicates("open_ms")
    merged = final.merge(early, on="open_ms", suffixes=("_api", "_live"))
    stat = dict(
        symbol=symbol,
        expected=(stop - A) // 60_000,
        rest=len(final),
        received=len(bars),
        unique=len(early),
        paired=len(merged),
        duplicate=len(bars) - len(early),
    )
    mismatch = np.zeros(len(merged), bool)
    for k in ("close_ms", "o", "h", "l", "c", "v", "q", "n", "V", "Q"):
        d = np.abs(merged[k + "_api"] - merged[k + "_live"])
        a = d.to_numpy() > (0.0 if k in ["n", "close_ms"] else 1.0e-8)
        stat["diff_" + k] = int(a.sum())
        mismatch |= a
    stat["any_diff"] = int(mismatch.sum())
    return early, stat, source


def walk(px, volume, quantity):
    """Displayed volume only. No imputed prices after level five."""
    cumulative = volume.cumsum(1)
    prior = np.column_stack([np.zeros(len(volume)), cumulative[:, :-1]])
    amount = np.clip(quantity[:, None] - prior, 0.0, volume)
    full = cumulative[:, -1] + 1.0e-10 >= quantity
    quote = (amount * px).sum(1)
    return np.divide(
        quote, quantity, out=np.full(len(quote), np.nan), where=full & (quantity > 0)
    ), full


def data_view(book):
    out = {}
    for side in ["ask", "bid"]:
        for attr in ["p", "q"]:
            fields = [side + str(i) + attr for i in range(1, 6)]
            out[side + attr] = book[fields].to_numpy(dtype=float)
    out["t"] = book["T"].to_numpy()
    out["rx"] = book.recv.to_numpy()
    return out


def arrived(s, book, bar, clock, rules, stop):
    """A local-clock decision and distinct exchange-clock execution snapshots."""
    if len(bar) == 0 or len(book) == 0:
        return [], []
    inst = rules.loc[s]
    qty_step = inst.step
    size_ref = bar.c.to_numpy(dtype=float)
    local = bar.recv.to_numpy()
    offset, error = correction(clock, local)
    true = local + offset
    b = data_view(book)
    assert np.all(np.diff(b["rx"]) >= 0)
    order = np.argsort(b["t"], kind="stable")
    stamps = b["t"][order]
    seen = np.searchsorted(b["rx"], local, side="right") - 1
    valid = (
        (seen >= 0)
        & (local - b["rx"][seen] <= 2000)
        & (true - b["t"][seen] <= 2000)
        & np.isfinite(offset)
    )
    valid &= b["askp"][seen, 0] > b["bidp"][seen, 0]
    now_mid = 0.5 * (b["askp"][seen, 0] + b["bidp"][seen, 0])
    pre = (now_mid / size_ref - 1) * 1e4
    quote_rows = []
    order_rows = []
    for delta in LAGS:
        for clock_case, adj in (
            ("estimate", 0.0),
            ("earliest", -error),
            ("latest", error),
        ):
            target = true + delta + adj
            pos = stamps.searchsorted(target, side="right") - 1
            j = order[pos]
            good = (
                (pos >= 0)
                & valid
                & (target < stop)
                & (target >= true - error)
                & (target >= b["t"][j])
                & (target - b["t"][j] <= 2000)
            )
            bid = b["bidp"][j, 0]
            ask = b["askp"][j, 0]
            good &= ask > bid
            mid = (bid + ask) * 0.5
            shift = 1e4 * (mid / now_mid - 1)
            spread = 1e4 * (ask - bid) / mid
            quote_rows.append(
                dict(
                    symbol=s,
                    delay_ms=delta,
                    clock=clock_case,
                    events=len(bar),
                    visible=int(valid.sum()),
                    usable=int(good.sum()),
                    censored=int((target >= stop).sum()),
                    visible_after_estimate=int((valid & (b["t"][seen] > true)).sum()),
                    **qs((target - b["t"][j])[good], "age_ms"),
                    **qs(spread[good], "spread_bp"),
                    **qs(abs(shift[good]), "abs_move_bp"),
                    **qs(abs(pre[good]), "abs_pre_bp"),
                )
            )
            if clock_case != "estimate":
                continue
            for usd in [50.0, 150.0]:
                quantity = np.floor(usd / (size_ref * qty_step) + 1.0e-9) * qty_step
                eligible = (
                    (quantity >= inst.minqty - 1.0e-10)
                    & (quantity <= inst.maxqty + 1.0e-10)
                    & (quantity * size_ref >= inst.minnotional - 1.0e-8)
                )
                for side, sign in [("ask", 1), ("bid", -1)]:
                    for keep in [1.0, 0.5]:
                        p, full = walk(
                            b[side + "p"][j], b[side + "q"][j] * keep, quantity
                        )
                        use = eligible & good & full
                        cross = sign * (p[use] / mid[use] - 1.0) * 1e4
                        walk_cost = sign * (p[use] / b[side + "p"][j[use], 0] - 1) * 1e4
                        versus = sign * (p[use] / now_mid[use] - 1.0) * 1e4
                        assert (cross >= -1.0e-7).all() and (walk_cost >= -1.0e-7).all()
                        order_rows.append(
                            dict(
                                symbol=s,
                                delay_ms=delta,
                                side="buy" if sign == 1 else "sell",
                                amount=usd,
                                depth=keep,
                                bars=len(bar),
                                rejected=int((~eligible).sum()),
                                stale_or_missing=int((eligible & ~good).sum()),
                                insufficient=int((eligible & good & ~full).sum()),
                                paired=int(use.sum()),
                                mean_cost_bp=float(cross.mean())
                                if use.any()
                                else np.nan,
                                mean_slip_bp=float(versus.mean())
                                if use.any()
                                else np.nan,
                                over1=int((cross > 1).sum()),
                                over7=int((cross > 7).sum()),
                                **qs(cross, "cross_bp"),
                                **qs(walk_cost, "walk_bp"),
                                **qs(versus, "signed_vs_decision_bp"),
                            )
                        )
    return quote_rows, order_rows


def run(stop):
    if not A < stop <= B or now() < stop + 5000:
        raise ValueError("outside the captured, completed window")
    final = stop == B
    path = T if final else CACHE / "preview"
    source = SRC if final else path
    path.mkdir(exist_ok=True, parents=True)
    spec = pd.read_csv(SRC / "filters.csv").set_index("symbol")
    clock = clock_fit(read("sync", stop))
    metrics = []
    issues = []
    calls = []
    quotes = []
    orders = []
    stages = {}
    health = read("health", stop)
    if final:
        assert len(health) > 0
        # Diagnostic reconnect text can contain remote paths. Publish status only.
        health["detail"] = health.detail.str.split(" ").str[0]
        csv(health, T / "field_connections.csv")
        footprint = []
        for k in COLUMNS:
            for file in paths(k, stop):
                footprint.append(
                    dict(
                        stream=k,
                        segment=file.name,
                        run=file.parent.name,
                        bytes=file.stat().st_size,
                        sha256=sha(file),
                    )
                )
        csv(pd.DataFrame(footprint), SRC / "capture.csv.gz")
    csv(clock, path / "field_clock.csv")
    start = time.monotonic()
    for k in ("bar", "trade", "mark", "force", "book"):
        data = read(k, stop)
        for s in SYMS:
            g = data.loc[data.s == s]
            metrics.append(check_stream(k, s, g, clock, stop))
            if k == "bar":
                x = g.loc[(g.close_ms + 1 >= A) & (g.close_ms + 1 < stop)]
                stages[s], stats, src = bar_check(s, x, stop)
                issues.append(stats)
                calls.append(src)
            if k == "book":
                q, b = arrived(
                    s,
                    g.sort_values("recv", kind="stable"),
                    stages[s],
                    clock,
                    spec,
                    stop,
                )
                quotes.extend(q)
                orders.extend(b)
        print(k, len(data), round(time.monotonic() - start, 1), flush=True)
        del data, g
        gc.collect()
    for dest, name, items in [
        (path, "streams", metrics),
        (path, "bars", issues),
        (path, "quotes", quotes),
        (path, "orders", orders),
        (source, "rest", calls),
    ]:
        csv(pd.DataFrame(items), dest / f"field_{name}.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--until",
        default=END,
        help="earlier complete UTC boundary for a private pipeline check",
    )
    run(milliseconds(p.parse_args().until))
