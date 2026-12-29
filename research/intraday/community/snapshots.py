"""Observed public forced-order snapshots and matching *top of book*.

Signal times in microseconds on the public recorder clock. Entry/exit use
the exchange timeline only for execution. The trade-clock diagnostic is
explicitly infeasible whenever detection would be late.
"""

from __future__ import annotations

import argparse
import numpy as np
import pandas as pd

from quotes import V1, sha, epoch_ms, targets
from maker import threshold, read, prices
from public_data import T, CACHE, SRC
from market import csv
import field

U = 1_000_000
HOUR = 3600 * U
DAY = 24 * HOUR
LIVE = field.milliseconds("2026-12-29T13:00:00+00:00") * 1000
DELAY = {"infeasible": None, "100": 100, "500": 500, "2000": 2000, "60000": 60000}
MAIN = "500"
SEED = 20261229
N = 5000


def select(df, start, end, amount, step, minimum, minqty=0, maxqty=np.inf):
    """Use only the previous eligible *message*, including a skipped one."""
    assert step > 0
    x = df.sort_values("local_timestamp", kind="stable").copy()
    rx = x.local_timestamp
    ok = x.price.gt(0) & x.amount.gt(0) & x.side.isin(["sell", "buy"])
    x = x[ok & rx.ge(start) & rx.lt(end)].copy()
    n = len(x)
    x = x[x.price * x.amount >= 10000].copy()
    large = len(x)
    x["rx"] = np.maximum(x.timestamp, x.local_timestamp).astype("i8")
    # Keep ordering on the recorder clock even if exchange timestamps reverse.
    dt = x.local_timestamp.diff()
    hits = x.loc[
        (dt.isna() | dt.gt(60 * U)) & x.local_timestamp.ge(start + 60 * U)
    ].copy()
    limit = hits.rx % HOUR
    want = hits.loc[
        limit.ge(5 * U) & limit.lt(HOUR - 970 * U) & (hits.rx + 970 * U < end)
    ].copy()
    qty = np.floor(amount / want.price / step + 1.0e-10) * step
    take = (
        (qty > 0)
        & qty.ge(minqty - 1.0e-10)
        & qty.le(maxqty + 1.0e-10)
        & (qty * want.price + 1.0e-8 >= minimum)
    )
    y = want[take].copy()
    y["qty"] = qty[take]
    y["side"] = np.where(y.side.eq("sell"), 1, -1)
    y["local_delay"] = (y.local_timestamp - y.timestamp) / 1000.0
    summary = dict(
        observed=n,
        large=large,
        clusters=len(hits),
        quiet_or_warm=large - len(hits),
        boundary=len(hits) - len(want),
        small=len(want) - len(y),
        signals=len(y),
        negative_clock=(y.local_delay < 0).sum(),
        after2s=y.local_delay.gt(2000).sum(),
    )
    return y, summary


def times(y, delay):
    ref = y.timestamp if delay is None else y.rx + delay * 1000
    return (ref.to_numpy("i8") + U - 1) // U


def historical_book(a, day):
    def get(t):
        pos = t - epoch_ms(day) // 1000
        v, ready = prices(a, day, np.clip(pos, 0, 86399))
        return v, ready & (pos >= 0) & (pos < 86400)

    return get


def field_book(x):
    z = (
        x[["T", "E", "bid1p", "bid1q", "ask1p", "ask1q"]]
        .sort_values("T", kind="stable")
        .to_numpy(float)
    )
    z[:, :2] *= 1000

    def get(t):
        if not len(z):
            return np.zeros((len(t), 6)), np.zeros(len(t), bool)
        i = np.searchsorted(z[:, 0], t * U, side="right") - 1
        return z[i], i >= 0

    return get


def check(get, t, side, qty, depth):
    x, ok = get(t)
    gap = t * U - x[:, 0]
    valid = ok & (gap >= 0) & (gap <= 2 * U) & (x[:, 2] > 0) & (x[:, 4] > x[:, 2])
    px = np.where(side > 0, x[:, 4], x[:, 2])
    size = np.where(side > 0, x[:, 5], x[:, 3])
    capacity = size * depth + 1.0e-10 >= qty
    return valid, capacity, px, (x[:, 2] + x[:, 4]) / 2


def trade(y, get, delay, side, depth):
    t = times(y, delay)
    qty = y.qty.to_numpy()
    a, b, p, m = check(get, t, side, qty, depth)
    c, d, q, n = check(get, t + 900, -side, qty, depth)
    safe = (t // 3600 == (t + 900) // 3600) & (t % 3600 >= 5)
    enter = safe & a & b
    pair = enter & c & d
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = q / p
        mid = (n / m - 1) * 1e4 * side
    gross = side * 1e4 * (ratio - 1)
    fee = 5 * (1 + ratio)
    net = gross - fee
    assert np.isfinite(net[pair]).all()
    return dict(
        boundary_rejected=(~safe).sum(),
        stale_entry=(safe & ~a).sum(),
        thin_entry=(safe & a & ~b).sum(),
        stale_exit=(enter & ~c).sum(),
        thin_exit=(enter & c & ~d).sum(),
        paired=pair.sum(),
    ), dict(
        pair=pair,
        px=p,
        time=t,
        net=net,
        gross=gross,
        mid=mid,
        fee=fee,
        stress=net - 1 - ratio,
    )


def runs(y, get, base):
    out = []
    for depth in (0.5, 1.0):
        for label, sign in (("reverse", 1), ("continue", -1)):
            direction = y.side.to_numpy() * sign
            result = {k: trade(y, get, v, direction, depth) for k, v in DELAY.items()}
            ref = result[MAIN][1]
            for k, (cnt, x) in result.items():
                assert sum(cnt.values()) == len(y)
                use = x["pair"]
                same = use & ref["pair"]
                gain = (
                    direction[same]
                    * (ref["px"][same] - x["px"][same])
                    / ref["px"][same]
                    * 1e4
                )
                diff = x["net"][same] - ref["net"][same]
                wait = (x["time"] * U - y.timestamp.values) / 1000.0
                out.append(
                    dict(
                        **base,
                        depth=depth,
                        rule=label,
                        delay=k,
                        **cnt,
                        wins=(x["net"][use] > 0).sum(),
                        common=same.sum(),
                        sum_saved=gain.sum(),
                        sum_delta=diff.sum(),
                        sum_ms=wait.sum(),
                        **{
                            "sum_" + name: x[name][use].sum()
                            for name in ("net", "gross", "mid", "fee", "stress")
                        },
                    )
                )
    return out


def header(symbol, tag, day):
    group = symbol[:3] if symbol in ("BTCUSDT", "ETHUSDT") else "alts"
    return dict(asset=group, symbol=symbol, slot=tag, day=str(day))


def archive(limit=None):
    records = pd.read_csv(V1 / "sources" / "events.csv")
    lookup = dict(zip(records.file, records.sha256))
    cases = sorted(list(targets("rank")) + list(targets("td")))
    last = None
    for i, (day, s, rank) in enumerate(cases, 1):
        if limit and i > limit:
            break
        if day != last:
            path = "bnliq/" + str(day)[:7] + ".csv.gz"
            f = V1 / "cache" / path
            assert sha(f) == lookup[path]
            msg = pd.read_csv(
                f,
                usecols=[
                    "symbol",
                    "timestamp",
                    "local_timestamp",
                    "amount",
                    "price",
                    "side",
                ],
            )
            last = day
        data = msg[msg.symbol.eq(s)]
        info, a, _, _ = read(day, s)
        assert info["group"] == rank
        start = epoch_ms(day) * 1000
        tag = header(s, rank, day)
        v, summary = select(
            data,
            start,
            start + DAY,
            250 if tag["asset"] != "alts" else 50,
            info["step"],
            threshold(s, day),
        )
        yield tag, v, summary, historical_book(a, day)
        if i % 50 == 0:
            print("history", i, flush=True)


def live(stop, pilot=False):
    begin = field.A * 1000 if pilot else LIVE
    clock = field.clock_fit(field.read("sync", stop))
    force = field.read("force", stop)
    book = field.read("book", stop)
    rules = pd.read_csv(SRC / "filters.csv").set_index("symbol")
    for s in field.SYMS:
        inst = rules.loc[s]
        u = force.loc[
            force.s.eq(s) & force.X.isin(["FILLED", "EXPIRED"]) & force.z.gt(0)
        ].copy()
        shift, _ = field.correction(clock, u.recv.to_numpy())
        ok = np.isfinite(shift)
        q = pd.DataFrame(
            dict(
                timestamp=u["T"].to_numpy("i8")[ok] * 1000,
                local_timestamp=np.ceil(
                    (u.recv.to_numpy()[ok] + shift[ok]) * 1000
                ).astype("i8"),
                price=u.ap.to_numpy()[ok],
                amount=u.z.to_numpy()[ok],
                side=u.S.str.lower().to_numpy()[ok],
            )
        )
        tag = header(s, int(inst.rank_20261130), "field")
        y, summary = select(
            q,
            begin,
            stop * 1000,
            250 if tag["asset"] != "alts" else 50,
            inst.step,
            inst.minnotional,
            inst.minqty,
            inst.maxqty,
        )
        yield tag, y, summary, field_book(book[book.s.eq(s)])


def summarize(df, boot):
    data = []
    for labels, x in df.groupby(["asset", "rule", "depth", "delay"]):
        keys = dict(zip(["asset", "rule", "depth", "delay"], labels))
        totals = x.drop(
            columns=["asset", "rule", "symbol", "slot", "depth", "delay", "day"]
        ).sum()
        v = dict(**keys, **totals.to_dict())
        for col in ("saved", "delta", "net", "mid", "fee", "gross", "stress", "ms"):
            denom = (
                "common"
                if col in ("saved", "delta")
                else ("signals" if col == "ms" else "paired")
            )
            v[col] = v["sum_" + col] / v[denom] if v[denom] > 0 else np.nan
        daily = x.groupby("day")[
            ["paired", "common", "sum_net", "sum_delta", "sum_saved"]
        ].sum()
        v["dates"] = len(daily)
        v["active"] = int((daily.paired > 0).sum())
        if boot and len(daily) > 1 and v["active"]:
            rng = np.random.default_rng(SEED)
            w = rng.multinomial(len(daily), np.full(len(daily), 1 / len(daily)), size=N)
            for name in ("net", "delta", "saved"):
                divisor = w @ daily["paired" if name == "net" else "common"].to_numpy()
                num = w @ daily["sum_" + name].to_numpy()
                if divisor.max() > 0:
                    lo, hi = np.quantile(
                        num[divisor > 0] / divisor[divisor > 0], [0.025, 0.975]
                    )
                    v[name + "_lo"] = lo
                    v[name + "_hi"] = hi
        data.append(v)
    return pd.DataFrame(data)


def run(mode, limit=None):
    preview = bool(limit)
    path = CACHE / "preview" if preview else T
    path.mkdir(parents=True, exist_ok=True)
    source = (
        archive(limit)
        if mode == "history"
        else live(field.A + 60 * 60 * 1000 if preview else field.B, preview)
    )
    results, levels = [], []
    for tag, y, summary, get in source:
        levels.append(dict(**tag, **summary))
        results.extend(runs(y, get, {**tag, "signals": len(y)}))
    df = pd.DataFrame(results)
    if not preview:
        assert len(levels) == (355 if mode == "history" else len(field.SYMS))
    prefix = path / f"snapshot_{mode}"
    csv(pd.DataFrame(levels), str(prefix) + "_coverage.csv.gz")
    csv(df, str(prefix) + "_days.csv.gz")
    csv(summarize(df, mode == "history"), str(prefix) + ".csv")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=["history", "field"])
    cli.add_argument("--probe", type=int)
    args = cli.parse_args()
    if args.mode == "field" and not args.probe:
        assert field.now() >= field.B + 5000
    run(args.mode, args.probe)
