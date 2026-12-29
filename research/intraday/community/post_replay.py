"""Reprice the same 29 strategies with a passive entry only.

Taker exits, settlement calendars and signal clocks stay fixed. All exposure
and missed orders are recalculated. Quote evidence covers eleven dates.
"""

from __future__ import annotations

import argparse
from datetime import date
import gc
import numpy as np
import pandas as pd

from channels import all_extra
from comparison import archived, decode
from depth_history import days
from execution import grid, Case, DAY
from market import csv, load
from post_model import replay, variants, price_units
from promo_model import curve, dated
from promo_replay import inputs, MAIN, FIRST, HIST
from public_data import monthdays, epoch_ms, D0, D1, T, CACHE, ROOT, sha
from recipes import Signals
from research import stat
from time_base import trim_minutes, assert_clock
from uncertainty import weights, logret, inference
import venue_data
from venue_data import JAN, COINS
import tape

A = date(2025, 4, 1)
K = (JAN - A).days
N = (D1 - A).days
assert K == 275 and N - K == 334 and len(HIST) == 29
PATH = CACHE / "posting"
FILES = "performance accounting daily quotes".split()
SYMS = tuple(c + v for c in COINS for v in ("USDT", "USDC"))


def signature():
    names = (
        "post_replay.py",
        "post_model.py",
        "post_entry.inc",
        "promo_model.py",
        "promo_replay.py",
        "account.cpp",
        "recipes.py",
        "channels.py",
        "time_base.py",
        "market.py",
        "ledger.py",
        "execution.py",
    )
    return " ".join(sha(ROOT / k) for k in names)


def window(b, k):
    z = b.tickets[b.tickets[:, 0] >= k].copy()
    z[:, 0] -= k

    def move(a):
        return np.ascontiguousarray(a[a >= k] - k, dtype="i4")

    return Signals(z, move(b.long_close), move(b.short_close))


def assemble(c, v, test, market=None):
    if market is not None:
        assert not test and v == "USDT" and market.symbol == c + v
        assert market.days == (D1 - D0).days
    if test:
        m = venue_data.load(c, v)
        g = venue_data.venue_grid(m, v)
        x = venue_data.generate(m)
        x.update(all_extra(m.bars))
        end = 60 * 1440
        return m.seconds[: end * 60], g[:end], {k: x[k].prefix(end) for k in HIST}
    if v == "USDC":
        m, g, h, _, _ = inputs(c, D1)
        x = (A - FIRST).days * 1440
        offset = (A - MAIN).days * 1440
        return (
            m.seconds[x * 60 :],
            trim_minutes(g, x),
            {k: window(h[k], offset) for k in HIST},
        )
    name = c + v
    m = load(name, collect_seconds=False, rebuild=False) if market is None else market
    k = (A - D0).days * 1440
    g = trim_minutes(grid(m), k)
    h = m.signals()
    h.update(all_extra(m.bars))
    books = {j: window(h[j], k) for j in HIST}
    if market is not None:
        assert market.seconds.shape == ((D1 - D0).days * DAY, 5)
        return market.seconds[k * 60 :], g, books
    del m, h
    gc.collect()
    seconds = np.empty((N * DAY, 5), dtype="i4")
    j = 0
    for tag in monthdays(A, D1):
        block = tape.load(name, tag)
        seconds[j : j + len(block)] = block
        j += len(block)
    assert j == len(seconds)
    return seconds, g, books


def evidence(name, start):
    frame, sample, _ = archived("server", days())
    h = decode(frame, sample, name, "server", 250.0)
    minute = (sample - epoch_ms(start)) // 60000
    np.testing.assert_array_equal(sample, epoch_ms(start) + minute * 60000 + 2000)
    assert (np.diff(minute) > 0).all()
    return dict(
        minute=minute,
        good=h["valid"] & (h["age"] <= 5000),
        bid=h["a"][:, 0, 0, 0],
        ask=h["a"][:, 1, 0, 0],
    )


def quote_check(book, g, step, outcome, b):
    # Exclude overlapping, inactive and undersized attempts. Count every
    # actual submission including those rejected by the last-print proxy.
    k = np.flatnonzero(outcome >= -4)
    t = book.tickets[k, 0].astype("i8")
    j = b["minute"].searchsorted(t)
    j = np.minimum(j, len(b["minute"]) - 1)
    on_day = b["minute"][j] == t
    use = on_day & b["good"][j]
    idx = k[use]
    sel = j[use]
    s = book.tickets[idx, 1].astype("i8")
    px = price_units(g[t[use], 0], s, step)
    opposing = np.rint(np.where(s > 0, b["ask"][sel], b["bid"][sel]) * 1e4)
    # A resting bid must be strictly below the best ask, and vice versa.
    would_post = s * (opposing - px) > 0
    proxy = outcome[idx] >= -2
    filled = outcome[idx] > 0
    return dict(
        tried=len(k),
        in_sample=on_day.sum(),
        both=use.sum(),
        quote_accept=would_post.sum(),
        proxy_accept=proxy.sum(),
        false_accept=(proxy & ~would_post).sum(),
        false_reject=(~proxy & would_post).sum(),
        filled=filled.sum(),
        failed_at_book=(filled & ~would_post).sum(),
    )


def drift(r, sec):
    j = r.entry.to_numpy("i8") + 60
    assert np.all(j < len(sec))
    x = sec[j, 0] * 0.0001
    ok = x > 0
    raw = r.side.to_numpy() * (x / r.entry_px.to_numpy() - 1) * 10000.0
    return dict(
        markouts=int(ok.sum()),
        sum_markout=raw[ok].sum(),
        mean_markout=raw[ok].mean() if ok.any() else np.nan,
        negative_markout=int((raw[ok] < 0).sum()),
    )


def single(name, probe, *, market=None):
    c, v = name[:3], name[3:]
    start = JAN if probe else A
    sec, y, plans = assemble(c, v, probe, market)
    n = len(sec) // DAY
    assert n == (60 if probe else N) and len(y) == n * 1440
    assert assert_clock(y) == n * 3
    costs = np.full(len(y), 5.0) if v == "USDT" else curve(start, n)
    step = {"BTC": 1000, "ETH": 100}[c]
    data = evidence(name, start)
    records, checks, daily, quotes = [], [], [], []
    periods = {"year": (0, n)} if probe else {"prior": (0, K), "year": (K, n)}
    print(name, "assembled", n, len(plans), flush=True)
    for k, b in plans.items():
        for label, (left, right) in periods.items():
            tag = dict(symbol=name, rule=k, period=label)
            for mode, cfg in {"active": None, **variants(v)}.items():
                if cfg is None:
                    d, r, f, check = dated(b, sec, y, Case(), costs, left, right)
                    stats = {}
                else:
                    d, r, f, check, stats, outcome = replay(
                        b, sec, y, cfg, costs, left, right, step
                    )
                    if mode == "posted" and label == "year":
                        quotes.append(
                            dict(**tag, **quote_check(b, y, step, outcome, data))
                        )
                info = dict(**tag, scenario=mode)
                metrics = stat(d, r)
                metrics.update(
                    start=str(start + date.resolution * left),
                    stop=str(start + date.resolution * right),
                )
                records.append(dict(**info, **metrics, **stats, **drift(r, sec)))
                checks.append(dict(**info, **check))
                if mode in ("active", "posted"):
                    daily.append(
                        d[["nav", "stress", "entries", "fee", "paid", "received"]]
                        .reset_index()
                        .assign(**info)
                    )
        print(name, k, len(records), flush=True)
    assert len(records) == len(checks) == 29 * len(periods) * 7 and len(quotes) == 29
    if not probe:
        folder = PATH / name
        folder.mkdir(parents=True, exist_ok=True)
        for key, z in zip(
            FILES,
            [
                pd.DataFrame(records),
                pd.DataFrame(checks),
                pd.concat(daily, ignore_index=True),
                pd.DataFrame(quotes),
            ],
            strict=True,
        ):
            z.to_parquet(folder / f"{key}.parquet", index=False)
        (folder / "signature").write_text(signature())


def bands(daily):
    rows = []
    for label, n in [("prior", K), ("year", N - K)]:
        sub = daily[daily.period == label]
        h = sub.pivot(index="day", columns=["scenario", "symbol", "rule"], values="nav")
        names = h.posted.columns.to_frame(index=False)
        assert h.posted.columns.equals(h.active.columns) and h.posted.shape == (
            n,
            len(SYMS) * 29,
        )
        passive = logret(h.posted.to_numpy())
        direct = logret(h.active.to_numpy())
        for base, x in [("cash", passive), ("active", passive - direct)]:
            for w in (30, 90):
                t = inference(x, n, w, weights(n, w))
                row = pd.concat([names, t.reset_index(drop=True)], axis=1)
                rows.append(row.assign(period=label, benchmark=base))
    return pd.concat(rows, ignore_index=True)


def combine():
    for key in FILES:
        blocks = []
        for name in SYMS:
            dest = PATH / name
            assert (dest / "signature").read_text() == signature()
            blocks.append(pd.read_parquet(dest / f"{key}.parquet"))
        t = pd.concat(blocks, ignore_index=True)
        csv(t, T / f"post_{key}.csv.gz")
        if key == "daily":
            csv(bands(t), T / "post_uncertainty.csv")
        if key == "performance":
            assert len(t) == 1624
            active = t[t.scenario.eq("active")].set_index(["symbol", "period", "rule"])
            ref = pd.read_csv(T / "promo_performance.csv.gz")
            ref = ref[(ref.period == "year") & (ref.scenario == "calendar")]
            assert len(ref) == 58
            for z in ref.itertuples():
                q = active.loc[(z.asset + "USDC", "year", z.rule)]
                for col in (
                    "trades",
                    "final",
                    "price",
                    "turnover",
                    "fee",
                    "paid",
                    "received",
                ):
                    np.testing.assert_allclose(
                        q[col], getattr(z, col), atol=1.0e-6, rtol=1.0e-10
                    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tasks", nargs="+", choices=[*SYMS, "combine"])
    cli.add_argument("--probe", action="store_true")
    args = cli.parse_args()
    for task in args.tasks:
        if task == "combine":
            assert not args.probe
            combine()
        else:
            single(task, args.probe)
            gc.collect()
