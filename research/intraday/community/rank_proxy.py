"""What caused the three BBO holes? Preserve both the ledger and the substitutions."""

from __future__ import annotations

import numpy as np
import pandas as pd

from rank_data import Account, candidates, DELAYS, SEC
from rank_days import new_floors
from rank_execution import FEEDS, schedule, tape
from rank_quotes import grid, period, OPEN, STOP
from rank_gaps import BASE, DAMAGED, seconds
from rank_checks import convert
from rank_replay import evaluate
from market import csv
from quotes import D0, ROOT, sha, stem, arrays, epoch_ms
from public_data import SRC, T


def replace_empty(book, prints):
    """Fixed-rate proxy only on seconds for which no usable BBO was published."""
    assert book.displayed and not prints.displayed and book.event == prints.event
    tick, retry = book.tick.copy(), book.retry.copy()
    change = tick[0] <= 0 and prints.tick[0] > 0
    if change:
        tick[:3] = prints.tick[0]
        tick[3] = 0.01 * prints.tick[3] / prints.tick[0]
    take = (retry[:, 0] <= 0) & (prints.retry[:, 0] > 0)
    retry[take, 0:3] = prints.retry[take, 0:1]
    retry[take, 3] = 0.01 * prints.retry[take, 3] / prints.retry[take, 0]
    return book._replace(
        tick=tick, retry=retry, trade_entry=bool(change), trade_retry=take
    )


def details(a, selection, replacements, grids):
    receipts = []
    for symbol, d, base, leg in DAMAGED:
        day = (d - D0).days
        signal = selection[
            (selection.day == day)
            & (selection.symbol == symbol)
            & (selection.anchor == day * SEC + base - (14400 if leg == "exit" else 0))
        ]
        assert len(signal) == 1
        z = signal.iloc[0]
        side = int(z.signed) * (1 if leg == "entry" else -1)
        file = stem("um", d, symbol + "USDT").with_suffix(".zst")
        watch = [
            seconds(arrays(path)[0]) for path in (file, replacements[(symbol, d)][0])
        ]
        time, ticks = grids[0][symbol]
        rawtime, raw = grids[1][symbol]
        assert np.array_equal(time, rawtime)
        for lag in DELAYS:
            second = base + lag
            idx = time.searchsorted(day * SEC + second)
            assert time[idx] == day * SEC + second
            target = (epoch_ms(d) + second * 1000) * 1000
            rec = dict(
                symbol=symbol,
                date=d,
                event=int(z.event),
                leg=leg,
                lag=lag,
                side=side,
                minute=second // 60,
                clock=second,
            )
            for label, book in zip(("daily", "monthly"), watch):
                tick = book[second]
                age = (target - tick[0]) / 1e6
                j = book[:, 0].searchsorted(target, side="right")
                assert age >= 0 and tick[0] > 0 and j < SEC
                rec[label + "_age"] = age
                rec[label + "_next"] = (book[j, 0] - target) / 1e6
            prices = [ticks[idx], raw[idx, 0], raw[idx, 1 if side > 0 else 2]]
            for label, tick in zip(FEEDS, prices):
                rec[label + "_price"] = tick[0]
                rec[label + "_volume"] = tick[3]
            q = a.tape[int(z.row), second // 60]
            rec["minute_volume"] = q[1] * q[3]
            receipts.append(rec)
    return pd.DataFrame(receipts)


def run():
    a = Account()
    a.rules[:, 1] = new_floors(a.z)
    x = candidates(a)
    chosen = period(x)
    receipt = pd.read_csv(SRC / "rank_quote_month.csv").set_index(["symbol", "day"])
    replacements = {}
    for s, d, _, _ in DAMAGED:
        r = receipt.loc[(s, str(d))]
        assert r.parser == sha(ROOT / "bookscan.cpp")
        replacements[(s, d)] = (BASE / f"{s}_{d}.zst", r.derived)
    daily = grid(chosen)
    monthly = grid(chosen, replacements)
    grids = [tape(chosen, raw=False), tape(chosen, raw=True)]
    gaps = details(a, chosen, replacements, grids)
    reports = []
    orders = []
    for lag in DELAYS:
        books = {}
        for name, quotes in (("daily", daily), ("monthly", monthly)):
            books[name] = [
                convert(e, 0.5) for e in schedule(a, chosen, quotes, "aggregate", lag)
            ]
        for feed in FEEDS:
            ticks = schedule(a, chosen, grids[int(feed != "aggregate")], feed, lag)
            books[feed] = [
                replace_empty(b, p) for b, p in zip(books["daily"], ticks, strict=True)
            ]
        for name, events in books.items():
            summary, ledger, _ = evaluate(
                a, events, name, lag, "book", OPEN, STOP, "quote"
            )
            proxies = (ledger.trade_entry > 0) | (ledger.trade_exit_weight > 0)
            summary.update(
                proxy_entries=ledger.trade_entry.sum(),
                proxy_exits=(ledger.trade_exit_weight > 0).sum(),
                proxy_pnl=ledger.loc[proxies, "pnl"].sum(),
                final_less_unresolved=summary["final"] - summary["unresolved_pnl"],
            )
            reports.append(summary)
            orders.append(ledger)
    csv(pd.DataFrame(reports), T / "rank_gap_performance.csv")
    csv(pd.concat(orders), T / "rank_gap_orders.csv.gz")
    csv(gaps, T / "rank_gap_observations.csv")


if __name__ == "__main__":
    run()
