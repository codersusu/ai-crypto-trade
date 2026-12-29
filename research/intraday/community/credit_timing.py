"""Fixed-position funding attribution. No rate or future payment enters an order."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from market import csv
from public_data import T, CACHE, D0, epoch_ms
from rank_data import HOLD, DELAYS, Account, candidates
from rank_execution import FEEDS, schedule, tape, cell
from first_replay import exits

ORIGIN = epoch_ms(D0)
OLD = Path(__file__).resolve().parents[1]
RANGE = np.arange(-15, 16, dtype=np.int64)
CENTER = 15


def exposures(times, changes, bills):
    """Old inventory at every possible billing second. Fills in that second come later."""
    times = np.asarray(times, dtype=np.int64)
    changes = np.asarray(changes, dtype=np.int64)
    assert (
        len(times) == len(changes)
        and changes.sum() == 0
        and np.all(np.diff(times) >= 0)
    )
    held = np.r_[0, changes.cumsum()]
    when = np.array(bills, dtype=np.int64)[:, None] + RANGE
    return held[np.searchsorted(times, when, side="left")]


def amounts(q, unit, rate, mark, low, high):
    exposure = q * np.atleast_1d(unit).reshape(-1, 1)
    per_price = -exposure * np.asarray(rate)[:, None]
    cash = per_price * np.asarray(mark)[:, None]
    lower = per_price * np.asarray(low)[:, None]
    upper = per_price * np.asarray(high)[:, None]
    return pd.DataFrame(
        dict(
            units=q[:, CENTER],
            covered=(q[:, CENTER] != 0).astype(int),
            timing_changes=(np.ptp(q, axis=1) > 0).astype(int),
            paid_now=cash[:, CENTER],
            cash_early=cash[:, 0],
            cash_late=cash[:, -1],
            worst=cash.min(axis=1),
            best=cash.max(axis=1),
            stress_low=np.minimum(lower, upper).min(axis=1),
            stress_high=np.maximum(lower, upper).max(axis=1),
        )
    )


def summary(table, base, reported):
    nominal = table.paid_now.sum()
    assert abs(nominal - reported) < 2e-6, (nominal, reported)
    start = base - nominal
    fields = {
        k: start + table[k].sum()
        for k in (
            "cash_early",
            "cash_late",
            "worst",
            "best",
            "stress_low",
            "stress_high",
        )
    }
    return dict(
        count=table.covered.sum(),
        candidates=len(table),
        affected=table.timing_changes.sum(),
        cash=nominal,
        receipts=table.paid_now.clip(lower=0).sum(),
        paid=-table.paid_now.clip(upper=0).sum(),
        final=base,
        zero=start,
        pay_only=start + table.paid_now.clip(upper=0).sum(),
        **fields,
    )


def majority():
    rules = pd.read_csv(T / "strategy_index.csv").rule.unique().tolist()
    assert len(rules) == 29
    out, details = [], []
    for asset in ("BTC", "ETH"):
        sym = asset + "USDT"
        rate = pd.read_csv(T / f"{asset.lower()}_funding.csv.gz")
        rate["second"] = (rate.fundingTime - ORIGIN) // 1000
        assert rate.second.is_monotonic_increasing and rate.second.is_unique
        results = pd.concat(
            [
                pd.read_csv(T / f"{asset.lower()}_{prefix}performance.csv.gz")
                for prefix in ("", "extra_")
            ]
        )
        results = results[results.scenario.eq("standard") & results.rule.isin(rules)]
        for p in ("whole", "late"):
            folder = CACHE / "paths" / sym / p / "standard"
            cases = results[results.period == p].set_index("rule")
            assert set(cases.index) == set(rules) and cases.index.is_unique
            for name in rules:
                r = cases.loc[name]
                fills = pd.read_parquet(
                    folder / f"{name}_orders.parquet", columns=["second", "lots"]
                )
                quantities = exposures(fills.second, fills.lots, rate.second)
                select = (quantities != 0).any(axis=1)
                z = rate[select].reset_index(drop=True)
                valid = z.proxy & (z.hi > 0) & (z.lo > 0)
                low, high = (
                    z.px.where(~valid, np.minimum(z.lo, z.px)),
                    z.px.where(~valid, np.maximum(z.hi, z.px)),
                )
                q = amounts(quantities[select], 0.001, z.rate, z.px, low, high)
                check = summary(q, r.final, r.received - r.paid)
                assert (
                    check["count"] == r.funding_n and abs(check["paid"] - r.paid) < 2e-6
                )
                key = dict(asset=asset, period=p, rule=name)
                out.append(dict(**key, **check))
                details.append(
                    pd.concat(
                        [z[["fundingTime", "rate", "px", "proxy"]], q], axis=1
                    ).assign(**key)
                )
    csv(pd.DataFrame(out), T / "funding_shift.csv")
    csv(pd.concat(details), T / "funding_shift_payments.csv.gz")
    print("position ledgers", len(out), flush=True)


def original_river():
    """Independently join the exchange's two public publications from phase one."""
    sources = pd.read_csv(OLD / "sources/direct.csv")
    rows = []
    for r in sources[sources.file.str.contains("RIVERUSDT_")].itertuples():
        body = (OLD / "cache" / r.file).read_bytes()
        assert hashlib.sha256(body).hexdigest() == r.sha256 and len(body) == r.bytes
        rows.extend(json.loads(body))
    direct = pd.DataFrame(rows).drop_duplicates()
    assert direct.symbol.eq("RIVERUSDT").all() and direct.fundingTime.is_unique
    packs = []
    for path in sorted((OLD / "cache/fund").glob("RIVERUSDT-fundingRate-*.zip")):
        data = path.read_bytes()
        assert (
            hashlib.sha256(data).hexdigest()
            == path.with_suffix(".CHECKSUM").read_text().split()[0]
        )
        with ZipFile(io.BytesIO(data)) as z:
            assert len(z.infolist()) == 1
            packs.append(pd.read_csv(io.BytesIO(z.read(z.infolist()[0]))))
    archive = pd.concat(packs).drop_duplicates()
    assert archive.calc_time.is_unique
    joint = direct.merge(
        archive, left_on="fundingTime", right_on="calc_time", validate="1:1"
    )
    assert np.allclose(
        joint.fundingRate.astype(float), joint.last_funding_rate, rtol=0, atol=1e-12
    )
    return joint.set_index("fundingTime")


def record(a, e, order, river):
    residual, px, _, reductions = exits(order.units, e.step, e.side, e.retry)
    assert (
        order.entry == e.entry and order.event == e.event and order.symbol == e.symbol
    )
    assert residual == order.residual and abs(order.qty - e.step * order.units) < 1e-6
    due = e.entry + HOLD
    if residual:
        reductions.append((order.done - due, residual))
    else:
        assert np.isclose(px, order.out, rtol=1e-9, atol=1e-11)
    assert order.done == due + reductions[-1][0]
    stamps = [e.entry] + [due + lag for lag, n in reductions]
    sizes = [order.units] + [-n for lag, n in reductions]
    rows = []
    for h in range((e.entry - 15) // 3600, (order.done + 15) // 3600 + 1):
        j, m = cell(a, e.row, e.day, h * 60)
        rate, offset = a.fund[j, m // 60]
        if not np.isfinite(rate):
            continue
        ms = h * 3600000 + int(offset)
        bill = ms // 1000
        if not e.entry - 15 < bill <= order.done + 15:
            continue
        mark = a.direct[j, m // 60]
        proxy = not mark > 0
        point, hi, lo, _ = a.mark[j, m // 5]
        if proxy:
            mark = point
            assert hi >= mark >= lo > 0
        else:
            lo = hi = mark
        interval = None
        if e.symbol == "RIVER":
            pair = river.loc[ms + ORIGIN]
            assert not proxy and abs(float(pair.markPrice) - mark) < 1e-8
            assert abs(float(pair.fundingRate) - rate) < 1e-12
            interval = int(pair.funding_interval_hours)
        rows.append(
            dict(
                symbol=e.symbol,
                event=e.event,
                side=e.side,
                entry=order.entry,
                done=order.done,
                bill=bill,
                ms=ms + ORIGIN,
                rate=rate,
                interval=interval,
                mark=mark,
                lo=lo,
                hi=hi,
                proxy=proxy,
                step=e.step,
                entry_distance=bill - e.entry,
                exit_distance=order.done - bill,
            )
        )
    if not rows:
        assert order.settlements == 0 and abs(order.funding) < 1e-8
        return None
    bills = [r["bill"] for r in rows]
    quantities = exposures(stamps, sizes, bills) * e.side
    return rows, quantities


def rank_account(a, events, orders, river):
    groups, inventory = [], []
    for order in orders.itertuples():
        data = record(a, events[order.event], order, river)
        if data is not None:
            rows, quantity = data
            groups.extend(rows)
            inventory.append(quantity)
    z = pd.DataFrame(groups)
    assert not z.duplicated(["symbol", "bill"]).any()
    cash = amounts(np.concatenate(inventory), z.step, z.rate, z.mark, z.lo, z.hi)
    y = pd.concat([z, cash], axis=1)
    accrual = y.groupby("event").paid_now.sum()
    assert np.allclose(
        orders.event.map(accrual).fillna(0.0), orders.funding, rtol=1e-10, atol=1e-7
    )
    assert y.covered.sum() == orders.settlements.sum()
    assert y.loc[y.proxy, "covered"].sum() == orders.proxies.sum()
    return y


def concentration(x):
    z = x.groupby("symbol", as_index=False).agg(
        trades=("event", "size"),
        winning=("pnl", lambda a: (a > 0).sum()),
        gross=("gross", "sum"),
        funding=("funding", "sum"),
        fees=("fees", "sum"),
        impact=("impact", "sum"),
        pnl=("pnl", "sum"),
        proxy_marks=("proxies", "sum"),
        settlements=("settlements", "sum"),
    )
    return z


def ranks(pilot=False):
    a = Account()
    x = candidates(a)
    river = original_river()
    dest = CACHE / "preview" if pilot else T
    fills = pd.read_csv(dest / "rank_second_orders.csv.gz", keep_default_na=False)
    totals = []
    details = []
    assets = []
    grid = {}
    for feed in ["aggregate"] if pilot else FEEDS:
        if feed != "aggressor":
            grid.clear()
            grid = tape(x, raw=feed != "aggregate")
        for lag in (62,) if pilot else DELAYS:
            events = {e.event: e for e in schedule(a, x, grid, feed, lag)}
            for part in ("whole", "late"):
                k = dict(feed=feed, lag=lag, period=part)
                g = fills[
                    (fills.feed == feed) & (fills.lag == lag) & (fills.period == part)
                ]
                cash = rank_account(a, events, g, river)
                by = concentration(g)
                final = 1000 + g.pnl.sum()
                meta = summary(cash, final, g.funding.sum())
                hi = by.loc[by.pnl.idxmax()]
                most = by.loc[by.funding.idxmax()]
                totals.append(
                    dict(
                        **k,
                        **meta,
                        top_asset=hi.symbol,
                        less_top=final - hi.pnl,
                        biggest_credit=most.symbol,
                        less_credit_asset=final - most.pnl,
                    )
                )
                details.append(cash.assign(**k))
                assets.append(by.assign(**k))
            print(feed, lag, "payments checked", flush=True)
    csv(pd.DataFrame(totals), dest / "rank_shift.csv")
    csv(pd.concat(details), dest / "rank_shift_payments.csv.gz")
    csv(pd.concat(assets), dest / "rank_contributions.csv.gz")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("group", choices=["majors", "ranks", "pilot"])
    mode = cli.parse_args().group
    if mode == "majors":
        majority()
    else:
        ranks(mode == "pilot")
