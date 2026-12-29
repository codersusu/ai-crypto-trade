"""Reprice fixed entry and partial exit legs, separately probe alternate clocks.

The inputs are realized quantities of the standard replay only. Conditioning on
a complete path can favor easier trades. Never splice these into account NAV.
"""

from __future__ import annotations

import argparse
import numpy as np
import pandas as pd
from market import csv
from quotes import CACHE, ANCHORS, D0, DELAYS, V0, VEND, targets, arrays, stem, epoch_ms
from public_data import T
from recipes import SOURCE_DATES
from channels import DATES
from maker import read, model
from execution import STEP, DAY

RULES = tuple(SOURCE_DATES) + tuple(DATES)
DELAY = np.array([100, 500, 2000, 10000, 62000, 122000])
COL = np.searchsorted(DELAYS, DELAY % 60000)
assert np.all(DELAYS[COL] == DELAY % 60000)
US0 = epoch_ms(D0) * 1000


def paths(s, period):
    folder = CACHE / "paths" / s / period / "standard"
    head = []
    legs = []
    shift = 0
    for rule in RULES:
        t = pd.read_parquet(folder / f"{rule}.parquet")
        f = pd.read_parquet(folder / f"{rule}_orders.parquet")
        f["trade"] = f.trade.astype(int) + shift
        f["second"] = f.second.astype(int)
        t["rule"] = rule
        f["rule"] = rule
        f["original"] = np.where(
            f.why.eq(0), t.want.to_numpy()[f.trade.to_numpy() - shift], np.abs(f.lots)
        )
        f["wanted"] = f.original * STEP
        t["population"] = "primary" if rule in SOURCE_DATES else "additional"
        head.append(t)
        legs.append(f)
        shift += len(t)
    h = pd.concat(head, ignore_index=True)
    f = pd.concat(legs, ignore_index=True)
    assert set(f.trade) == set(h.index)
    assert np.array_equal(f.loc[f.why == 0, "trade"], h.index)
    assert (h.entry == h.minute * 60 + 2).all()
    return h, f


def current(q, side):
    return np.where(side > 0, q[..., 4], q[..., 2]), np.where(
        side > 0, q[..., 5], q[..., 3]
    )


def feed(s):
    out = {}
    for source in ("td", "um"):
        for day, sym, _ in targets(source):
            if s != sym or (source == "td" and V0 <= day < VEND):
                continue
            k = (day - D0).days
            assert k not in out
            out[k] = (day, stem(source, day, s).with_suffix(".zst"))
    assert len(out) == 381
    return out


def price_path(a, ts, side):
    sec = ts % DAY
    offset = sec % 60
    snap = a[sec // 60, np.where(offset == 0, 0, offset + 2)]
    age_ms = (US0 + ts * 1_000_000 - snap[:, 0]) / 1.0e3
    assert (age_ms >= 0.0).all()
    return *current(snap, side), age_ms, (snap[:, 2] + snap[:, 4]) * 0.5


def mean(a):
    x = np.asarray(a)
    return float(x.mean()) if len(x) else np.nan


def runs(h, f, priced):
    qty = f.lots.to_numpy() * STEP
    side = np.sign(qty)
    key = f.trade.to_numpy()
    raw = f.reference.to_numpy()
    original = f.price.to_numpy()
    px, amount, age, mid = priced.T
    where = np.where(f.why == 0)[0]
    assert np.array_equal(key[where], np.arange(len(h)))
    eligible = h.entry.to_numpy() // DAY
    ends = h.exit.to_numpy() // DAY

    def sums(x):
        return np.bincount(key, weights=x, minlength=len(h))

    n = sums(np.ones(len(f)))
    assert (n == h.parts + 1).all()
    entry_known = (age >= 0)[where]
    all_known = sums(age >= 0) == n
    for scale, limit in [(1.0, 5000.0), (0.5, 5000.0), (1.0, 1000.0)]:
        live = (age >= 0) & (age <= limit)
        observed = live & (amount * scale >= np.abs(qty) - 1e-10)
        need = live & (amount * scale >= f.wanted.to_numpy() - 1.0e-10)
        matched = sums(observed) == n
        verified = sums(live) == n
        extra = -qty * (px - original) - np.abs(qty) * (px - original) * 0.0005
        signed = side * (px - raw) / raw * 10000
        with np.errstate(divide="ignore", invalid="ignore"):
            crossing = side * (px / mid - 1) * 10000
        base = h.after - h.before
        uses = observed[where]
        all_legs = matched[key]
        active = np.where(all_legs)
        x = h[["rule", "population"]].assign(
            eligible=entry_known,
            all_days=all_known,
            cross_day=entry_known & (eligible != ends),
            present=live[where],
            entry_observed=uses,
            entry_full=need[where],
            complete=matched,
            fresh=verified,
            entry_deviation=np.where(uses, signed[where], np.nan),
            entry_cross=np.where(uses, crossing[where], np.nan),
            legs=n,
            paired_legs=np.where(matched, n, 0),
            buy_notional=np.where(matched, h.lots * h.entry_px * STEP, np.nan),
            base=np.where(matched, base, np.nan),
            touch=np.where(
                matched, base + sums(np.where(observed, extra, 0.0)), np.nan
            ),
            base_on_available=np.where(entry_known, base, np.nan),
            base_incomplete=np.where(entry_known & ~matched, base, np.nan),
            missing=~entry_known,
            added_value=np.where(matched, sums(np.where(observed, extra, 0.0)), np.nan),
            execution_sum=np.where(
                matched, sums(np.where(observed, qty * (px - raw), 0.0)), np.nan
            ),
            leg_notional=np.where(matched, sums(np.abs(qty) * raw), np.nan),
            adverse_legs=sums((signed > 1.0) & all_legs),
            beneficial_legs=sums((signed < -1.0) & all_legs),
            paired_vs_raw=sums(np.where(all_legs, signed, 0.0)),
            paired_cross=sums(np.where(all_legs, crossing, 0.0)),
        )
        assert np.isfinite(extra[active]).all()
        group = {"depth": scale, "max_age": limit / 1000}
        for keys in (["population"], ["population", "rule"]):
            if len(keys) > 1 and (scale != 1.0 or limit != 5000.0):
                continue
            for label, d in x.groupby(keys):
                leg = d.paired_legs.sum()
                turn = d.leg_notional.sum()
                dollars = d.buy_notional.sum()
                yield {
                    **group,
                    **dict(zip(keys, label)),
                    **d[
                        "eligible missing all_days cross_day present entry_observed entry_full complete fresh legs paired_legs adverse_legs beneficial_legs".split()
                    ]
                    .sum()
                    .to_dict(),
                    "orders": len(d),
                    "entry_deviation_bp": d.entry_deviation.mean(),
                    "entry_cross_bp": d.entry_cross.mean(),
                    "paired_base": d.base.sum() if leg else np.nan,
                    "paired_quote": d.touch.sum() if leg else np.nan,
                    "delta": d.added_value.sum() if leg else np.nan,
                    "other_observed_day": d.base_incomplete.sum(),
                    "whole": base.loc[d.index].sum(),
                    "quote_net_bp": d.touch.sum() / dollars * 1.0e4
                    if dollars
                    else np.nan,
                    "improvement_bp_per_side": d.added_value.sum() / turn * 1.0e4
                    if turn
                    else np.nan,
                    "deviation_bp_per_side": d.execution_sum.sum() / turn * 1.0e4
                    if turn
                    else np.nan,
                    "avg_deviation": d.paired_vs_raw.sum() / leg if leg else np.nan,
                    "avg_cross": d.paired_cross.sum() / leg if leg else np.nan,
                }


def scheduled(h, a, fund):
    # Same direction and executed amount at each clock. Same-day only.
    n = len(h)
    if not n:
        return []
    q = h.lots.to_numpy()[:, None] * STEP
    minute = h.minute.to_numpy(dtype="i8")[:, None]
    direction = h.side.to_numpy()[:, None]
    start = minute * 60_000 + DELAY
    f, pay = fund
    rows = []

    def side(v, sign):
        ix = np.minimum((v // 60_000) - (minute // 1440) * 1440, 1439)
        snap = a[ix, COL]
        px, capacity = current(snap, sign)
        age = US0 + v * 1000 - snap[:, :, 0]
        fresh = (age >= 0) & (age <= 5.0e6)
        return px, fresh & (capacity + 1.0e-12 >= q)

    opening, seen = side(start, direction)
    for length in (15, 60, 240):
        end = start + length * 60_000
        inside = (end // 86_400_000 == start[:, :1] // 86_400_000).all(1) & (
            (start // 86_400_000) == (minute // 1440)
        ).all(1)
        close, paid = side(end, -direction)
        charges = (
            pay[f.searchsorted(end, "right")] - pay[f.searchsorted(start, "right")]
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            pnl = (
                direction * (close - opening - charges) * 10000
                - 5.0 * (opening + close)
            ) / opening
            drift = direction * (opening / opening[:, 2:3] - 1.0) * 10000
        ok = inside & (seen & paid).all(1)
        trigger = seen.all(1) & ((start // 86_400_000) == (minute // 1440)).all(1)
        rows.append(
            pd.DataFrame(
                dict(
                    rule=np.repeat(h.rule.to_numpy(), len(DELAY)),
                    population=np.repeat(h.population.to_numpy(), len(DELAY)),
                    minutes=length,
                    delay_ms=np.tile(DELAY, n),
                    same_day=np.repeat(inside, len(DELAY)),
                    all_entry=np.repeat(trigger, len(DELAY)),
                    all_pairs=np.repeat(ok, len(DELAY)),
                    net=np.where(ok[:, None], pnl, np.nan).ravel(),
                    relative_2s=np.subtract(
                        pnl,
                        pnl[:, 2:3],
                        out=np.full_like(pnl, np.nan),
                        where=ok[:, None],
                    ).ravel(),
                    entry_vs2s=np.where(trigger[:, None], drift, np.nan).ravel(),
                )
            )
        )
    return rows


def queue(h, day, s):
    info, a, decision, z = read(day, s)
    assert info["step"] == STEP
    j = h.minute.to_numpy(dtype="i8") % 1440 * 2 + (h.side.to_numpy() < 0)
    # Each call uses a unique minute and order direction. Different
    # strategies may request different sizes at exactly the same timestamp.
    rows = []
    for mode in ("through", "visible"):
        for size in h.want.unique():
            select = h.want.to_numpy() == size
            k = j[select]
            v = h.loc[select]
            order = decision[:, [2, 4]].ravel()
            y = model(
                day, s, a, decision, z, STEP, order * size * STEP, mode == "through"
            )
            eligible = y["eligible"][k]
            assert (y["quantity"][k][eligible] == size).all()
            immediate = eligible & (y["ioc_qty"][k] + 1e-10 >= y["desired"][k])
            rest = (
                y["available"][k]
                & ~y["dust"][k]
                & (y["late_qty"][k] + 1e-10 >= y["left"][k])
            )
            pair = immediate & (y["full"][k] | rest)
            conflict = v.exit.to_numpy() <= v.minute.to_numpy() * 60 + 62
            saving = y["immediate"][k] - y["mixed"][k]
            rows.append(
                pd.DataFrame(
                    dict(
                        rule=v.rule.to_numpy(),
                        population=v.population.to_numpy(),
                        model=mode,
                        eligible=eligible,
                        rejected=eligible & y["reject"][k],
                        filled=y["nonzero"][k],
                        complete=y["full"][k],
                        direct=immediate,
                        paired=pair,
                        exit_by_chase=pair & conflict,
                        saved=np.where(pair, saving, np.nan),
                        saved_when_partial=np.where(
                            pair & ~y["full"][k], saving, np.nan
                        ),
                        markout=np.where(
                            y["nonzero"][k] & y["later_ok"][k], y["after"][k], np.nan
                        ),
                    )
                )
            )
    return rows


def process(s, period):
    h, f = paths(s, period)
    active = feed(s)
    groups = f.groupby(f.second // DAY).indices
    entries = h.groupby((h.entry // DAY).astype(int)).indices
    stamp = pd.read_csv(T / f"{s[:3].lower()}_funding.csv.gz")
    rates = (
        stamp.fundingTime.to_numpy(dtype="i8") - epoch_ms(D0),
        np.r_[0.0, (stamp.rate * stamp.px).cumsum().to_numpy()],
    )
    priced = np.zeros((len(f), 4))
    priced[:, 2] = -1.0
    probes = []
    passive = []
    for i, (k, (d, file)) in enumerate(sorted(active.items())):
        if k not in groups:
            continue
        pos = groups[k]
        legs = f.iloc[pos]
        a, _ = arrays(file)
        priced[pos] = np.column_stack(
            price_path(a, legs.second.to_numpy(), np.sign(legs.lots.to_numpy()))
        )
        if k in entries:
            heads = h.iloc[entries[k]]
            probes.extend(scheduled(heads, a, rates))
            if d.day == 1:
                passive.extend(queue(heads, d, s))
        if (i + 1) % 100 == 0:
            print(s, period, i + 1, flush=True)
    tag = dict(symbol=s, period=period)
    price = pd.DataFrame(runs(h, f, priced)).assign(**tag)

    def aggregate(frames, keys, sums, means):
        table = pd.concat(frames, ignore_index=True)
        stats = []
        for more in (["population"], ["population", "rule"]):
            g = table.groupby(more + keys, sort=True)
            data = pd.concat(
                [g.size().rename("orders"), g[sums].sum(), g[means].mean()], axis=1
            )
            stats.append(data.reset_index().assign(**tag))
        return pd.concat(stats, ignore_index=True)

    flow = aggregate(
        passive,
        ["model"],
        "eligible rejected filled complete direct paired exit_by_chase".split(),
        ["saved", "saved_when_partial", "markout"],
    )
    timing = aggregate(
        probes,
        ["minutes", "delay_ms"],
        ["same_day", "all_entry", "all_pairs"],
        ["net", "relative_2s", "entry_vs2s"],
    )
    for table in (price, flow, timing):
        table["rule"] = table.rule.fillna("ALL")
    return price, flow, timing


def run():
    data = []
    for s in ANCHORS:
        for period in ("whole", "late"):
            data.append(process(s, period))
    for k, tables in zip(
        ["orders", "queue", "timing"], zip(*data, strict=True), strict=True
    ):
        df = pd.concat(tables, ignore_index=True)
        csv(df, T / ("paired_" + k + ".csv.gz"))


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    run()
