"""Clock-paired order book evidence for the original signals. No compounding here.

All signals survive as attempts. Only paired opportunities enter each price
comparison. Where possible also retain an entry-only filter with a prespecified
minute proxy at fixed exit so unavailable exit size cannot select on returns.
"""

from __future__ import annotations

import argparse
import json
import numpy as np
import pandas as pd
from quotes import V0, VEND, ROOT, D0, DELAYS, epoch_ms, targets, sha, arrays, stem
from public_data import T, SRC
from market import csv
from queue_data import AT2, table
from maker import threshold, model, files
from panel import panel, CLOSE, VOLUME, OPEN, VWAP
from replay import signal
from signals import HORIZONS

TIMES = np.array([500, 2000, 10000, 62000, 122000])
WIDTHS = np.searchsorted(DELAYS, TIMES % 60000)
assert np.all(DELAYS[WIDTHS] == TIMES % 60000)
ANCHOR = 1
FEE = 5.0


def ages(d, a):
    target = epoch_ms(d) * 1000 + np.arange(1440)[:, None] * 60_000_000 + DELAYS * 1000
    z = (target - a[:, :, 0]) / 1e6
    assert np.all(z >= 0)
    return z


def stats(r, a, y, d):
    age = ages(d, a)
    keep = age[:, AT2] <= 5
    k = a[keep, AT2]
    prices = (k[:, 4] + k[:, 2]) * 0.5
    diff = (k[:, 4] - k[:, 2]) / prices * 10000
    quantity = np.minimum(k[:, 2] * k[:, 3], k[:, 4] * k[:, 5])
    lag = (k[:, 1] - k[:, 0]) / 1e3
    err = epoch_ms(d) * 1000 + np.arange(1440) * 60_000_000 + 900_000 - y[:, 1]
    assert (err >= 0).all()

    def q(t, p):
        return np.quantile(t, p) if len(t) else np.nan

    return dict(
        provider=r["provider"],
        day=d,
        symbol=r["symbol"],
        group=r["rank"],
        messages=r["messages"],
        grid=len(a),
        observed=int(keep.sum()),
        fresh1=int((age[:, AT2] <= 1).sum()),
        usable_pre=int(((y[:, 0] > 0) & (err <= 5_000_000)).sum()),
        lag50_ms=q(lag, 0.5),
        lag95_ms=q(lag, 0.95),
        age95_s=q(age[keep, AT2], 0.95),
        spread50=q(diff, 0.5),
        spread95=q(diff, 0.95),
        spread99=q(diff, 0.99),
        total_spread=diff.sum(),
        depth50=q(quantity, 0.5),
        small50=int((quantity < 50).sum()),
        small150=int((quantity < 150).sum()),
        small300=int((quantity < 300).sum()),
    )


def compare_feed(a, b, d, s):
    t1, t2 = ages(d, a), ages(d, b)
    # Predetermined minute marks, no interpolation of vendors' timestamps.
    rows = []
    for ms in (0, 100, 500, 2000, 10000):
        j = DELAYS.tolist().index(ms)
        active = (t1[:, j] <= 5) & (t2[:, j] <= 5)
        lhs = a[active, j]
        rhs = b[active, j]
        mismatch = (lhs[:, [2, 4]] != rhs[:, [2, 4]]).any(1)
        size = (lhs[:, [3, 5]] != rhs[:, [3, 5]]).any(1)
        deviation = abs((lhs[:, 2] + lhs[:, 4]) / (rhs[:, 2] + rhs[:, 4]) - 1) * 10000
        assert np.isfinite(deviation).all()

        def q(x):
            return np.quantile(x, 0.95) if len(x) else np.nan

        rows.append(
            dict(
                symbol=s,
                day=d,
                clock_ms=ms,
                both=int(active.sum()),
                price_diff=mismatch.sum(),
                size_diff=size.sum(),
                over1=(deviation > 1).sum(),
                mean_abs=np.mean(deviation) if len(deviation) else np.nan,
                p95_abs=q(deviation),
            )
        )
    return rows


def funding(t, r, slot, duration, deltas):
    start = slot * 60_000 + deltas
    end = start + duration * 60_000
    current = t["fund"][r]
    mark = t["mark"][r]
    value = np.zeros(len(deltas))
    for j in np.flatnonzero(np.isfinite(current[:, 0])):
        at = j * 3_600_000 + current[j, 1]
        in_pos = (start < at) & (at <= end)
        value[in_pos] += current[j, 0] * mark[j * 12, 0]
    return value


def select(levels, side):
    return (levels[:, 4], levels[:, 5]) if side > 0 else (levels[:, 2], levels[:, 3])


def trip(tape, r, step, floor, d, s, group, rule, slot, side, book, age):
    minute = slot * 15
    horizon = HORIZONS[rule]
    prev = tape["minute"][r if minute else r - 1, (minute - 1) % 1440]
    ref = prev[CLOSE]
    good = step > 0 and ref > 0 and prev[VOLUME] > 0
    # Lagged volume only. Available display size is checked separately.
    size = (
        step * np.floor(min(150.0 / ref, prev[VOLUME] * 0.001) / step + 1.0e-10)
        if good
        else 0
    )
    admit = good and size > 0 and size * ref >= floor - 1e-8
    entry = minute + TIMES // 60_000
    exit_ = entry + horizon
    keep = exit_ < 1440
    e = np.minimum(entry, 1439)
    b = np.minimum(exit_, 1439)
    q0 = book[e, WIDTHS]
    q1 = book[b, WIDTHS]
    ep, ev = select(q0, side)
    xp, xv = select(q1, -side)
    fresh_e = age[e, WIDTHS]
    fresh_x = age[b, WIDTHS]
    funds = funding(tape, r, minute, horizon, TIMES)
    funded = np.isfinite(funds)
    # A sensitivity with a predetermined minute VWAP/first-trade worse side,
    # charged 12 bp on exit in total. This is not a guaranteed alternative fill.
    minute_out = tape["minute"][r, b]
    backup = (
        np.minimum(minute_out[:, OPEN], minute_out[:, VWAP])
        if side > 0
        else np.maximum(minute_out[:, OPEN], minute_out[:, VWAP])
    )
    mids = (q0[:, 2] + q0[:, 4]) * 0.5
    midx = (q1[:, 2] + q1[:, 4]) * 0.5
    with np.errstate(divide="ignore", invalid="ignore"):
        wait = side * (mids / ref - 1) * 1e4
        cross = side * (ep / mids - 1) * 1e4
        mid = side * (midx - mids - funds) / mids * 1.0e4
        primary = (side * (xp - ep - funds) * 1.0e4 - FEE * (ep + xp)) / ep
        fallback = (side * (backup - ep - funds) * 1.0e4 - FEE * ep - 12 * backup) / ep
    base = dict(
        day=d,
        slot=int(slot),
        side=int(side),
        horizon=int(horizon),
        month=d.strftime("%Y-%m"),
        group=group,
        rule=rule,
        symbol=s,
        period="late"
        if d.year >= 2025
        else "validation"
        if d.year == 2024
        else "early",
        admitted=bool(admit),
        inside=bool(keep.all()),
    )
    for depth, timeout in [(1.0, 5), (0.5, 5), (1.0, 1)]:
        send = (
            admit
            & (entry < 1440)
            & (fresh_e <= timeout)
            & (ev * depth + 1.0e-10 >= size)
        )
        take = (
            send & keep & (fresh_x <= timeout) & (xv * depth + 1.0e-10 >= size) & funded
        )
        all_entry = send.all()
        all_exit = take.all()
        proxy = (
            all_entry
            and keep.all()
            and funded.all()
            and (minute_out[:, VOLUME] > 0).all()
            and (backup > 0).all()
        )
        for j, ms in enumerate(TIMES):
            yield dict(
                **base,
                depth=depth,
                max_age=timeout,
                delay_ms=ms,
                entered=bool(send[j]),
                both=bool(take[j]),
                common_entry=bool(all_entry),
                common=bool(all_exit),
                proxy=bool(proxy),
                signed_wait=wait[j] if all_entry else np.nan,
                touch=cross[j] if all_entry else np.nan,
                mid_funded=mid[j] if all_exit else np.nan,
                net_own=primary[j] if take[j] else np.nan,
                net_common=primary[j] if all_exit else np.nan,
                diff_from_2s=primary[j] - primary[ANCHOR] if all_exit else np.nan,
                proxy_net=fallback[j] if proxy else np.nan,
            )


def original(t, rank, r, d, s, step, group, a, flow):
    age = ages(d, a)
    day = (d - D0).days
    lo = threshold(s, d)
    passive = []
    active = []
    for rule, v in t["sig"].items():
        choices = v[day * 96 : (day + 1) * 96, rank - 1]
        for j in np.flatnonzero(choices):
            direction = int(choices[j])
            active.extend(
                trip(t, r, step, lo, d, s, group, rule, int(j), direction, a, age)
            )
            if flow:
                k = 30 * j + int(direction < 0)
                for mode, x in flow.items():
                    cap = x["desired"][k]
                    immediate = x["eligible"][k] and x["ioc_qty"][k] >= cap
                    crossed = (
                        x["available"][k]
                        and not x["dust"][k]
                        and x["late_qty"][k] >= x["left"][k]
                    )
                    compare = immediate and (x["full"][k] or crossed)
                    passive.append(
                        dict(
                            day=d,
                            rule=rule,
                            group=group,
                            model=mode,
                            eligible=bool(x["eligible"][k]),
                            rejected=bool(x["reject"][k] and x["eligible"][k]),
                            fill=bool(x["nonzero"][k]),
                            full=bool(x["full"][k]),
                            direct=bool(immediate),
                            paired=bool(compare),
                            saved=(
                                x["immediate"][k] - x["mixed"][k] if compare else np.nan
                            ),
                        )
                    )
    return active, passive


def cost_table(frame, columns):
    numeric = [
        "signed_wait",
        "touch",
        "mid_funded",
        "net_own",
        "net_common",
        "diff_from_2s",
        "proxy_net",
    ]
    counts = [
        "admitted",
        "inside",
        "entered",
        "both",
        "common_entry",
        "common",
        "proxy",
    ]
    f = frame.groupby(columns)
    a = pd.concat(
        [
            f.size().rename("signals"),
            f[counts].sum(),
            f[numeric].mean(),
            f.net_common.median().rename("median_net"),
        ],
        axis=1,
    ).reset_index()
    return a


def occupancy(minutes, entered, horizon):
    """Reserve entry until the planned exit. Do not inspect exit quality."""
    out = np.zeros(len(minutes), dtype=bool)
    until = -1
    assert np.all(np.diff(minutes) > 0)
    for i, (minute, ok) in enumerate(zip(minutes, entered, strict=True)):
        if ok and minute > until and minute + horizon < 1440:
            out[i] = True
            until = minute + horizon
    return out


def concentration(primary):
    x = primary[primary.delay_ms == 2000].copy()
    x = x.sort_values(["day", "symbol", "rule", "slot"]).reset_index(drop=True)
    mask = np.zeros(len(x), dtype=bool)
    for (_, _, rule), f in x.groupby(["day", "symbol", "rule"], sort=False):
        mask[f.index] = occupancy(
            15 * f.slot.to_numpy(), f.entered.to_numpy(), HORIZONS[rule]
        )
    out = []
    for period, g in [("whole", x), *x.groupby("period")]:
        for (group, rule), q in g.groupby(["group", "rule"]):
            for scope, selection in (
                ("common", q.common.to_numpy()),
                ("own", q.entered.to_numpy()),
                ("separate", mask[q.index]),
            ):
                t = q.loc[selection]
                ok = t[t.both]
                d = ok.groupby("day").net_own.agg(["sum", "mean", "size"])
                rest = d.drop(d["sum"].idxmax()) if len(d) else d
                out.append(
                    dict(
                        period=period,
                        group=group,
                        rule=rule,
                        scope=scope,
                        signals=len(q),
                        entries=len(t),
                        incomplete=len(t) - len(ok),
                        fills=len(ok),
                        dates=len(d),
                        symbols=ok.symbol.nunique(),
                        total_bp=ok.net_own.sum(),
                        mean_bp=ok.net_own.mean(),
                        daily_mean_bp=d["mean"].mean(),
                        largest_count=d["size"].max() if len(d) else 0,
                        best_day=d["sum"].idxmax() if len(d) else None,
                        max_day_bp=d["sum"].max(),
                        rest_n=rest["size"].sum(),
                        rest_mean=rest["sum"].sum() / rest["size"].sum()
                        if len(rest)
                        else np.nan,
                    )
                )
    return pd.DataFrame(out)


def run(probe=None):
    rows = table()
    t = dict(
        minute=panel("minute"),
        fund=panel("fund"),
        mark=panel("mark"),
        sig={rule: signal(rule) for rule in HORIZONS},
    )
    sources = []
    daily = []
    control = []
    passes = []
    events = []
    for p in ("rank", "td", "um"):
        for i, (d, s, tag) in enumerate(targets(p)):
            if probe and i >= probe:
                break
            key = stem(p, d, s)
            if probe and not key.with_suffix(".json").exists():
                continue
            rec = json.loads(key.with_suffix(".json").read_text())
            assert rec["parser"] == sha(ROOT / "bookscan.cpp") and rec[
                "derived"
            ] == sha(key.with_suffix(".zst"))
            sources.append(rec)
            a, y = arrays(key.with_suffix(".zst"))
            daily.append(stats(rec, a, y, d))
            rank, r, step = rows[((d - D0).days, s)]
            group = "liquid" if p != "rank" else "alts"
            if p == "td" and V0 <= d < VEND:
                um = stem("um", d, s).with_suffix(".zst")
                if um.exists():
                    control.extend(compare_feed(arrays(um)[0], a, d, s))
            # The vendor is the queue sample. Only one source enters the paired
            # price estimate, with the exchange archive taking precedence.
            flow = {}
            if p != "um":
                path, _ = files(d, s)
                if not probe or path.exists():
                    z = np.load(path)["flow"]
                    for label in ["visible", "strict"]:
                        flow[label] = model(
                            d, s, a, y, z, step, 150.0, label == "strict"
                        )
            a0, b0 = original(t, rank, r, d, s, step, group, a, flow)
            if not (p == "td" and V0 <= d < VEND):
                events.extend(a0)
            passes.extend(b0)
            if (i + 1) % 100 == 0:
                print(p, i + 1, len(events), len(passes), flush=True)
    data = pd.DataFrame(events)
    maker = pd.DataFrame(passes)
    costs = cost_table(data, ["group", "depth", "max_age", "delay_ms"])
    if probe:
        print(len(data), len(maker), len(daily), len(control))
        return
    assert len(sources) == 995 and len(control) == 100
    csv(pd.DataFrame(sources), SRC / "book_archives.csv.gz")
    csv(pd.DataFrame(daily), T / "book_days.csv.gz")
    csv(pd.DataFrame(control), T / "book_overlap.csv")
    csv(costs, T / "legacy_arrival.csv")
    primary = data.loc[(data.depth == 1) & (data.max_age == 5)]
    csv(concentration(primary), T / "legacy_clusters.csv")
    csv(
        cost_table(primary, ["rule", "group", "delay_ms"]),
        T / "legacy_arrival_rules.csv",
    )
    csv(
        cost_table(primary, ["period", "group", "delay_ms"]),
        T / "legacy_arrival_periods.csv",
    )
    f = maker.groupby(["group", "rule", "model"])
    tab = pd.concat(
        [
            f.size().rename("attempts"),
            f[["eligible", "rejected", "fill", "full", "direct", "paired"]].sum(),
            f.saved.mean().rename("saving_bp"),
            f.saved.median().rename("median_bp"),
        ],
        axis=1,
    ).reset_index()
    csv(tab, T / "legacy_queue.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--probe", type=int)
    run(p.parse_args().probe)
