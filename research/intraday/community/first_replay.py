"""Conditionally observable forced-order events. No portfolio aggregation."""

from __future__ import annotations

import argparse
import numpy as np
import pandas as pd

from first_data import prices, eligible, Account
from cascade_first import SUB, EXITS, RETRY, arrivals
from cascade_data import START, END, PERIODS
from public_data import T
from market import csv
from uncertainty import weights

MAIN = "10"
TESTS = [
    "gross",
    "funding",
    "frictionless",
    "fee_only",
    "net",
    "stress",
    "adverse",
    "break_even",
]


def capacity(tick, step):
    if not (tick[0] > 0):
        return 0
    return int(np.floor(0.01 * tick[3] / (step * tick[0]) + 1e-10))


def exits(units, step, side, ticks):
    left = units
    value = bad = 0.0
    done = []
    for j in np.flatnonzero(ticks[:, 0] > 0):
        t = ticks[j]
        cap = min(left, capacity(t, step))
        if not cap:
            continue
        value += cap * t[0]
        bad += cap * t[2 if side == 1 else 1]
        left -= cap
        done.append((int(j), cap))
        if not left:
            break
    return left, value / units, bad / units, done


def settlement(a, row, day, entry, due, units, done):
    """Old position pays first in the second of a settlement. Long cash sign."""
    paid = count = proxies = 0
    last = due + done[-1][0]
    for h in range(entry // 3600, last // 3600 + 1):
        r = row + h // 24 - day
        assert np.array_equal(a.info[r], [h // 24, a.info[row, 1]])
        rate, delay = a.fund[r, h % 24]
        if not np.isfinite(rate):
            continue
        t = h * 3600 + int(delay // 1000)
        if not entry < t <= last:
            continue
        open_units = units - sum(taken for j, taken in done if due + j < t)
        assert 0 < open_units <= units
        px = a.direct[r, h % 24] if a.direct is not None else np.nan
        if not (px > 0):
            px = a.mark[r, (h % 24) * 12, 0]
            proxies += 1
        if not (px > 0):
            return np.nan, count + 1, proxies
        paid += rate * px * open_units / units
        count += 1
    return -paid, count, proxies


def effects(side, px, out, worse, worse_out, carry, bp):
    """In basis points on executed capital. Fee based on actual execution notional."""
    gross = 1e4 * side * (out - px) / px
    funding = 1e4 * side * carry / px

    def both(p, q, slip, fee):
        p = p * (1 + side * slip / 1e4)
        q = q * (1 - side * slip / 1e4)
        return (side * (q - p + carry) * 1e4 - fee * (p + q)) / px

    return dict(
        gross=gross,
        funding=funding,
        frictionless=gross + funding,
        fee_only=both(px, out, 0, 5),
        net=both(px, out, bp, 5),
        stress=both(px, out, 7, 5),
        adverse=both(worse, worse_out, bp, 5),
        break_even=(gross + funding) / (1 + out / px),
    )


def evaluate(a, g, time, book, *, same_aggressor=False):
    records = []
    for lag, seconds in arrivals(g).items():
        for r, t in zip(g.itertuples(), seconds):
            row = int(r.row)
            assert a.info[row, 0] == r.day and t * 1000 >= r.stamp
            assert t // 60 < a.hours[row, 0], "known or surprise restriction"
            i = np.searchsorted(time, t)
            assert time[i] == t
            tick = book[i, 1 if r.side == 1 else 2] if same_aggressor else book[i]
            units = min(int(r.lots), capacity(tick, r.step))
            for hold in EXITS:
                d = dict(
                    asset=r.asset,
                    symbol=r.symbol,
                    event=r.event,
                    day=r.day,
                    side=r.side,
                    lag=lag,
                    hold=hold,
                    wait=t - r.stamp / 1000,
                    request=r.notional,
                    qty_ratio=units / r.lots,
                    px=tick[0],
                    entered=units > 0,
                    partial=0 < units < r.lots,
                    filled=units * r.step * tick[0],
                )
                records.append(d)
                if not units:
                    d["status"] = "empty" if tick[0] <= 0 else "thin"
                    continue
                due = t + hold * 60
                lo = np.searchsorted(time, due)
                assert time[lo] == due and time[lo + RETRY - 1] == due + RETRY - 1
                view = book[lo : lo + RETRY]
                if same_aggressor:
                    view = view[:, 2 if r.side == 1 else 1]
                left, out, wo, done = exits(units, r.step, r.side, view)
                if left:
                    d.update(status="unresolved", residual=left * r.step * tick[0])
                    continue
                assert (due + done[-1][0]) // 60 < a.hours[row, 1], (
                    "compulsory settlement"
                )
                c, count, proxies = settlement(a, row, int(r.day), t, due, units, done)
                if not np.isfinite(c):
                    d.update(status="missing_mark", residual=units * r.step * tick[0])
                    continue
                d.update(
                    status="roundtrip",
                    out=out,
                    exit_wait=done[-1][0],
                    settlements=count,
                    proxies=proxies,
                    **effects(
                        r.side,
                        tick[0],
                        out,
                        tick[1 if r.side == 1 else 2],
                        wo,
                        c,
                        3 if r.asset == "alts" else 1,
                    ),
                )
    return records


def collect(majors):
    a = Account()
    x = eligible(majors)
    out = []
    for g, t, y in prices(x):
        out.extend(evaluate(a, g, t, y))
        print(g.symbol.iat[0], len(g), len(out), flush=True)
    stats = pd.DataFrame(out)
    assert len(stats) == len(x) * len(EXITS) * len(arrivals(x))
    stats.to_parquet(
        SUB / ("results_major.parquet" if majors else "results_alt.parquet"),
        index=False,
    )
    return stats


def sampling(day, columns, start, end, samples):
    index = np.asarray(day) - start
    assert np.all((index >= 0) & (index < end - start))
    n = np.bincount(index, minlength=end - start)
    mean_count = samples @ n
    result = {}
    for name, val in columns.items():
        total = np.bincount(index, weights=np.asarray(val), minlength=end - start)
        ratio = np.divide(
            samples @ total,
            mean_count,
            out=np.full(len(samples), np.nan),
            where=mean_count > 0,
        )
        p, q = np.nanquantile(ratio, [0.025, 0.975])
        result[name + "_low"] = p
        result[name + "_high"] = q
    return result


def review(z):
    samples = {k: weights(END - START, k) for k in (30, 90)}
    all_events = []
    comparisons = []
    ci = []
    for (asset, hold), g in z.groupby(["asset", "hold"]):
        assert not g.duplicated(["event", "lag"]).any()
        base = g[g.lag.eq(MAIN)].set_index("event")
        for lag, h in g.groupby("lag"):
            meta = dict(asset=asset, hold=hold, lag=lag)
            assert set(base.index) == set(h.event)
            for period, (start, end) in PERIODS.items():
                k = h[h.day.between(start, end - 1)]
                if k.empty:
                    continue
                ok = k[k.status.eq("roundtrip")].copy()
                top = np.sort(ok.net.values)[:-5]
                costs = 1 + ok.out / ok.px
                gap = k.status.isin(["unresolved", "missing_mark"])
                data = dict(
                    **meta,
                    period=period,
                    signals=len(k),
                    days=k.day.nunique(),
                    entered=k.entered.sum(),
                    partial=k.partial.sum(),
                    no_print=k.status.eq("empty").sum(),
                    thin=k.status.eq("thin").sum(),
                    unresolved=gap.sum(),
                    residual=k.get("residual", pd.Series(dtype=float)).sum(),
                    roundtrip=len(ok),
                    active=ok.day.nunique(),
                    mean_seconds=k.wait.mean(),
                    p95_seconds=k.wait.quantile(0.95),
                    fill_ratio=k.qty_ratio.mean(),
                    wait_exit=ok.exit_wait.mean(),
                    max_exit=ok.exit_wait.max(),
                    requested=k.request.sum(),
                    filled=k.filled.sum(),
                    settlements=ok.settlements.sum(),
                    proxies=ok.proxies.sum(),
                    positive=ok.net.gt(0).sum(),
                    median=ok.net.median(),
                    net_ex5=np.mean(top) if len(top) else np.nan,
                    **ok[TESTS].mean().to_dict(),
                    pooled_limit=ok.frictionless.sum() / costs.sum()
                    if len(ok)
                    else np.nan,
                )
                all_events.append(data)
                a = base.loc[k.event].reset_index()
                b = k.reset_index(drop=True)
                assert np.array_equal(a.event, b.event)
                pair = a.status.eq("roundtrip") & b.status.eq("roundtrip")
                main_only = (a.status.eq("roundtrip") & ~pair).sum()
                other_only = (b.status.eq("roundtrip") & ~pair).sum()
                a, b = a[pair], b[pair]
                saved = a.side * (a.px - b.px) / a.px * 1e4
                delta = b.net - a.net
                comparisons.append(
                    dict(
                        **meta,
                        period=period,
                        both=len(a),
                        main_only=main_only,
                        other_only=other_only,
                        active=a.day.nunique(),
                        saved_entry=saved.mean(),
                        saved_median=saved.median(),
                        main_mean=a.net.mean(),
                        other_mean=b.net.mean(),
                        difference=delta.mean(),
                        main_only_net=base.loc[k.event]
                        .reset_index()
                        .net.where(~pair)
                        .mean(),
                        other_only_net=k.reset_index(drop=True).net.where(~pair).mean(),
                    )
                )
                if period == "whole":
                    assert len(ok) and len(a)
                    for block, w in samples.items():
                        ci.append(
                            dict(
                                **meta,
                                block=block,
                                **sampling(
                                    ok.day,
                                    dict(net=ok.net, free=ok.frictionless),
                                    start,
                                    end,
                                    w,
                                ),
                                **sampling(
                                    a.day,
                                    dict(saved=saved, difference=delta),
                                    start,
                                    end,
                                    w,
                                ),
                            )
                        )
    return (pd.DataFrame(all_events), pd.DataFrame(comparisons), pd.DataFrame(ci))


def report(z, kind):
    out = T if kind == "combine" else SUB
    for name, df in zip(["results", "pairs", "bounds"], review(z)):
        csv(df, out / ("first_" + name + ".csv"))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("sample", choices=["alts", "majors", "combine"])
    k = cli.parse_args().sample
    if k == "combine":
        z = pd.concat(
            [pd.read_parquet(SUB / f"results_{s}.parquet") for s in ("alt", "major")],
            ignore_index=True,
        )
    else:
        z = collect(k == "majors")
    report(z, k)


if __name__ == "__main__":
    main()
