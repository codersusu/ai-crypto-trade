"""Event-level return decomposition: unscaled observations, never a portfolio.

A signal has no knowledge about exit availability. We report coverage,
missing exits and a separate adverse fallback rather than pruning the rules.
"""

import argparse
import numpy as np
import pandas as pd

from archive import CACHE
from panel import CAL, D, OPEN, VWAP, VOLUME, MO, calendar, panel
from signals import HORIZONS, LATE, ML_START
from evaluate import write_csv
from notices import eligible, exchange_times


def legs(sig, hold, offset=2, lag=0):
    z, r = calendar()
    m = panel("minute").reshape(-1, 4)
    fund = panel("fund")
    mark = panel("mark")
    sig = eligible(sig, hold)
    slots, j = np.nonzero(sig)
    t = slots * 15 + offset + lag
    keep = t + hold < D * 1440
    t, slots, j = t[keep], slots[keep], j[keep]
    side = sig[slots, j]
    row = r[slots // 96, j]
    # The next row has the same listing ID for cross-day inventory.
    i = row * 1440 + t % 1440
    end = i + hold
    assert np.all(z.id.values[end // 1440] == z.id.values[row])
    p0 = m[i, OPEN]
    p1 = m[end, OPEN]
    in0 = (p0 > 0) & (m[i, VOLUME] > 0)
    out0 = (p1 > 0) & (m[end, VOLUME] > 0) & (t + hold < exchange_times(z)[row, 1])
    a = side * np.maximum(side * p0, side * m[i, VWAP])
    b = side * np.minimum(side * p1, side * m[end, VWAP])
    funding = np.zeros(len(i))
    missing_mark = np.zeros(len(i), bool)
    # First instant of an hour belongs to the old position, even on exit.
    for h in range(1, hold // 60 + 2):
        test = (i // 60 + h) * 60 <= end
        hour = i[test] // 60 + h
        rate = fund[hour // 24, hour % 24, 0]
        px = mark[hour // 24, (hour % 24) * 12, MO]
        missing_mark[test] |= np.isfinite(rate) & ~(px > 0)
        funding[test] -= np.where(np.isfinite(rate), side[test] * px * rate, 0)
    ok = in0 & out0 & ~missing_mark
    first = 1e4 * side * (p1 / p0 - 1)
    price = 1e4 * side * (b / a - 1)
    fee = 12 * (1 + b / a)
    fr = 1e4 * funding / a
    model = price + fr - fee
    # Size screen is a diagnostic only; it never determines the event sample.
    cap = (
        np.minimum.reduce([m[k, VOLUME] for k in (i - 1, i, end - 1, end)]) * 0.001 * a
    )
    return pd.DataFrame(
        dict(
            slot=slots,
            day=slots // 96,
            end_day=(t + hold) // 1440,
            rank=j + 1,
            side=side,
            symbol=z.symbol.values[row],
            entry=in0,
            exit=out0,
            valid=ok,
            cap50=ok & (cap >= 50),
            first_bp=np.where(ok, first, np.nan),
            price_bp=np.where(ok, price, np.nan),
            fund_bp=np.where(ok, fr, np.nan),
            fees_bp=np.where(ok, fee, np.nan),
            net_bp=np.where(ok, model, np.nan),
            adverse_bp=np.where(
                ok, model, np.where(in0, np.where(side > 0, -10000, -50000), 0.0)
            ),
        )
    )


def summarize(g):
    x = g[g.valid]
    if not len(x):
        return dict(n=len(g), valid=0, days=0, skipped=len(g), net_bp=np.nan)
    d = x.groupby("day").net_bp.mean()
    slots = x.groupby("slot").net_bp.mean()
    ex = d.drop(d.idxmax())
    return dict(
        n=len(g),
        valid=len(x),
        days=len(d),
        slots=len(slots),
        skipped=int((~g.entry).sum()),
        exit_absent=int((g.entry & ~g.exit).sum()),
        first_bp=x.first_bp.mean(),
        price_bp=x.price_bp.mean(),
        fees_bp=x.fees_bp.mean(),
        fund_bp=x.fund_bp.mean(),
        net_bp=x.net_bp.mean(),
        median_bp=x.net_bp.median(),
        day_bp=d.mean(),
        ex_top_day_bp=ex.mean(),
        slot_bp=slots.mean(),
        win=(x.net_bp > 0).mean(),
        adverse_bp=g.adverse_bp.mean(),
        cap50=g.cap50.mean(),
        p01_bp=x.net_bp.quantile(0.01),
        p99_bp=x.net_bp.quantile(0.99),
        worst_day=d.min(),
        best_day=d.max(),
    )


def events(name):
    x = np.load(CACHE / f"signal_{name}.npy", mmap_mode="r")
    out = []
    dates = []
    h = HORIZONS.get(name, 60)
    for hold in [15, 60, 240]:
        allowed = eligible(x, hold)
        a = legs(allowed, hold, offset=0 if name == "IRON" else 2)
        for period, lo, hi in [
            ("whole", 0, D),
            ("early", 0, ML_START),
            ("validation", ML_START, LATE),
            ("late", LATE, D),
        ]:
            # Exclude an evaluation that would have to borrow an exit price
            # from a later period. Keep the untruncated count for transparency.
            g = a[(a.day >= lo) & (a.end_day < hi)]
            raw = x[lo * 96 : hi * 96]
            signals = allowed[lo * 96 : hi * 96]
            for side, b, total, initial in [
                ("both", g, np.count_nonzero(signals), np.count_nonzero(raw)),
                ("long", g[g.side == 1], np.sum(signals > 0), np.sum(raw > 0)),
                ("short", g[g.side == -1], np.sum(signals < 0), np.sum(raw < 0)),
            ]:
                assert total >= len(b)
                out.append(
                    dict(
                        rule=name,
                        hold=hold,
                        period=period,
                        side=side,
                        raw_signals=initial,
                        notice_blocked=initial - total,
                        before_boundary=total,
                        crosses_end=total - len(b),
                        **summarize(b),
                    )
                )
            if hold == h:
                xday = (
                    g[g.valid]
                    .groupby("day")
                    .agg(
                        n=("net_bp", "size"),
                        first=("first_bp", "mean"),
                        price=("price_bp", "mean"),
                        fund=("fund_bp", "mean"),
                        net=("net_bp", "mean"),
                    )
                )
                xday["date"] = CAL[xday.index]
                xday["rule"] = name
                xday["period"] = period
                dates.append(xday.reset_index(drop=True))
        if hold == h:
            a.to_parquet(CACHE / f"leg_{name}.parquet", index=False)
    y = pd.DataFrame(out)
    y.to_parquet(CACHE / f"event_{name}.parquet", index=False)
    pd.concat(dates, ignore_index=True).to_parquet(
        CACHE / f"eventday_{name}.parquet", index=False
    )
    print(
        name,
        y.query("side=='both' and period=='whole'")[
            ["hold", "n", "valid", "days", "net_bp"]
        ].to_string(index=False),
        flush=True,
    )


def sampling_days(history):
    """Regroup LIQ by the underlying first-day data file.

    A snapshot seen at 23:59 is acted upon the next UTC day. It does
    not represent another independently sampled liquidation tape.
    """
    s = history[history.rule.eq("LIQ")].copy()
    assert s.date.dt.day.isin([1, 2]).all()
    s["file_day"] = s.date.dt.to_period("M").dt.to_timestamp()
    s["next_day"] = s.n.where(s.date.dt.day.eq(2), 0)
    cols = ["first", "price", "fund", "net"]
    s[cols] = s[cols].mul(s.n, axis="index")
    q = s.groupby(["period", "file_day"], as_index=False)[
        ["n", "next_day", *cols]
    ].sum()
    assert (q.n > 0).all()
    q[cols] = q[cols].div(q.n, axis="index")
    q.rename(columns={k: k + "_bp" for k in cols}, inplace=True)
    return q


def collate():
    names = list(HORIZONS) + ["IRON"]
    for s, k in [("event", "events"), ("eventday", "event_days")]:
        y = pd.concat(
            [pd.read_parquet(CACHE / f"{s}_{n}.parquet") for n in names],
            ignore_index=True,
        )
        write_csv(y, k, k == "event_days")
        if k == "event_days":
            write_csv(sampling_days(y), "liquidation_windows")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--rules",
        nargs="+",
        choices=list(HORIZONS) + ["IRON"],
        default=list(HORIZONS) + ["IRON"],
    )
    p.add_argument("--collate", action="store_true")
    args = p.parse_args()
    if args.collate:
        collate()
    else:
        for name in args.rules:
            events(name)
