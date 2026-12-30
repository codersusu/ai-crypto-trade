"""Exploratory diversification. All legs use the same starting equity each day."""

from dataclasses import replace

import numpy as np
import pandas as pd

from account import CASES, IDX, Book
from base import CAL, HOURS, OUT, PERIODS, START_CASH, save
from uncertainty import draw


def portfolio_ids(b):
    z = b.selected[b.selected.pool > 2].copy()
    z["amp"] = z.ret.abs()

    def group(order):
        x = z.sort_values(order, ascending=[True, False, True]).groupby("day").head(5)
        return [
            (int(k), np.sort(g.oid.to_numpy())) for k, g in x.groupby("day", sort=True)
        ]

    return dict(
        LIQ5=group(["day", "median30", "pool"]), MOVE5=group(["day", "amp", "pool"])
    )


def account(b, groups, h, c, span, save_legs=False):
    c = replace(c, budget=0.12)
    start, stop = span
    nbin = 288
    buf = np.zeros((5, nbin, 3))
    before = peak = flat_peak = START_CASH
    daily = np.zeros(stop - start)
    qty = day_count = winners = trades = 0
    worst = dd = flat_dd = fund = fees = penalty = gross = forced = wait = 0.0
    log = []
    thin = np.inf
    failure = False
    for d, ids in groups:
        if not (start <= d < stop):
            continue
        assert len(ids) <= 5
        buf.fill(0.0)
        records = []
        for j, oid in enumerate(ids):
            trade = b.path([oid], h, c, before, band=buf[j])[0]
            assert trade[IDX["end_min"]] < 1380
            records.append(trade)
            if save_legs:
                cols = [
                    "status",
                    "entry",
                    "exit",
                    "qty",
                    "exposure",
                    "gross",
                    "net",
                    "funding",
                    "penalty",
                    "wait",
                    "end_min",
                    "forced",
                ]
                log.append(
                    dict(
                        day=d,
                        date=CAL[d].strftime("%Y-%m-%d"),
                        oid=oid,
                        symbol=b.symbols[oid],
                        before=before,
                        **{k: trade[IDX[k]] for k in cols},
                    )
                )
        mat = np.array(records)
        done = mat[:, IDX["status"]] == 0
        qty += len(ids)
        if not done.any():
            continue
        trades += done.sum()
        day_count += 1
        worst = max(worst, mat[:, IDX["exposure"]].sum())
        wait = max(wait, mat[:, IDX["wait"]].max())
        gross += mat[:, IDX["gross"]].sum()
        fund += mat[:, IDX["funding"]].sum()
        fees += mat[:, [IDX["friction"], IDX["commission"]]].sum()
        penalty += mat[:, IDX["penalty"]].sum()
        forced += mat[:, IDX["forced"]].sum()
        pnl = mat[:, IDX["net"]].sum()
        after = before + pnl
        winners += int(pnl > 0)
        low, high, nominal = buf.sum(0).T
        assert abs(low[-1] - pnl) < 1.0e-6 and abs(high[-1] - pnl) < 1.0e-6
        paying = nominal > 0
        if paying.any():
            thin = min(thin, ((before + low[paying]) / nominal[paying]).min())
        high_water = np.maximum.accumulate(np.maximum(peak, before + high))
        dd = max(dd, (1 - (before + low) / high_water).max())
        peak = high_water[-1]
        flat_peak = max(flat_peak, after)
        flat_dd = max(flat_dd, 1 - after / flat_peak)
        if after <= 0 or (before + low).min() <= 0 or mat[:, IDX["bankrupt"]].sum() > 0:
            failure = True
            before = 0.0
            break
        daily[d - start] = np.log(after / before)
        before = after
    if not failure:
        assert abs(START_CASH * np.exp(daily.sum()) - before) < 1.0e-6
        assert abs(before - START_CASH - gross - fund + fees + penalty) < 1.0e-6
    m = dict(
        net=before - START_CASH,
        ending=before,
        cagr=(before / START_CASH) ** (365.0 / (stop - start)) - 1,
        dd=dd,
        close_dd=flat_dd,
        margin=thin,
        days=day_count,
        trades=trades,
        signals=qty,
        win=winners / day_count,
        fees=fees,
        gross=gross,
        funding=fund,
        penalty=penalty,
        forced=forced,
        exposure=worst,
        max_wait=wait,
        bankrupt=int(failure),
    )
    return m, log, daily


def main(b):
    pools = portfolio_ids(b)
    rows = []
    ledgers = []
    ci = []
    for rule, days in pools.items():
        for h in HOURS:
            for case in ["base", "joint", "severe"]:
                for period in PERIODS if case != "severe" else ["all"]:
                    detail = case == "base" and period == "all"
                    m, events, daily = account(
                        b, days, h, CASES[case], PERIODS[period], detail
                    )
                    tag = dict(rule=rule, hours=h, period=period, case=case)
                    rows.append(dict(**tag, **m))
                    if detail:
                        ledgers.append(pd.DataFrame(events).assign(rule=rule, hours=h))
                    if case == "base" and not m["bankrupt"]:
                        ids = b.select("B2", period)
                        ref = b.daily(ids, b.path(ids, h), period)
                        for width in [30, 90]:
                            pair = draw(np.stack([daily, daily - ref], axis=1), width)
                            low, high = np.expm1(
                                np.quantile(pair, [0.025, 0.975], axis=0) * 365
                            )
                            ci.append(
                                dict(
                                    **tag,
                                    block=width,
                                    lo=low[0],
                                    hi=high[0],
                                    pair_lo=low[1],
                                    pair_hi=high[1],
                                )
                            )
            print(rule, h, len(rows), flush=True)
    save(pd.DataFrame(rows), OUT / "baskets.csv")
    save(pd.DataFrame(ci), OUT / "basket_intervals.csv")
    save(pd.concat(ledgers, ignore_index=True), OUT / "basket_legs.csv.gz")


def cross_section(b):
    # Diagnostic return on independent 1000 USDT accounts, reset for each order.
    # Average same-day names first. This cannot be stacked into a single account.
    rows = []
    z = b.selected[b.selected.pool > 2]
    for h in HOURS:
        buf = []
        for oid in z.oid:
            v = b.path([oid], h)[0]
            buf.append(
                [
                    oid,
                    v[IDX["net"]] / START_CASH,
                    v[IDX["notional"]],
                    v[IDX["gross"]] / START_CASH,
                ]
            )
        a = (
            pd.DataFrame(buf, columns=["oid", "net", "usd", "gross"])
            .set_index("oid")
            .join(z[["ret", "day"]])
        )
        for name, keep in [
            ("both", a.ret != 0),
            ("long", a.ret > 0),
            ("short", a.ret < 0),
        ]:
            data = a[keep]
            for period, (start, end) in PERIODS.items():
                sample = data[data.day.between(start, end - 1)]
                g = sample.groupby("day")
                by_date = g.net.mean()
                market = g.gross.mean()
                seq = pd.Series(0.0, index=np.arange(start, end))
                seq.loc[by_date.index] = by_date
                bs = draw(seq.to_numpy(), 90)
                lower, u = np.quantile(bs, [0.025, 0.975])
                rows.append(
                    dict(
                        hours=h,
                        period=period,
                        side=name,
                        signals=len(sample),
                        days=len(by_date),
                        mean_names=len(sample) / len(by_date),
                        equal_order=sample.net.mean(),
                        equal_day=by_date.mean(),
                        median_day=by_date.median(),
                        gross_day=market.mean(),
                        mean_calendar=seq.mean(),
                        cal_lo=lower,
                        cal_hi=u,
                        positive=(by_date > 0).mean(),
                    )
                )
    save(pd.DataFrame(rows), OUT / "equal_day.csv")


if __name__ == "__main__":
    b = Book()
    main(b)
    cross_section(b)
