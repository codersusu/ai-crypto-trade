"""Complete registered account matrix, event-ledger reconciliations and restarts."""

import argparse
import time
import numpy as np
import pandas as pd

from archive import CACHE, TABLE
from panel import CAL, D, VOLUME
from replay import Account, OUTAGES, SCENARIOS, signal
from signals import HORIZONS, LATE, ML_START
from accounting import reconstruct, check

METRIC_START = CAL.get_loc("2021-12-01")
OI_NAMES = ("DROP", "BUILD", "OI_CTRL")
OUT = CACHE / "paths"


def origin(name):
    if name == "ML":
        return ML_START
    if name in OI_NAMES:
        return METRIC_START
    return 0


def periods(name):
    return {
        "whole": (origin(name), D),
        "late": (LATE, D),
        "validation": (ML_START, LATE),
    }


def relative(dd):
    p = np.r_[1000.0, np.asarray(dd)]
    return np.diff(np.log(p)), 1 - p[1:] / np.maximum.accumulate(p)[1:]


def ratio(a, b):
    return float(a / b) if b else np.nan


def measure(d):
    growth, dd = relative(d.nav)
    prev = np.r_[1000.0, d.nav.values[:-1]]
    total = d.sum()
    trades = int(total.opened)
    end = d.nav.iloc[-1]
    check(
        1000
        + total.price
        + total.receipts
        - total.payments
        - total.friction
        - total.penalty,
        end,
        "daily change",
    )
    result = dict(
        start=d.index[0].date(),
        end=d.index[-1].date(),
        days=len(d),
        final=end,
        cagr=np.expm1(growth.mean() * 365),
        drawdown=dd.max(),
        intraday_dd=d.bar_dd.max(),
        stress_dd=d.stress_dd.max(),
        daily_sd=np.std(growth, ddof=1) * np.sqrt(365),
        worst_date=d.index[np.argmin(growth)].date(),
        worst_day=np.expm1(np.min(growth)),
        avg_exposure=d.exposure.mean(),
        max_exposure=d.max_exposure.max(),
        turnover_per_year=np.mean(d.turnover.values / prev) * 365,
        entries=trades,
        entry_days=int((d.opened > 0).sum()),
        last_entry=d.index[d.opened > 0][-1].date() if trades else None,
        min_margin=d.worst_margin.min(),
        two_min=d.worst_two.min(),
        all_min=d.worst_all.min(),
        one_min=d.worst_one.min(),
        max_hold=d.max_duration.max(),
        breakeven_bps=ratio((end - 1000 + total.friction) * 1e4, total.turnover),
        net_per_side_bp=ratio((end - 1000) * 1e4, total.turnover),
    )
    for k in ["worst_margin", "worst_two", "worst_all", "worst_one"]:
        result[k + "_days"] = int((d[k] <= 0).sum())
    for k in [
        "price",
        "receipts",
        "payments",
        "friction",
        "fee",
        "penalty",
        "shortfall",
        "turnover",
        "requested",
        "submitted",
        "closed",
        "partial_entry",
        "partial_exit",
        "noquote",
        "no_volume",
        "min_reject",
        "step_reject",
        "busy",
        "capped",
        "forced",
        "mark_missing",
        "funding_fallback",
        "outage_skips",
        "exit_retry",
        "long_count",
        "short_count",
        "funding_events",
        "capacity_cut",
    ]:
        result[k] = total[k]
    return result


def episode_summary(ep):
    if not len(ep):
        return dict(profit_concentration=np.nan, positive_concentration=np.nan)
    group = ep.groupby(ep.symbol.str.rstrip("@")).log_contribution.sum()
    top = group.max()
    positive = group[group > 0].sum()
    return dict(
        trade_win=(ep.net > 0).mean(),
        median_net_bp=ep.net_bp.median(),
        net_bp=ep.net.sum() / ep.entry_usdt.sum() * 1e4,
        avg_entry=ep.entry_usdt.mean(),
        p95_duration=ep.hold.quantile(0.95),
        top_asset=group.idxmax() if positive > 0 else None,
        positive_concentration=top / positive if positive > 0 else np.nan,
        profit_concentration=top / group.sum() if group.sum() > 0 else np.nan,
        top_gains=ep.net.max(),
        worst_trade=ep.net.min(),
        fund_events=(ep.fund != 0).sum(),
    )


def years(d):
    out = []
    for y, g in d.groupby(d.index.year):
        k = d.index.get_loc(g.index[0])
        base = d.nav.iloc[k - 1] if k else 1000.0
        p = np.r_[base, g.nav.values]
        out.append(
            dict(
                year=y,
                days=len(g),
                opening=base,
                closing=p[-1],
                actual_return=p[-1] / base - 1,
                entries=g.opened.sum(),
                drawdown=(1 - p / np.maximum.accumulate(p)).max(),
                price=g.price.sum(),
                fund=g.receipts.sum() - g.payments.sum(),
                friction=g.friction.sum(),
                terminal=g.penalty.sum(),
            )
        )
    return out


def recovery(a, rule, period, h, ep, z):
    """Trace lots held for a simulated all-day outage, including assets dropped from rank."""
    records = []
    minute = z.minute.to_numpy(dtype=int)
    ids = a.info[z.row.to_numpy(dtype=int), 1]
    actions = z.action.to_numpy(dtype=int)
    for date in OUTAGES:
        start = CAL.get_loc(date) * 1440
        resume = start + 1440
        # The client cannot trade during an outage. Funding and compulsory
        # settlements are exchange events and continue regardless.
        assert not np.any((minute >= start) & (minute < resume) & (actions <= 2))
        if ep.empty:
            continue
        affected = ep[(ep.start < start) & (ep.end >= start)]
        for lot in affected.itertuples():
            subset = z[
                (ids == lot.symbol_id) & (minute >= lot.start) & (minute <= lot.end)
            ]
            assert subset.action.eq(1).sum() == 1
            exits = subset[subset.action == 2]
            assert not lot.terminal and len(exits) == lot.exit_fills
            fees = subset.cost.sum()
            close_usdt = (exits.signed_qty.abs() * exits.execution).sum()
            net = np.sign(lot.qty) * (close_usdt - lot.entry_usdt) + lot.fund - fees
            assert np.isclose(net, lot.net, rtol=0, atol=2e-7)
            assert np.isclose(exits.signed_qty.sum(), -lot.qty, rtol=0, atol=1e-8)
            previous = exits[exits.minute < start]
            after = exits[exits.minute >= resume]
            assert len(after) and lot.end >= resume
            after_rows = after.row.to_numpy(dtype=int)
            assert (
                a.info[after_rows, 0] == after.minute.to_numpy(dtype=int) // 1440
            ).all()
            assert (a.z.symbol.values[after_rows] == lot.symbol).all()
            reopened = int(after.minute.iloc[0])
            assert reopened >= lot.start + h
            slot = int(after_rows[0]) * 1440 + reopened % 1440
            before, now = a.tape.reshape(-1, 4)[slot - 1 : slot + 1, VOLUME]
            receipts = subset[subset.action.eq(3)]
            suspended = receipts[
                (receipts.minute >= start) & (receipts.minute < resume)
            ]
            records.append(
                dict(
                    rule=rule,
                    period=period,
                    outage=date,
                    symbol=lot.symbol,
                    opened=CAL[0] + pd.Timedelta(minutes=int(lot.start)),
                    planned=CAL[0] + pd.Timedelta(minutes=int(lot.start + h)),
                    resumed=CAL[0] + pd.Timedelta(minutes=reopened),
                    last_exit=CAL[0] + pd.Timedelta(minutes=int(lot.end)),
                    delay_mins=int(lot.end - lot.start - h),
                    ranked_on_exit=bool(a.z["rank"].iloc[after_rows[0]] >= 0),
                    qty=lot.qty,
                    already_closed=previous.signed_qty.abs().sum(),
                    resumed_qty=after.signed_qty.abs().sum(),
                    exit_fills=len(after),
                    step=after.step.iloc[0],
                    previous_volume=before,
                    first_volume=now,
                    first_close_qty=abs(after.signed_qty.iloc[0]),
                    first_px=after.execution.iloc[0],
                    last_close_qty=abs(after.signed_qty.iloc[-1]),
                    last_px=after.execution.iloc[-1],
                    entry_usdt=lot.entry_usdt,
                    exit_usdt=close_usdt,
                    friction=fees,
                    outage_settlements=len(suspended),
                    outage_fund=suspended.flow.sum(),
                    settlements=len(receipts),
                    fund=lot.fund,
                    net=lot.net,
                )
            )
    return records


def evaluate(a, name):
    then = time.monotonic()
    primary = signal(name)
    h = HORIZONS[name]
    cases = []
    audits = []
    resets = []
    base_paths = []
    annual = []
    events = []
    resumptions = []
    for period, (first, stop) in periods(name).items():
        for label, case in SCENARIOS.items():
            if period == "validation" and label not in ("base", "joint"):
                continue
            log = label in ("base", "joint", "thin", "outage", "spec", "direct")
            d, z = a.run(primary, h, first, stop, case, log=log)
            key = dict(rule=name, period=period, scenario=label)
            info = measure(d)
            if log:
                ep, stat = reconstruct(
                    a, primary, h, first, stop, case, d, z, check_stress=True
                )
                info.update(episode_summary(ep))
                if case.outage:
                    resumptions.extend(recovery(a, name, period, h, ep, z))
                audits.append(dict(**key, **stat))
                if label == "base":
                    if len(ep):
                        events.append(ep.assign(rule=name, period=period))
                    base_paths.append(
                        d.rename_axis("date")
                        .reset_index()
                        .assign(rule=name, period=period)
                    )
                    z.to_parquet(OUT / f"ledger_{name}_{period}.parquet", index=False)
                    if period == "whole":
                        annual = [dict(rule=name, **x) for x in years(d)]
            cases.append(dict(**key, **info))
    for first in np.flatnonzero(
        (CAL.day == 1) & (np.arange(D) >= origin(name)) & (np.arange(D) + 720 <= D)
    ):
        d, _ = a.run(primary, h, int(first), int(first) + 720)
        m = measure(d)
        resets.append(
            dict(
                rule=name,
                **{
                    k: m[k]
                    for k in (
                        "start",
                        "end",
                        "final",
                        "cagr",
                        "drawdown",
                        "intraday_dd",
                        "entries",
                        "min_margin",
                        "two_min",
                        "all_min",
                        "one_min",
                        "worst_margin_days",
                        "worst_two_days",
                        "worst_all_days",
                        "worst_one_days",
                        "forced",
                        "mark_missing",
                    )
                },
            )
        )
    for key, frames in {
        "scenarios": pd.DataFrame(cases),
        "audits": pd.DataFrame(audits),
        "resumption": pd.DataFrame(resumptions),
        "restarts": pd.DataFrame(resets),
        "daily": pd.concat(base_paths, ignore_index=True),
        "years": pd.DataFrame(annual),
        "trades": pd.concat(events, ignore_index=True) if events else pd.DataFrame(),
    }.items():
        frames.to_parquet(OUT / f"{key}_{name}.parquet", index=False)
    print(
        name,
        "s",
        round(time.monotonic() - then, 2),
        [
            (x["period"], round(x["cagr"], 5), x["entries"])
            for x in cases
            if x["scenario"] == "base"
        ],
        flush=True,
    )


def combine(key, names):
    return pd.concat(
        [pd.read_parquet(OUT / f"{key}_{n}.parquet") for n in names], ignore_index=True
    )


def write_csv(a, label, compressed=False):
    if compressed:
        a.to_csv(
            TABLE / (label + ".csv.gz"),
            compression=dict(method="gzip", compresslevel=6, mtime=0),
            index=False,
            float_format="%.11g",
        )
    else:
        a.to_csv(TABLE / (label + ".csv"), index=False, float_format="%.11g")


def collate(names):
    for k in [
        "resumption",
        "years",
        "scenarios",
        "audits",
        "restarts",
        "daily",
        "trades",
    ]:
        a = combine(k, names)
        write_csv(a, k, k in ["daily", "trades"])
        if k == "audits":
            print(a[["records", "orders", "funding"]].sum())
            print(a[["nav_diff", "stress_diff"]].max())
        if k == "trades":
            q = a[a.period == "whole"].copy()
            q["day"] = CAL[q.start.values // 1440]
            q["side"] = np.where(q.qty > 0, "long", "short")
            q["asset"] = q.symbol.str.rstrip("@")
            by = (
                q.groupby(["rule", "asset"])
                .agg(
                    count=("start", "size"),
                    days=("day", "nunique"),
                    net=("net", "sum"),
                    log_contribution=("log_contribution", "sum"),
                    notional=("entry_usdt", "sum"),
                    fund=("fund", "sum"),
                    cost=("cost", "sum"),
                )
                .reset_index()
            )
            write_csv(by, "attribution")
            sides = (
                q.groupby(["rule", "side"])
                .agg(
                    count=("start", "size"),
                    net=("net", "sum"),
                    log_contribution=("log_contribution", "sum"),
                    notional=("entry_usdt", "sum"),
                    fund=("fund", "sum"),
                    cost=("cost", "sum"),
                    shortfall=("shortfall", "sum"),
                )
                .reset_index()
            )
            sides["net_bp"] = sides.net / sides.notional * 10000
            write_csv(sides, "sides")
    return combine("scenarios", names)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rules", nargs="+", choices=HORIZONS, default=list(HORIZONS))
    p.add_argument("--collate", action="store_true")
    args = p.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    if args.collate:
        collate(args.rules)
    else:
        account = Account()
        for rule in args.rules:
            evaluate(account, rule)
