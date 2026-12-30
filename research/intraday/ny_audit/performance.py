"""Independent accounts, adverse execution, start dates and concentration."""

from dataclasses import replace
import numpy as np
import pandas as pd
from common import T, csv
from opportunities import raw, within, WINDOWS
from sim import BASE, CASES, Market, stats, run
from baselines import orders

RAW = ["raw_4", "raw_7", "raw_8", "raw_dual"]
MODELS = ["M2_4", "M2_7", "M2_8", "M2_dual", "M2_F"]
CORE = RAW + MODELS
SETS = ["all", "early", "test", "test_early", "late", "dec"]


def decisions(mode="gaps"):
    x = raw()
    v = pd.read_csv(T / f"predictions_{mode}.csv.gz", float_precision="round_trip")
    return x.merge(v, on=["date", "asset", "side", "t"], validate="one_to_one")


def mainperiod(rule):
    return "test" if rule in MODELS else "all"


def yearspan(year):
    return str(year) + "-01-01", min("2026-12-01", str(year + 1) + "-01-01")


def contribution(x):
    v = x.loc[x.status == "filled"].copy()
    total = v.net.sum()
    bymonth = v.groupby(v.date.str[:7]).net.sum().sort_values(ascending=False)
    positive = v.net.clip(lower=0).sum()
    top = v.nlargest(10, "net")

    def share(z):
        return z / total if total > 0 else np.nan

    return dict(
        best_day=top.date.iloc[0],
        best_single=top.net.iloc[0],
        best_month=bymonth.index[0],
        best_calendar=bymonth.iloc[0],
        share_top=share(top.net.iloc[0]),
        share_month=share(bymonth.iloc[0]),
        top5=top.net.iloc[:5].sum(),
        share_five=share(top.net.iloc[:5].sum()),
        top10=top.net.sum(),
        share_ten=share(top.net.sum()),
        positive_pnl=positive,
        winner_fraction_top5=top.net.iloc[:5].sum() / positive
        if positive > 0
        else np.nan,
        positive_months=(bymonth > 0).sum(),
        traded_months=len(bymonth),
        no_compound_est=v.net_bp.sum() * 0.06,
    )


def deletions(trades):
    v = trades[trades.status == "filled"]
    top = v.nlargest(10, "net")
    month = v.groupby(v.date.str[:7]).net.sum().idxmax()
    return dict(
        one=set(top.date.iloc[:1]),
        five=set(top.date.iloc[:5]),
        ten=set(top.date),
        month=set(v.loc[v.date.str[:7] == month, "date"]),
        worst=set(v.nsmallest(1, "net").date),
    )


def annual(x, rule, name, venues="gaps"):
    result = []
    start = int(WINDOWS[name][0][:4])
    for y in range(start, 2027):
        a, b = yearspan(y)
        span = x[(x.date >= a) & (x.date < b)]
        if len(span):
            s = stats(span, (a, b), span.before.iloc[0])
            result.append(
                dict(
                    data=venues,
                    rule=rule,
                    period=name,
                    year=y,
                    begin=span.before.iloc[0],
                    **s,
                )
            )
    return result


def primary():
    accounts = []
    trades = []
    events = []
    years = []
    for mode in ["gaps", "archive"]:
        m = Market(mode)
        d = decisions(mode)
        for period in SETS:
            u = d[within(d, period)]
            for rule in CORE:
                if rule in MODELS and period in ["all", "early"]:
                    continue
                if mode == "archive" and rule in RAW:
                    continue
                plans = orders(u, rule)
                for case, c in CASES.items():
                    if case != "base" and (
                        mode == "archive" or period in ["test_early", "early"]
                    ):
                        continue
                    store = case == "base" and rule in MODELS
                    x, e = run(m, plans, c, details=store, risk=True)
                    info = dict(data=mode, period=period, rule=rule, case=case)
                    accounts.append(
                        dict(**info, raw=len(u), **stats(x, period), **contribution(x))
                    )
                    if store:
                        trades.append(x.assign(**info))
                        events.append(e.assign(**info))
                    if case == "base" and (
                        period == mainperiod(rule) or (period == "test" and rule in RAW)
                    ):
                        years += annual(x, rule, period, mode)
            print("ran", mode, period, flush=True)
        del m
    csv(accounts, "performance.csv")
    csv(pd.concat(trades, ignore_index=True), "model_trades.csv.gz")
    csv(pd.concat(events, ignore_index=True), "model_events.csv.gz")
    csv(years, "years.csv")


def sensitivities(m, d):
    summary = []
    dropped = []
    starts = []
    full = {}
    for rule in CORE:
        use = ["test", "late"] + (["all"] if rule in RAW else [])
        for period in use:
            plans = orders(d[within(d, period)], rule)
            header = dict(period=period, rule=rule)
            primary, _ = run(m, plans, risk=True)
            full[period, rule] = primary
            base = stats(primary, period)
            for name, ids in deletions(primary).items():
                others = [p for p in plans if p.date not in ids]
                x, _ = run(m, others, risk=True)
                dropped.append(
                    dict(
                        **header,
                        remove=name,
                        dates="|".join(sorted(ids)),
                        initial_net=base["net"],
                        deleted_pnl=primary[primary.date.isin(ids)].net.sum(),
                        **stats(x, period),
                    )
                )
            variants = dict(
                gross=replace(BASE, fee=0, friction=0, pay=False),
                funding_only=replace(BASE, fee=0, friction=0),
                no_funding=replace(BASE, pay=False),
                taker_only=replace(BASE, friction=0),
                lower=replace(BASE, friction=1),
                fee45=replace(BASE, fee=4.5, friction=1),
                stress12=replace(BASE, fee=5, friction=7),
                severe=replace(BASE, fee=5, friction=20),
                adverse30=replace(BASE, fee=5, friction=25),
                entry6_only=replace(BASE, delay=6),
                exit6_only=replace(BASE, exit_delay=6),
                half=replace(BASE, budget=0.30),
                budget25=replace(BASE, budget=0.25),
                fixed=replace(BASE, fixed=True),
                fractional=replace(BASE, fractional=True),
                previous=replace(BASE, capacity="previous"),
                ref_prev=replace(BASE, size="before"),
                ref_open=replace(BASE, size="open"),
                adjusted=replace(BASE, fee_on_adjusted=True),
            )
            for name, c in variants.items():
                x, _ = run(m, plans, c)
                summary.append(
                    dict(
                        **header,
                        variant=name,
                        initial_net=base["net"],
                        **stats(x, period),
                    )
                )
        a, b = WINDOWS[mainperiod(rule)]
        plans = orders(d[within(d, (a, b))], rule)
        for month in pd.date_range(a, b, freq="MS", inclusive="left"):
            start = month.strftime("%Y-%m-%d")
            chosen = [p for p in plans if p.date >= start]
            if not chosen:
                continue
            x, _ = run(m, chosen, risk=True)
            starts.append(dict(rule=rule, **stats(x, (start, b))))
        print("robustness", rule, flush=True)
    csv(dropped, "leave_out.csv")
    csv(summary, "frictions.csv")
    csv(starts, "starts.csv.gz")
    attribution = []
    for (period, rule), z in full.items():
        for group, key in [
            ("asset", z.asset),
            ("side", z.side),
            ("asset_side", z.asset + np.where(z.side == 1, "+", "-")),
            ("year", z.date.str[:4]),
            ("month", z.date.str[:7]),
            ("continuation", z.extend),
        ]:
            for name, g in z.groupby(key):
                attribution.append(
                    dict(
                        period=period,
                        rule=rule,
                        group=group,
                        level=name,
                        n=len(g),
                        net=g.net.sum(),
                        gross=g.gross.sum(),
                        fee=g.commission.sum(),
                        slip=g.friction.sum(),
                        funding=g.funding.sum(),
                        win=(g.net > 0).mean(),
                        mean_bp=g.net_bp.mean(),
                        mean_win_bp=g.loc[g.net > 0, "net_bp"].mean(),
                        mean_loss_bp=g.loc[g.net < 0, "net_bp"].mean(),
                        best=g.net.max(),
                        worst=g.net.min(),
                    )
                )
    csv(attribution, "contributors.csv.gz")


if __name__ == "__main__":
    primary()
    sensitivities(Market("gaps"), decisions())
