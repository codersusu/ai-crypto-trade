"""Build the portable Chinese research viewer. All inputs are local tables."""

import json

import numpy as np
import pandas as pd

from base import CAL, HERE, HOURS, OUT, PERIODS, START_CASH, read

WATCH = ("B36", "U36", "U36_range", "U_KEEP_range")
MODES = ("tape", "wide", "direction")
BASE = "minute"
DAYS = CAL.strftime("%Y-%m-%d")
MAIN = "ending cagr dd close_dd trades signals win funding friction commission gross mean_size max_wait delays assets worst margin".split()
RANGE = "annual_lo annual_hi annual_sim_lo annual_sim_hi p_max".split()


def series(z):
    y = z.set_index("date").after.reindex(DAYS).ffill().fillna(START_CASH)
    return np.rint(y.to_numpy() * 100).astype(int).tolist()


def select(r, cols):
    return {k: round(float(r[k]), 7) for k in cols}


def tag(mode, rule, h, lag):
    return f"{mode}-{rule}-{h}-{lag}"


def build():
    main = read("performance")
    extra = read("add")
    cash = pd.concat([main, extra], ignore_index=True)
    full = cash.loc[cash.case.eq("base") & cash.period.isin(PERIODS)]
    matrix = []
    for rule, g in pd.concat([full, read("baskets").query("case=='base'")]).groupby(
        "rule", sort=False
    ):
        vals = {}
        for row in g.itertuples():
            if row.period in PERIODS:
                vals[f"{row.hours}-{row.period}"] = [
                    round(row.cagr, 6),
                    round(row.dd, 6),
                    int(row.trades),
                ]
        matrix.append([rule, vals])
    ci = (
        read("family")
        .query("block==90")
        .set_index(["mode", "rule", "hours", "lag", "period", "kind"])
    )
    ledger = read("ledger")
    paired = {
        h: series(ledger[(ledger.rule == "B2") & (ledger.hours == h)]) for h in HOURS
    }
    combos = {}
    with np.load(OUT / "paired_daily.npz") as series_set:
        for mode in MODES:
            for h in HOURS:
                z = series_set[f"all_{mode}_U_KEEP_range_{h}"]
                combos[mode, h] = pd.DataFrame(
                    dict(
                        rule="U_KEEP_range",
                        date=DAYS,
                        hours=h,
                        lag=500,
                        after=START_CASH * np.exp(z.cumsum()),
                    )
                )
                a = series_set[f"all_{mode}_B2_{h}"]
                paired[f"{mode}-{h}"] = (
                    np.rint(np.exp(a.cumsum()) * START_CASH * 100).astype(int).tolist()
                )
    dates = pd.concat([read("later"), read("add_later")]).drop_duplicates(
        ["rule", "hours", "case"]
    )
    daily = pd.concat([ledger, read("add_ledger")])
    skip = read("skips").rename(columns={"skip": "drop"})
    skip["drop"] = skip["drop"].replace(
        {
            "top1": "best1",
            "top5": "best5",
            "top10": "best10",
            "best_coin": "top_coin",
            "no_short": "short",
            "no_long": "long",
        }
    )
    short = pd.concat([read("short_tape"), read("short_core")])
    matched = read("paired_accounts").query("rule=='U_KEEP_range'").assign(lag=500)
    unusual = (
        pd.concat(
            [read("tape_sensitivity"), read("paired_sensitivity").assign(lag=500)]
        )
        .query("op=='drop'")
        .rename(columns={"test": "drop"})
    )
    unusual["drop"] = unusual["drop"].replace({"best_month": "month"})
    losses = pd.concat([skip, read("add_skips")]).query("period=='all'")
    book = pd.concat([read("bbo"), read("paired_bbo")], ignore_index=True)
    viewer = {}
    for mode in [BASE, *MODES]:
        minute = mode == BASE
        data = cash.assign(lag=0) if minute else read(mode + "_accounts")
        if not minute:
            data = pd.concat([data, matched[matched["mode"] == mode]])
        tables = data.set_index(["rule", "hours", "lag", "period", "case"])
        log = daily.assign(lag=0) if minute else read(mode + "_ledger")
        if not minute:
            log = pd.concat([log, *[combos[mode, h] for h in HOURS]], ignore_index=True)
        dec = dates.assign(lag=0) if minute else short.loc[short["mode"] == mode]
        groups = (
            losses.assign(lag=0) if minute else unusual.loc[unusual["mode"] == mode]
        )
        for (rule, h, lag), z in log.loc[log.rule.isin(WATCH)].groupby(
            ["rule", "hours", "lag"]
        ):
            key = tag(mode, rule, h, lag)
            path = series(z)
            daily_close = (
                pd.Series(z.after.to_numpy(), index=z.date)
                .reindex(DAYS)
                .ffill()
                .fillna(START_CASH)
            )
            peaks = np.maximum(START_CASH, daily_close.cummax())
            under = daily_close < peaks
            days = int(under.groupby((~under).cumsum()).sum().max())
            worst = (
                daily_close / daily_close.shift(365, fill_value=START_CASH) - 1
            ).iloc[364:]
            window = {}
            for span in PERIODS:
                row = tables.loc[(rule, h, lag, span, "base")]
                cost = tables.loc[(rule, h, lag, span, "c16")]
                bounds = ci.loc[(mode, rule, h, lag, span, "standalone")]
                vs = ci.loc[
                    (mode, rule, h, lag, span, "matched" if lag == 500 else "relative")
                ]
                assert abs(row.cagr - bounds.annual_mean) < 1e-8
                window[span] = dict(
                    **select(row, MAIN),
                    **select(bounds, RANGE),
                    stress=round(cost.cagr, 6),
                    stress_dd=round(cost.dd, 6),
                    vslo=round(vs.annual_sim_lo, 6),
                    vshi=round(vs.annual_sim_hi, 6),
                )
            assert abs(path[-1] * 0.01 - window["all"]["ending"]) <= 0.005001
            drop = groups[
                (groups.lag == lag) & (groups.rule == rule) & (groups.hours == h)
            ]
            tail = {v.drop: round(v.cagr, 6) for v in drop.itertuples()}
            d = dec.loc[
                (dec.lag == lag)
                & (dec.rule == rule)
                & (dec.hours == h)
                & (dec.case == "base")
            ]
            assert len(d) == 1
            q = book.loc[
                (book.rule == rule)
                & (book.hours == h)
                & (book.case == "base")
                & book.lag.isin([0, lag or 500])
            ]
            bbo = {
                row.model: [
                    round(row.net, 2),
                    int(row.trades),
                    int(row.signals),
                    round(row.dd, 6),
                ]
                for row in q.itertuples()
            }
            assert len(bbo) == len(q) == 5
            viewer[key] = dict(
                path=path,
                days=days,
                worst_year=round(worst.min(), 6),
                worst_end=worst.idxmin(),
                window=window,
                drop=tail,
                dec=select(d.iloc[0], ["net", "dd", "trades"]),
                book=bbo,
            )
    assert len(viewer) == 75 and len(matrix) == 28
    sensitivity = {}
    for (mode, rule, h, period), x in read("costs").groupby(
        ["mode", "rule", "hours", "period"]
    ):
        sensitivity[f"{mode}-{rule}-{h}-{period}"] = {
            a.case: [round(a.cagr, 6), round(a.dd, 6)] for a in x.itertuples()
        }
    assert len(sensitivity) == 192
    restarts = {}
    for (mode, rule, h, size, case), g in read("rolling").groupby(
        ["mode", "rule", "hours", "days", "case"]
    ):
        low = g.loc[g.cagr.idxmin()]
        restarts[f"{mode}-{rule}-{h}-{size}-{case}"] = [
            len(g),
            int(g.net.gt(0).sum()),
            int(g.cagr.ge(0.5).sum()),
            round(g.cagr.median(), 6),
            round(low.cagr, 6),
            low.start,
            round(g.dd.max(), 6),
        ]
    assert len(restarts) == 192
    return dict(
        paired=paired,
        viewer=viewer,
        matrix=matrix,
        sensitivity=sensitivity,
        restarts=restarts,
    )


if __name__ == "__main__":
    content = json.dumps(
        build(), ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )
    template = (HERE / "viewer.html").read_text()
    assert template.count("@@DATA@@") == 1
    (OUT / "report.html").write_text(template.replace("@@DATA@@", content))
