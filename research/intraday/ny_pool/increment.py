"""Exploratory attribution follow-up with existing, fixed signals only."""

from dataclasses import replace

import numpy as np
import pandas as pd

from account import BASE, CASES, IDX, Book
from base import CAL, HOURS, OUT, PERIODS, SRC, YEARS, N, read, save
from breakdown import result
from later import scheduled
from uncertainty import bands, draw


def choices(b, ratio):
    p = b.picks
    u = p.U36.to_numpy()
    core = p.B2.to_numpy()
    good = (b.x.bars.to_numpy().reshape(-1, N)[:, :2] == 35).all(1)
    eligible = np.isin(u, ratio.oid[ratio.ratio < 2])
    quiet = np.where((core < 0) & good, u, -1)
    safe = np.where(eligible, quiet, -1)
    return {
        "U_ADD": quiet,
        "U_KEEP": np.where(core >= 0, core, quiet),
        "U_ADD_range": safe,
        "U_KEEP_range": np.where(core >= 0, core, safe),
        "U_BUSY": np.where(core >= 0, u, -1),
        "U36_range": np.where(eligible, u, -1),
    }


def runs(b, which, spans, cases):
    accounts = []
    for rule, picks in which.items():
        for h in HOURS:
            for period, span in spans.items():
                ids = b.select(picks[picks >= 0], span)
                for case, c in cases.items():
                    path = b.path(ids, h, c)
                    row = b.summary(ids, path, span)
                    if period == "dec":
                        row.pop("cagr")
                        row.pop("conflict")
                    accounts.append(
                        dict(rule=rule, hours=h, period=period, case=case, **row)
                    )
    return pd.DataFrame(accounts)


def tests(b, which):
    logs = []
    slices = []
    certainty = []
    sign = np.sign(b.x.ret.to_numpy())
    month = CAL.strftime("%Y-%m").to_numpy()
    for period in PERIODS:
        items = []
        cols = []
        for h in HOURS:
            baseline = b.select("B2", period)
            v = b.daily(baseline, b.path(baseline, h), period)
            for name, p in which.items():
                ids = b.select(p[p >= 0], period)
                path = b.path(ids, h)
                y = b.daily(ids, path, period)
                pref = dict(rule=name, hours=h, period=period)
                for kind, t in [("absolute", y), ("vs_B2", y - v)]:
                    cols.append(dict(**pref, metric=kind))
                    items.append(t)
                byday = np.log1p(path[:, IDX["net"]] / path[:, IDX["before"]])
                coin = b.symbols[ids]
                winners = np.argsort(-byday, kind="stable")
                ranks = (
                    pd.Series(byday).groupby(coin).sum().sort_values(ascending=False)
                )
                mm = month[b.days[ids]]
                best = pd.Series(byday).groupby(mm).sum().idxmax()
                for key, skipped in {
                    "best1": np.isin(ids, ids[winners[:1]]),
                    "best5": np.isin(ids, ids[winners[:5]]),
                    "best10": np.isin(ids, ids[winners[:10]]),
                    "top_coin": coin == ranks.index[0],
                    "top3_coins": np.isin(coin, ranks.index[:3]),
                    "month": mm == best,
                    "long": sign[ids] > 0,
                    "short": sign[ids] < 0,
                    "LUNA": coin == "LUNA@",
                    "ETH": coin == "ETH",
                }.items():
                    slices.append(
                        dict(
                            **pref,
                            drop=key,
                            count=skipped.sum(),
                            top=ranks.index[0],
                            month=best,
                            **result(b, ids[~skipped], h, period),
                        )
                    )
                if period == "all":
                    z = b.ledger(ids, path)
                    logs.append(
                        z[
                            "oid date symbol before net after wait exposure margin".split()
                        ].assign(hours=h, rule=name)
                    )
        a = np.array(items).T
        for width in [30, 90]:
            out = pd.DataFrame(cols)
            stats = bands(a, draw(a, width))
            out["block"] = width
            for key, values in stats.items():
                if key in ["mean", "lo", "hi", "sim_lo", "sim_hi"]:
                    out[key] = np.expm1(values * 365)
            certainty.append(out)
    save(pd.concat(logs), OUT / "add_ledger.csv.gz")
    save(pd.DataFrame(slices), OUT / "add_skips.csv.gz")
    save(pd.concat(certainty), OUT / "add_intervals.csv")


def main():
    b = Book()
    rules = choices(b, read("risk_day", SRC))
    save(runs(b, rules, {**PERIODS, **YEARS}, CASES), OUT / "add.csv.gz")
    print("new accounts", flush=True)
    tests(b, rules)
    print("increments", flush=True)
    x = read("later_opens", SRC)
    feat, p = scheduled(x)
    dec = Book(override=(x, feat, p, SRC / "later.npz"))
    save(
        runs(
            dec,
            choices(dec, x),
            {"dec": (0, 27)},
            {k: CASES[k] for k in ["base", "joint"]},
        ),
        OUT / "add_later.csv",
    )
    active = {k: b.picks[k].to_numpy() for k in ["B2", "B36", "U36"]}
    active["U36_range"] = rules["U36_range"]
    variants = {
        "legacy": CASES["legacy"],
        "prior1": replace(BASE, price=3, share=0.01),
        "vwap1": replace(BASE, share=0.01),
        "prior01": CASES["first"],
        "base": BASE,
    }
    save(runs(b, active, PERIODS, variants), OUT / "capacity.csv")


if __name__ == "__main__":
    main()
