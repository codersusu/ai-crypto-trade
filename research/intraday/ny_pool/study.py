"""Reproduce the two-coin rule, then compare every registered rule at common costs."""

import argparse
from dataclasses import asdict

import numpy as np
import pandas as pd

from account import BASE, CASES, Book
from base import HERE, HOURS, OUT, PERIODS, SRC, YEARS, frame, read, save
from choose import RULES


def historical(b, export):
    if export:
        a = frame(HERE.parent / "ny_audit" / "tables" / "raw_trades.csv.gz")
        a = a[
            (a.data == "gaps")
            & a.rule.isin(["raw_4", "raw_7", "raw_8"])
            & a.period.isin(["all", "early", "late", "test"])
        ].copy()
        a = a.rename(
            columns=dict(
                asset="symbol",
                entry_px="entry",
                exit_px="exit",
                entry="old_entry",
                exit="old_exit",
            )
        )
        a["hours"] = a.rule.str[-1].astype(int)
        a["period"] = a.period.replace({"test": "since23"})
        cols = "period hours date symbol qty entry exit gross funding commission friction net after".split()
        save(a[cols], SRC / "baseline.csv.gz")
    prior = read("baseline", SRC)
    diff = []
    for h in HOURS:
        for period in PERIODS:
            ids = b.select("B2", period)
            path = b.path(ids, h, CASES["legacy"])
            z = b.ledger(ids, path)
            p = prior[(prior.period == period) & (prior.hours == h)].reset_index(
                drop=True
            )
            assert (
                len(z) == len(p)
                and (z.date == p.date).all()
                and (z.symbol == p.symbol).all()
            )
            fields = (
                "qty entry exit gross funding commission friction net after".split()
            )
            error = (z[fields] - p[fields]).abs().max()
            diff.append(
                dict(
                    hours=h,
                    period=period,
                    n=len(z),
                    old=p.net.sum(),
                    replay=z.net.sum(),
                    **error.to_dict(),
                )
            )
    diff = pd.DataFrame(diff)
    print("historical", len(prior), diff.iloc[:, 5:].max().to_dict(), flush=True)
    save(diff, OUT / "reconcile.csv")
    assert diff.iloc[:, 5:].max().max() < 1.0e-6


def totals(b, repair):
    table = []
    log = []
    for name, c in list(CASES.items()) + [("repair", BASE)]:
        m = b if name != "repair" else repair
        for h in HOURS:
            for rule in RULES:
                for period, span in {**PERIODS, **YEARS}.items():
                    ids = m.select(rule, span)
                    v = m.path(ids, h, c)
                    table.append(
                        dict(
                            rule=rule,
                            hours=h,
                            period=period,
                            case=name,
                            **m.summary(ids, v, span),
                        )
                    )
                    if name == "base" and period == "all":
                        z = m.ledger(ids, v)
                        z["dd"] = m.risk(ids, v)[0]
                        z.insert(0, "hours", h)
                        z.insert(0, "rule", rule)
                        log.append(z)
        print(name, len(table), flush=True)
    data = pd.DataFrame(table)
    save(data, OUT / "performance.csv.gz")
    save(data[(data.case == "base") & (data.period == "all")], OUT / "main.csv")
    save(
        pd.DataFrame([dict(case=k, **asdict(v)) for k, v in CASES.items()]),
        OUT / "assumptions.csv",
    )
    ledger = pd.concat(log, ignore_index=True)
    fields = "rule hours date symbol oid rank ret status before qty entry exit exposure gross commission friction funding penalty net after dd margin parts wait end_min forced".split()
    save(ledger[fields], OUT / "ledger.csv.gz")
    notable = ledger[
        (ledger.margin < 0.5)
        | (ledger.wait >= 60)
        | (ledger.forced > 0)
        | (ledger.status > 0)
        | (ledger.conflict > 0)
    ]
    save(notable, OUT / "exceptions.csv.gz")
    print("ledger size", len(ledger), len(notable), flush=True)


def singles(b, repair):
    all_assets = read("identities", SRC)
    rows = []
    for key in ["base", "joint", "zero", "scaled", "repair", "severe", "legacy"]:
        m = b if key != "repair" else repair
        c = CASES.get(key, BASE)
        for h in HOURS:
            for s in all_assets.symbol:
                idx = m.single.get(s, np.empty(0, dtype=int))
                for period, span in PERIODS.items():
                    ids = m.select(idx, span)
                    v = m.path(ids, h, c)
                    rows.append(
                        dict(
                            symbol=s,
                            hours=h,
                            case=key,
                            period=period,
                            **m.summary(ids, v, span),
                        )
                    )
        print("single", key, len(rows), flush=True)
    df = pd.DataFrame(rows)
    save(df, OUT / "single.csv.gz")
    tests = []
    for key in ["base", "joint", "zero", "scaled", "repair"]:
        for h in HOURS:
            z = df[(df.hours == h) & (df.case == key) & ~df.symbol.isin(["BTC", "ETH"])]
            wide = z.pivot(
                index="symbol",
                columns="period",
                values=["trades", "net", "cagr", "dd", "margin", "bankrupt"],
            )
            enough = (wide.trades.early >= 30) & (wide.trades.late >= 30)
            active = (wide.trades.early > 0) & (wide.trades.late > 0)
            for name, mask in [
                ("every", wide.trades["all"] >= 0),
                ("traded", wide.trades["all"] > 0),
                ("both", active),
                ("both30", enough),
            ]:
                core = wide[mask]
                tests.append(
                    dict(
                        case=key,
                        hours=h,
                        group=name,
                        n=len(core),
                        early=(core.net.early > 0).sum(),
                        late=(core.net.late > 0).sum(),
                        both=((core.net.early > 0) & (core.net.late > 0)).sum(),
                        all_pos=(core.net["all"] > 0).sum(),
                        median=core.net["all"].median(),
                        mean=core.net["all"].mean(),
                        median_early=core.net.early.median(),
                        median_late=core.net.late.median(),
                        median_cagr=core.cagr["all"].median(),
                        gt_50=(core.cagr["all"] >= 0.5).sum(),
                    )
                )
    save(pd.DataFrame(tests), OUT / "breadth.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--export", action="store_true")
    p.add_argument(
        "--phase", choices=["all", "reconcile", "totals", "single"], default="all"
    )
    cfg = p.parse_args()
    b = Book()
    if cfg.phase in ["reconcile", "all"]:
        historical(b, cfg.export)
    if cfg.phase != "reconcile":
        alt = Book(repair=True)
        if cfg.phase in ["totals", "all"]:
            totals(b, alt)
        if cfg.phase in ["single", "all"]:
            singles(b, alt)
