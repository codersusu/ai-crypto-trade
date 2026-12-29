"""Unknown USD-M fee switch. No changes to the previously filled legs.

This is conditional cash attribution, NOT a new position sizing simulation.
Each actual simulated leg is dated separately, including partial exits.
"""

from datetime import date
import numpy as np
import pandas as pd

from public_data import D0, D1, T
from market import csv

FIRST = date(2023, 6, 1)
MID = date(2024, 4, 29)
LAST = date(2026, 5, 2)
DAYS = (D1 - D0).days
SWITCH = pd.date_range(FIRST, LAST)
CASES = {"regular": 1.0, "bnb": 0.9}


def scan(turn, final, scale):
    assert turn.shape == (DAYS,) and np.all(turn >= 0)
    cumulative = np.r_[0.0, np.cumsum(turn)]
    before = cumulative[(FIRST - D0).days : (LAST - D0).days + 1]
    after = cumulative[-1] - before
    saved = (before * (5 - 4 * scale) + after * (5 - 5 * scale)) / 1e4
    adjusted = final + saved
    assert len(SWITCH) == len(adjusted) and (np.diff(adjusted) >= -1e-8).all()
    return saved, adjusted


def run(stem):
    def read(tag):
        return pd.read_csv(T / f"{stem}_{tag}.csv.gz")

    ledger = read("daily")
    ledger = ledger[ledger.period == "whole"]
    report = read("performance")
    report = report[
        (report.period == "whole") & (report.scenario == "standard")
    ].set_index("rule", verify_integrity=True)
    index = pd.read_csv(T / "strategy_index.csv")
    report = report[
        report.index.isin(index.loc[index.asset.eq(stem[:3].upper()), "rule"])
    ]
    fills = read("fills")
    out = []
    full = []
    for rule, r in report.iterrows():
        days = ledger[ledger.rule == rule]
        x = fills[fills.rule == rule]
        assert list(days.day) == list(range(DAYS)) and days.symbol.eq(r.symbol).all()
        currency = x.lots.abs() * 0.001 * x.price
        turn = np.bincount(
            (x.second // 86400).astype(int), weights=currency, minlength=DAYS
        )
        np.testing.assert_allclose(turn, days.turnover, atol=2e-6, rtol=1e-10)
        np.testing.assert_allclose(
            [turn.sum(), turn.sum() * 0.0005, days.nav.iloc[-1]],
            [r.turnover, r.fee, r.final],
            atol=2e-6,
            rtol=1e-10,
        )
        for tag, scale in CASES.items():
            saved, balance = scan(turn, r.final, scale)
            mid = SWITCH.get_loc(pd.Timestamp(MID))
            any_profit = np.flatnonzero(balance > 1000)
            out.append(
                dict(
                    symbol=r.symbol,
                    rule=rule,
                    case=tag,
                    days=DAYS,
                    fills=len(x),
                    standard=r.final,
                    turnover=turn.sum(),
                    fee=r.fee,
                    dates=len(SWITCH),
                    early=balance[0],
                    middle=balance[mid],
                    late=balance[-1],
                    min_saved=saved[0],
                    mid_saved=saved[mid],
                    max_saved=saved[-1],
                    profitable=len(any_profit),
                    first_positive=SWITCH[any_profit[0]].date()
                    if len(any_profit)
                    else "",
                    peak_cagr=(balance[-1] / 1000) ** (365 / DAYS) - 1,
                    peak_net=balance[-1] - 1000,
                )
            )
            full.append(
                pd.DataFrame(
                    dict(
                        switch=SWITCH,
                        case=tag,
                        asset=r.symbol,
                        rule=rule,
                        final=balance,
                    )
                )
            )
    return out, full


def main():
    rows = []
    paths = []
    for stem in ("btc", "eth", "btc_extra", "eth_extra"):
        x, y = run(stem)
        rows.extend(x)
        paths.extend(y)
    summary = pd.DataFrame(rows)
    assert (
        len(summary) == 116 and not summary.duplicated(["symbol", "rule", "case"]).any()
    )
    charts = []
    for (tag, t), u in pd.concat(paths, ignore_index=True).groupby(
        ["case", "switch"], sort=True
    ):
        assert len(u) == 58
        best = u.loc[u.final.idxmax()]
        charts.append(
            dict(
                case=tag,
                switch=t.date(),
                profitable=int((u.final > 1000).sum()),
                median=u.final.median(),
                asset=best.asset,
                rule=best.rule,
                final=best.final,
            )
        )
    csv(summary, T / "fee_window.csv")
    csv(pd.DataFrame(charts), T / "fee_calendar.csv.gz")
    for tag, q in summary.groupby("case"):
        print(
            tag,
            len(SWITCH),
            [int((q[k] > 1000).sum()) for k in ("standard", "early", "middle", "late")],
        )
        print(
            q[q.late > 1000][
                [
                    "symbol",
                    "rule",
                    "standard",
                    "early",
                    "middle",
                    "late",
                    "first_positive",
                    "peak_cagr",
                ]
            ].to_string(index=False)
        )


if __name__ == "__main__":
    main()
