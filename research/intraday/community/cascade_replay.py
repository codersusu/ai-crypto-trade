"""Fixed cross-venue pressure and cheap-price-proxy tests, with 487 day blocks."""

from __future__ import annotations

import argparse
import numpy as np
import pandas as pd
from cascade_events import book, price_signals, pressure_signals
from cascade_data import MAJORS, PERIODS, START, END, read
from execution import grid, Case, replay
from ledger import verify
from research import stat
from recipes import W
from public_data import T
from market import load, csv
from uncertainty import logret, weights, inference

CASES = {
    "standard": Case(5, 1, 10),
    "gross": Case(0, 0, 10),
    "fee_only": Case(5, 0, 10),
    "stress": Case(5, 7, 10),
    "wait2": Case(5, 1, 2),
    "wait120": Case(5, 1, 120),
}


def evaluate(c, m, rows):
    y = grid(m)
    days = []
    trades = []
    performance = []
    audit = []
    liquid = pressure_signals(rows, c)
    price = price_signals(m.bars[W:])
    coverage = []
    for source, events in [("liquidation", liquid), ("price", price)]:
        when, sign = events
        assert np.all(when >= START * 1440 + 61)
        alt = price if source == "liquidation" else liquid
        other = pd.Series(alt[1], index=alt[0]).reindex(when)
        coverage.append(
            pd.DataFrame(
                dict(
                    asset=c,
                    source=source,
                    minute=when,
                    reversal=sign,
                    other=other.fillna(0).to_numpy(),
                    minute_return=m.bars[W + when - 1, 3] / m.bars[W + when - 1, 0] - 1,
                )
            )
        )
        for h in (60, 15, 240):
            for rule in ("reverse", "continue"):
                path = book(events, rule == "reverse", h, len(y))
                for period, (start, end) in PERIODS.items():
                    count = ((when >= start * 1440) & (when < end * 1440)).sum()
                    for scenario, cfg in CASES.items():
                        tag = dict(
                            asset=c,
                            source=source,
                            rule=rule,
                            hold=h,
                            period=period,
                            scenario=scenario,
                        )
                        d, r, f = replay(path, m.seconds, y, cfg, start, end)
                        result = stat(d, r)
                        check = verify(d, r, f, cfg, y, m.seconds)
                        audit.append(dict(**tag, **check))
                        nmonths = (
                            16 if period == "whole" else (5 if period == "y25" else 11)
                        )
                        # Descriptive surplus before data costs. Not a forecast.
                        performance.append(
                            dict(
                                **tag,
                                **result,
                                candidate_signals=count,
                                surplus_month=(result["final"] - 1000) / nmonths,
                            )
                        )
                        if scenario == "standard":
                            days.append(
                                d[["nav", "stress", "entries", "turnover"]].assign(
                                    day=np.arange(start, end), **tag
                                )
                            )
                            if period == "whole":
                                trades.append(r.assign(**tag))
        print(c, source, len(when), flush=True)
    for name, obj in [
        ("performance", pd.DataFrame(performance)),
        ("accounting", pd.DataFrame(audit)),
        ("daily", pd.concat(days, ignore_index=True)),
        ("events", pd.concat(coverage, ignore_index=True)),
        ("trades", pd.concat(trades, ignore_index=True)),
    ]:
        csv(
            obj,
            T
            / (
                "cascade_"
                + c.lower()
                + "_"
                + name
                + (".csv.gz" if name in ("daily", "events", "trades") else ".csv")
            ),
        )


def joint():
    main = []
    totals = []
    for prefix in ("btc", "eth", "alt"):
        root = "cascade_" + prefix + "_"
        daily = pd.read_csv(T / (root + "daily.csv.gz"))
        p = pd.read_csv(T / (root + "performance.csv"))
        p = p[
            (p.period == "whole")
            & (p.scenario == "standard")
            & (p.source == "liquidation")
            & (p.hold == 60)
        ]
        totals.append(p)
        selection = daily[
            (daily.period == "whole")
            & (daily.source == "liquidation")
            & (daily.hold == 60)
        ]
        main.append(selection)
    paths = pd.concat(main).pivot(index="day", columns=["asset", "rule"], values="nav")
    assert paths.shape == (END - START, 6) and np.array_equal(
        paths.index, np.arange(START, END)
    )
    d = logret(paths.to_numpy())
    summary = pd.concat(totals).set_index(["asset", "rule"]).reindex(paths.columns)
    np.testing.assert_allclose(summary.final, paths.iloc[-1], rtol=1e-8)
    base = summary[["trades", "final", "cagr", "surplus_month", "stress"]].reset_index()
    out = []
    for block in (30, 90):
        tab = inference(d, 365, block, weights(len(d), block))
        np.testing.assert_allclose(tab.estimate, base.cagr, atol=1e-8)
        out.append(pd.concat([base, tab], axis=1))
    csv(pd.concat(out, ignore_index=True), T / "uncertainty_cascade.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("asset", choices=(*MAJORS, "combine"))
    arg = p.parse_args()
    if arg.asset == "combine":
        joint()
    else:
        evaluate(
            arg.asset,
            load(arg.asset + "USDT", collect_seconds=True, rebuild=False),
            read(),
        )
