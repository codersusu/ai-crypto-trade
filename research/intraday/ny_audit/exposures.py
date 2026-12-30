"""Concentration diagnostic on existing decisions. Never rerank a dropped day."""

from dataclasses import replace
import numpy as np
import pandas as pd
from common import T, csv
from performance import CORE, RAW, decisions, yearspan
from sim import CASES, Market, run, stats
from trade_replay import TradeMarket
from opportunities import within
from baselines import orders


def cohorts(plans):
    yield "all", plans
    for s in ("BTC", "ETH"):
        yield s, [p for p in plans if p.asset == s]
    for sign, side in [(1, "long"), (-1, "short")]:
        yield side, [p for p in plans if p.side == sign]
        for s in ("BTC", "ETH"):
            yield s + "_" + side, [p for p in plans if p.asset == s and p.side == sign]


def summarize(m, plans, cost, span, **tags):
    account = {}
    base = None
    for cohort, part in cohorts(plans):
        v, _ = run(m, part, cost, risk=True)
        if cohort == "all":
            base = v.set_index("date").net
        keep = [x.date for x in part]
        original = base.loc[keep].sum()
        met = stats(v, span)
        assert met["trades"] == len(part)
        account[cohort] = dict(**tags, cohort=cohort, contribution=original, **met)
    for parts in (
        ["BTC", "ETH"],
        ["long", "short"],
        ["BTC_long", "BTC_short", "ETH_long", "ETH_short"],
    ):
        assert sum(account[j]["trades"] for j in parts) == len(plans)
        np.testing.assert_allclose(
            sum(account[j]["contribution"] for j in parts),
            account["all"]["net"],
            atol=1e-8,
        )
    return list(account.values())


def minute(d):
    m = Market("gaps")
    data = []
    for rule in CORE:
        periods = ["test", "late", "test_early", 2023, 2024, 2025, 2026]
        if rule in RAW:
            periods.extend(["all", "early", 2021, 2022])
        for period in periods:
            if isinstance(period, str):
                span = period
                subset = d[within(d, span)]
            else:
                span = yearspan(period)
                subset = d[(d.date >= span[0]) & (d.date < span[1])]
            plans = orders(subset, rule)
            for case in (
                ["base", "joint"] if period in ("test", "late", "all") else ["base"]
            ):
                data.extend(
                    summarize(
                        m,
                        plans,
                        CASES[case],
                        span,
                        rule=rule,
                        period=str(period),
                        case=case,
                        market="minute",
                        inputs="original",
                        training="minute",
                    )
                )
    return data


def tape(d):
    m = TradeMarket(d)
    score = pd.read_csv(T / "joint_scores.csv.gz", float_precision="round_trip")
    data = []
    for case in ("base", "joint"):
        c = replace(CASES[case], capacity="tape")
        for feed, training in [
            ("original", "minute"),
            ("lagged", "tape_case"),
            ("bars_rates", "tape_case"),
        ]:
            x = score[
                (score.case == case)
                & (score.training == training)
                & (score.inputs == feed)
            ].sort_values("date")
            assert np.array_equal(x.date, d.date) and np.array_equal(x.asset, d.asset)
            current = d.assign(accept=x.accept.to_numpy(), M2_bp=x.M2_bp.to_numpy())
            for span in ["test", "late", "test_early"]:
                plans = orders(current[within(current, span)], "M2_8")
                data.extend(
                    summarize(
                        m,
                        plans,
                        c,
                        span,
                        rule="M2_8",
                        period=span,
                        case=case,
                        market="tape",
                        inputs=feed,
                        training=training,
                    )
                )
    return data


if __name__ == "__main__":
    d = decisions()
    rows = pd.DataFrame(minute(d) + tape(d))
    print(
        rows[
            (rows.period == "test")
            & (rows.rule == "M2_8")
            & rows.cohort.isin(["all", "ETH", "BTC"])
        ][
            [
                "market",
                "case",
                "inputs",
                "cohort",
                "trades",
                "contribution",
                "net",
                "mtm_dd",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )
    csv(rows, "exposures.csv.gz")
