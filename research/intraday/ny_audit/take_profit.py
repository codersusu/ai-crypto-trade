"""Reconcile the 2% claim without accepting an unverified barrier fill."""

from dataclasses import replace
import numpy as np
import pandas as pd
from common import csv
from sim import BASE, Market, run, stats, when, trade, lots
from performance import decisions
from opportunities import within
from baselines import orders


class TargetAccount(Market):
    def __init__(self):
        super().__init__("gaps", want_spot=False)
        self.overrides = {}

    def quote(self, asset, minute, side, requested, step, case):
        key = asset, minute, side
        if key in self.overrides:
            # Forensic upper-bound convention only. Not a real limit fill.
            price, hit = self.overrides[key]
            return requested, price, 0.0, when(hit) + 59999
        return super().quote(asset, minute, side, requested, step, case)


def plan(m, orders, method):
    actions = []
    detail = []
    m.overrides.clear()
    cash = 1000.0
    for p in orders:
        start = p.t + 1
        end = start + p.duration
        b = m.bars[p.asset]
        px = b["o"][start]
        target = px * (1 + p.side * 0.02)
        if method.startswith("after_fees"):
            fee = (BASE.fee + BASE.friction) * 0.0001
            target = px * (p.side + 0.02 + fee) / (p.side - fee)
        if method.startswith("account"):
            quantity = lots(0.60 * cash / p.price, 0.001) * 0.001
            target = px + p.side * 0.02 * cash / quantity
        path = b["h" if p.side > 0 else "l"][start:end]
        if method.startswith("mark"):
            top, low = m.range(p.asset, start, end, "mark")
            path = top if p.side > 0 else low
            if method.startswith("mark_close"):
                path = m.settlement_marks(p.asset, start, end)
        if method.startswith("close"):
            path = b["c"][start:end]
        active = (b["v"][start:end] > 0) & (p.side * (path - target) >= 0)
        if not active.any() or method == "none":
            actions.append(p)
            if method.startswith("account"):
                cash = trade(m, p, BASE, cash)["after"]
            continue
        hit = start + np.argmax(active)
        if method.endswith("touch"):
            # The simulator needs increasing minute indices. If the threshold
            # was hit in the entry minute, its actual cash timestamp is still
            # the end of that minute. No settlement occurs that close to entry.
            trigger = max(hit, start + 1)
            key = p.asset, trigger, -p.side
            assert key not in m.overrides
            m.overrides[key] = target, hit
        elif method.endswith("_plus_1"):
            trigger = min(end, hit + 2)
        else:
            trigger = min(end, hit + 1)
        actions.append(replace(p, duration=int(trigger - start)))
        if method.startswith("account"):
            cash = trade(m, actions[-1], BASE, cash)["after"]
        detail.append(dict(date=p.date, hit=hit, take=trigger, target=target, price=px))
    return actions, pd.DataFrame(detail)


def main():
    m = TargetAccount()
    d = decisions()
    rows = []
    trace = []
    for rule in ["raw_4", "M2_4", "M2_8"]:
        for period in ["test", "test_early", "late"]:
            signals = d[within(d, period)]
            baseline = orders(signals, rule)
            for tag in [
                "none",
                "touch",
                "high_low_next",
                "high_low_plus_1",
                "close_next",
                "close_plus_1",
                "mark_next",
                "mark_plus_1",
                "mark_close_next",
                "mark_close_plus_1",
                "after_fees_touch",
                "after_fees_plus_1",
                "account_touch",
                "account_plus_1",
            ]:
                actions, triggered = plan(m, baseline, tag)
                trades, _ = run(m, actions, BASE, risk=True)
                info = stats(trades, period)
                rows.append(
                    dict(
                        rule=rule,
                        period=period,
                        method=tag,
                        hits=len(triggered),
                        same_minute=(triggered.hit < triggered["take"]).sum()
                        if tag.endswith("touch")
                        else np.nan,
                        **info,
                    )
                )
                if period == "test":
                    if len(triggered):
                        trades = trades.merge(
                            triggered, how="left", on="date", validate="one_to_one"
                        )
                    trace.append(trades.assign(rule=rule, method=tag))
    x = pd.DataFrame(rows)
    print(
        x.query("rule=='raw_4' and period=='test'")[
            ["method", "hits", "same_minute", "net", "mtm_dd"]
        ]
        .round(5)
        .to_string(index=False),
        flush=True,
    )
    csv(x, "take_profit.csv")
    csv(pd.concat(trace, ignore_index=True), "take_profit_trades.csv.gz")


if __name__ == "__main__":
    main()
