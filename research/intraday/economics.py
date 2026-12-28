"""Dollar and basis-point bridge for every base account and test period."""

import argparse
import numpy as np
import pandas as pd
from evaluate import combine, write_csv
from signals import HORIZONS
from accounting import check
from archive import CACHE


def hurdle(nav, turnover, target):
    """Minimum nonnegative extra bp per side at frozen daily turnover.

    This is accounting on fixed portfolio weights, not a resimulation.
    Days below the minimum or otherwise inactive get no hypothetical credit.
    """
    nav = np.asarray(nav, dtype=float)
    turnover = np.asarray(turnover, dtype=float)
    assert nav.ndim == 1 and len(nav) and turnover.shape == nav.shape
    assert np.isfinite(nav).all() and (nav > 0).all()
    assert np.isfinite(turnover).all() and (turnover >= 0).all()
    assert target >= 0
    # Factoring out the original return each day gives the same improvement
    # as adding bp * turnover / previous_nav * 1e-4 to simple returns.
    gap = np.log1p(target) * len(nav) / 365 - np.log(nav[-1] / 1000)
    if gap <= 1e-14:
        return 0.0
    scale = turnover[turnover > 0] / nav[turnover > 0] * 1e-4
    if not len(scale):
        return np.nan

    def remaining(bp):
        return gap - np.log1p(bp * scale).sum()

    low, high = 0.0, 1.0
    while remaining(high) > 0:
        high *= 2.0
    for _ in range(60):
        mid = (low + high) / 2
        if remaining(mid) > 0:
            low = mid
        else:
            high = mid
    return high


def explain(names):
    cases = combine("scenarios", names)
    trades = combine("trades", names)
    d = combine("daily", names)
    rows = []
    for q in cases[cases.scenario == "base"].itertuples():
        t = trades[(trades.rule == q.rule) & (trades.period == q.period)]
        p = d[(d.rule == q.rule) & (d.period == q.period)]
        if len(p) == 0:
            raise ValueError(q.rule)
        opening = t.entry_usdt.sum()
        prev = np.r_[1000.0, p.nav.values[:-1]]
        pieces = dict(
            reference=q.price + q.shortfall,
            execution=-q.shortfall,
            taker=-q.fee,
            half_spread=-0.0002 * q.turnover,
            slippage=-0.0005 * q.turnover,
            receipts=q.receipts,
            payments=-q.payments,
            terminal=-q.penalty,
        )
        net = q.final - 1000
        check(net, sum(pieces.values()), "unit economics")
        check(net, t.net.sum(), "episode accounting")
        last = pd.Timestamp(q.last_entry) if q.entries else pd.NaT
        after = (pd.Timestamp(q.end) - last).days if q.entries else q.days
        stopped = int(((prev < 500) & (p.open_end.values == 0)).sum())
        stats = dict(
            rule=q.rule,
            period=q.period,
            entries=q.entries,
            days=q.days,
            attempts=q.requested,
            submitted=q.submitted,
            active_days=q.entry_days,
            last_entry=q.last_entry,
            days_after_last=after,
            days_under_floor_flat=stopped,
            entry_notional=opening,
            avg_exposure=q.avg_exposure,
            max_exposure=q.max_exposure,
            turnover=q.turnover,
            turnover_per_year=q.turnover_per_year,
            **pieces,
            net=net,
        )
        for k, amount in [
            *pieces.items(),
            ("net", net),
            ("friction", -q.friction),
            ("fund", q.receipts - q.payments),
        ]:
            stats[k + "_bp"] = amount / opening * 1e4 if opening else np.nan
        stats.update(
            breakeven_side_bp=q.breakeven_bps,
            breakeven_first_side_bp=(net + q.friction + q.shortfall) * 1e4 / q.turnover
            if q.turnover
            else np.nan,
            profitable_trades=(t.net > 0).sum(),
            median_bp=t.net_bp.median(),
            trade_p01=t.net_bp.quantile(0.01),
            trade_p99=t.net_bp.quantile(0.99),
            ex_best_day=net - (p.nav.values - prev).max(),
            ex_worst_day=net - (p.nav.values - prev).min(),
            worst_day_bp=q.worst_day * 1e4,
            worst_date=q.worst_date,
        )
        for target in (0, 50, 100):
            stats[f"extra_{target}_bp"] = hurdle(
                p.nav.values, p.turnover.values, target / 100
            )
        rows.append(stats)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check-subset", nargs="+", choices=HORIZONS)
    names = p.parse_args().check_subset
    a = explain(names or list(HORIZONS))
    if names:
        a.to_parquet(CACHE / "preview_economics.parquet", index=False)
    else:
        write_csv(a, "economics")
    print(
        a.query("period=='late'")[
            [
                "rule",
                "days_under_floor_flat",
                "reference_bp",
                "execution_bp",
                "friction_bp",
                "fund_bp",
                "net_bp",
            ]
        ]
        .round(2)
        .to_string(index=False)
    )
