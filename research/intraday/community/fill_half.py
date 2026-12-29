"""Follow the January cohort through July. No identity data leave the join.

PnL per wallet and contract. No assumption about deposits, margin, linked
accounts, other venues, exposure, or unobserved portfolio hedges.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from fill_collect import monthly_rates, fees, next_month
from fill_math import SCALE
from fill_tables import annotated
from public_fills import MONTHS, COINS, END
from public_data import T, epoch_ms
from market import csv

FIELDS = "cash volume maker_volume paid listed opposite liquidated".split()


def one(frame, balance, price, close, coupon):
    """Align the union of previously selected keys; missing means no trade.

    A position surviving a month without any execution still has both mark
    variation and funding.  When there are trades, check the source's
    opening balance against the previous month's ending balance.
    """
    now = frame.set_index("key").reindex(balance.index)
    active = now.events.notna()
    same = ~active | (now.complete.eq(True) & now.before.eq(balance))
    end = now.after.where(active, balance).astype("int64")
    assert end.index.equals(balance.index)
    z = now[FIELDS].fillna(0.0).copy()
    z["active"] = active.astype(int)
    z["carry_idle"] = (~active & balance.ne(0)).astype(int)
    z["primary"] = now.primary.eq(True).astype(int)
    z["match"] = same
    z["funding"] = now.funding.where(active, -balance / SCALE * coupon)
    z["gross"] = z.cash + end / SCALE * close - balance / SCALE * price
    z["net"] = z.gross + z.funding - z.paid
    k = same & active
    np.testing.assert_allclose(
        z.loc[k, "net"], now.loc[k, "net"], rtol=1.0e-9, atol=1.0e-6
    )
    return z, end


def paths(c, months=MONTHS):
    f = annotated(c, months[0])
    selected = f.loc[f.primary].set_index("key").copy()
    assert selected.after.eq(0).all() and selected.before.eq(0).all()
    bal = selected.after.astype("int64")
    first = bal.copy()
    prices = monthly_rates(END)
    asset = prices[prices.asset.eq(c)].sort_values("ms")
    parts = []
    last = None
    for d in months[1:]:
        stop = next_month(d)
        rate = fees(asset, c, d, stop)
        start = rate.mark.iat[0]
        if last is not None:
            assert start == last
        last = asset[asset.ms.ge(epoch_ms(stop))].mark.iat[0]
        y = annotated(c, d)
        v, bal = one(y, bal, start, last, (rate.oracle * rate.rate).sum())
        parts.append(v)
        del y
    x = sum((z.drop(columns="match") for z in parts))
    x["match"] = np.logical_and.reduce([z.match for z in parts])
    x["end"] = bal
    x["positive_months"] = np.sum([z.net > 0 for z in parts], axis=0)
    x["two_halves"] = (sum(z.net for z in parts[:3]) > 0) & (
        sum(z.net for z in parts[3:]) > 0
    )
    cash = x.cash + bal / SCALE * last + x.funding - x.paid
    np.testing.assert_allclose(x.net, cash, atol=1e-6, rtol=1e-9)
    assert first.eq(0).all() and x.index.equals(selected.index)
    return selected, x


def labels(first):
    maker = first.maker_volume / first.volume
    return dict(
        all=first.primary,
        profit=first.net.gt(0.0),
        loss=first.net.lt(0.0),
        top=first.top,
        bottom=first.bottom,
        maker80=maker.ge(0.80),
        taker80=maker.le(0.20),
        small=first.small,
        small_profit=first.small & first.net.gt(0.0),
        small_loss=first.small & first.net.lt(0.0),
    )


def facts(x):
    y = x[x.match]
    n = len(x)
    active = y.active.gt(0)
    before = y.gross + y.funding
    schedule = (5 * y.volume - 3 * y.maker_volume) / 1e4
    positive = y.net.gt(0)
    many = y.primary.ge(3)
    count = int(positive.sum())
    missing = n - len(y)
    return dict(
        initial=n,
        verified=len(y),
        unknown=missing,
        active=active.sum(),
        active_months=y.active.sum(),
        every_month=y.active.eq(6).sum(),
        carry_only_months=y.carry_idle.sum(),
        open_end=y.end.ne(0).sum(),
        stopped=y.active.eq(0).sum(),
        any_liquidated=y.liquidated.gt(0).sum(),
        wins_liquidated=(positive & y.liquidated.gt(0)).sum(),
        positive=count,
        negative=y.net.lt(0).sum(),
        sign_low=count / n,
        sign_high=(count + missing) / n,
        positive_active=count / active.sum() if active.sum() else np.nan,
        prior_commission=before.gt(0).sum(),
        posted=(before - y.listed).gt(0).sum(),
        uniform=(before - schedule).gt(0).sum(),
        other_ties=(y.net + y.opposite).gt(0).sum(),
        both=y.two_halves.sum(),
        four=y.positive_months.ge(4).sum(),
        all_six=y.positive_months.eq(6).sum(),
        active_style=many.sum(),
        positive_style=(many & positive).sum(),
        both_style=(many & y.two_halves).sum(),
        total_net=y.net.sum(),
        total_without_five=y.net.sort_values().iloc[:-5].sum(),
        volume=y.volume.sum(),
        gross=y.gross.sum(),
        funding=y.funding.sum(),
        paid=y.paid.sum(),
        paid_bp=y.paid.sum() / y.volume.sum() * 1e4 if y.volume.sum() else np.nan,
        median_net=y.net.median(),
        median_net_active=y.loc[active, "net"].median(),
        median_bp=(y.net / y.volume).median(),
        pooled_bp=y.net.sum() * 1e4 / y.volume.sum() if y.volume.sum() else np.nan,
    )


def main():
    assert len(MONTHS) == 7
    rows = []
    for c in COINS:
        base, x = paths(c)
        for label, mask in labels(base).items():
            if mask.sum() >= 20:
                rows.append(dict(asset=c, group=label, **facts(x.loc[mask])))
    csv(pd.DataFrame(rows), T / "public_half.csv")


if __name__ == "__main__":
    main()
