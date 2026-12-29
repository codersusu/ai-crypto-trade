"""Reprice realized, already slipped trades. Draw no conclusions about
unseen inventory or how a changed fee would affect execution.
"""

from __future__ import annotations

import argparse
import numpy as np
import pandas as pd
from fill_tables import annotated, per, median
from fill_cohorts import transfer
from public_fills import COINS, MONTHS
from public_data import T
from market import csv

SIZES = ("all", "small")
ROLES = ("all", "mostly_maker", "mostly_taker", "mixed")
MIN_CELL = 20
LEVELS = (0, 1, 2, 4, 4.5, 5, 6, 8, 12)


def select(x, group):
    if group == "broad":
        keep = x.complete & x.flat & x.events.ge(20) & x.active_days.ge(5)
    elif group == "intraday":
        keep = x.primary
    else:
        raise KeyError(group)
    return x.loc[keep].copy()


def classify(x):
    share = x.maker_volume / x.volume
    assert (
        np.isfinite(share).all()
        and (share >= -1e-10).all()
        and (share <= 1 + 1e-10).all()
    )
    return np.select([share >= 0.8, share <= 0.2], ROLES[1:3], default="mixed")


def sections(x):
    for size in SIZES:
        sel = x.loc[x.small] if size == "small" else x
        for role in ROLES:
            z = sel.loc[sel.role == role] if role != "all" else sel
            if len(z) >= MIN_CELL:
                yield dict(size=size, role=role), z


def repriced(x):
    before = x.gross + x.funding
    budget = before / x.volume * 1e4
    fees = x.paid / x.volume * 1e4
    mixed = before - (5 * x.volume - 3 * x.maker_volume) / 1e4
    assert np.allclose(before - x.paid, x.net, rtol=1e-9, atol=1e-8)
    counts = {}
    for lev in LEVELS:
        left = before - lev * x.volume / 1e4
        counts["positive_" + str(lev).replace(".", "_")] = int(left.gt(0).sum())
    return dict(
        observations=len(x),
        unique=x.key.nunique(),
        liquidated=x.liquidated.gt(0).sum(),
        realized_positive=int(x.net.gt(0).sum()),
        two_five_positive=int(mixed.gt(0).sum()),
        positive_before_fee=int(before.gt(0).sum()),
        fees_lost=int((before.gt(0) & x.net.le(0)).sum()),
        fees_saved=int((before.le(0) & x.net.gt(0)).sum()),
        volume=x.volume.sum(),
        maker_fraction=x.maker_volume.sum() / x.volume.sum(),
        net=x.net.sum(),
        median_net=median(x.net),
        aggregate_bp=per(x.net.sum(), x.volume.sum()),
        median_bp=median(x.net / x.volume * 1e4),
        actual_fee_bp=per(x.paid.sum(), x.volume.sum()),
        builder_seen=int(x.builder.gt(0).sum()),
        builder_bp=per(x.builder.sum(), x.volume.sum()),
        fee_ex_builder_p50=median((x.paid - x.builder) / x.volume * 1e4),
        ex_builder_positive=int((x.net + x.builder).gt(0).sum()),
        fees_above_5=int(fees.gt(5.0001).sum()),
        ex_builder_above_5=int(
            ((x.paid - x.builder) / x.volume * 1e4).gt(5.0001).sum()
        ),
        fee_p10=fees.quantile(0.1),
        fee_p50=median(fees),
        fee_p90=fees.quantile(0.9),
        funding=x.funding.sum(),
        headroom_p10=budget.quantile(0.1),
        headroom_p50=median(budget),
        headroom_p90=budget.quantile(0.9),
        **counts,
    )


def summary(m):
    if len(m) < MIN_CELL:
        return None
    t = m.loc[m.match]
    active = t[t.active]
    fees = t.next_paid.sum()
    vol = t.next_volume.sum()
    adj = t.next_net + t.next_paid - (5 * t.next_volume - 3 * t.next_maker_volume) / 1e4
    return dict(
        n=len(m),
        inconsistent=len(m) - len(t),
        assessed=len(t),
        active=len(active),
        next_win=t.next_net.gt(0).sum(),
        before_fee=(t.next_net + t.next_paid).gt(0).sum(),
        two_five=adj.gt(0).sum(),
        next_win_share=t.next_net.gt(0).mean(),
        next_active_share=active.next_net.gt(0).mean(),
        median_net=median(t.next_net),
        active_median=median(active.next_net),
        sum_net=t.next_net.sum(),
        fees=fees,
        volume=vol,
        fee_bp=per(fees, vol),
        pnl_bp=per(t.next_net.sum(), vol),
        ex_top5=t.next_net.sum() - t.next_net.nlargest(5).sum(),
        nonflat=active.next_after.ne(0).sum(),
    )


def panels(c, months):
    old = None
    costs = []
    outcomes = []
    pools = {k: [] for k in ("broad", "intraday")}
    follow = {k: [] for k in pools}
    for d in months:
        x = annotated(c, d)
        for group in pools:
            z = select(x, group)
            z["role"] = classify(z)
            if old is not None:
                last = pools[group][-1].copy()
                last["primary"] = True
                g = transfer(last, x)
                follow[group].append(g)
            pools[group].append(z)
            for tag, v in sections(z):
                costs.append(
                    dict(asset=c, period=str(d)[:7], sample=group, **tag, **repriced(v))
                )
        old = d
    for group in pools:
        z = pd.concat(pools[group], ignore_index=True)
        for tag, v in sections(z):
            costs.append(
                dict(asset=c, period="pooled", sample=group, **tag, **repriced(v))
            )
        y = pd.concat(follow[group], ignore_index=True).drop_duplicates(
            "key", keep="first"
        )
        for tag, v in sections(y):
            for won, g in (
                ("positive", v[v.net > 0]),
                ("other", v[v.net <= 0]),
                ("all", v),
            ):
                r = summary(g)
                if r:
                    outcomes.append(dict(asset=c, prior=won, sample=group, **tag, **r))
    return pd.DataFrame(costs), pd.DataFrame(outcomes)


def run():
    frames = [panels(c, MONTHS) for c in COINS]
    for j, key in enumerate(["costs", "next"]):
        x = pd.concat([f[j] for f in frames], ignore_index=True)
        assert not {"address", "key", "trade_id"} & set(x)
        csv(x, T / ("public_role_" + key + ".csv"))


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    run()
