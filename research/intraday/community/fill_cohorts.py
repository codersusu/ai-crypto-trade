"""Monthly marked portfolios. Eligibility is fixed before the observation month."""

from __future__ import annotations

import numpy as np
import pandas as pd

from fill_math import QUAL, STAT, SCALE, stitch


def month_table(daily, partial, funding, open_mark, close_mark, equity):
    assert len(daily) == len(partial)
    blocks = []
    for i, day in enumerate(daily):
        r = day.copy().set_index("key")
        r["joined"] = 0.0
        if i + 1 < len(daily):
            cross = stitch(partial[i], partial[i + 1])
            if not cross.empty:
                x = cross.set_index("key")
                cols = x.columns
                assert (r.index.get_indexer(x.index) >= 0).all()
                r.loc[x.index, cols] = r.loc[x.index, cols].to_numpy() + x.to_numpy(
                    dtype=float
                )
                r.loc[x.index, "joined"] = 1.0
        r["q_days"] = (r.q_n > 0).astype("i4")
        r["active_days"] = 1
        blocks.append(r.reset_index())
    a = pd.concat(blocks, ignore_index=True)
    by = a.groupby("key", sort=False)
    previous = by.after.shift(1)
    a["gap"] = previous.notna() & (previous != a.before)
    z = a.groupby("key", sort=False)
    out = z[
        [
            *STAT,
            *QUAL,
            "change",
            "joined",
            "q_days",
            "active_days",
            "breaks",
            "flips",
            "gap",
        ]
    ].sum()
    out["before"] = z.before.first()
    out["after"] = z.after.last()
    out["continuous"] = (
        (out.breaks == 0) & (out.gap == 0) & (out.after - out.before == out.change)
    )
    out["flat"] = (out.before == 0) & (out.after == 0)
    out["identity"] = np.abs(out.cash - out.realized)
    out["reconciled"] = (
        out.identity <= 0.01 + 2e-6 * out.events + 1e-10 * out.volume
    ) | ~out.flat
    out["complete"] = out.continuous
    out["gross"] = (
        out.cash + out.after / SCALE * close_mark - out.before / SCALE * open_mark
    )
    out["funding"] = (
        out.fluid - out.after / SCALE * (funding.rate * funding.oracle).sum()
    )
    out["net"] = out.gross - out.paid + out.funding
    out["net_regular"] = out.gross - out.listed + out.funding
    out["q_net"] = out.q_cash - out.q_paid + out.q_funding
    out["bp"] = out.net / out.volume * 1e4
    out["equity"] = equity.reindex(out.index)
    out["small"] = out.equity.ge(500) & out.equity.lt(2000)
    assert np.isfinite(out.net).all() and (out.volume > 0).all()
    assert ((out.q_volume - out.volume) < out.volume * 1e-10 + 1e-6).all()
    turnover = out.q_volume >= 0.5 * out.volume
    out["many"] = (out.q_n >= 10) & (out.q_days >= 5) & turnover
    out["primary"] = out.many & out.complete & out.flat
    out["top"] = False
    out["bottom"] = False
    keep = out[out.primary]
    n = len(keep) // 5
    if n:
        order = keep.sort_values("bp", kind="stable").index
        out.loc[order[:n], "bottom"] = True
        out.loc[order[-n:], "top"] = True
    assert not (out.top & out.bottom).any()
    return out.reset_index()


def status(former):
    if former is None:
        return pd.DataFrame()
    g = former.loc[former.primary, ["key", "top", "bottom"]].copy()
    g["balance"] = np.int64(0)
    return g.reset_index(drop=True)


def advance(st, d):
    if not len(st):
        return
    q = d.set_index("key").change
    st["balance"] += q.reindex(st.key, fill_value=0).to_numpy("i8")


def transfer(former, current):
    """Include every eligible first-month participant, including those disappearing."""
    a = former.loc[former.primary].copy().set_index("key")
    r = current.set_index("key").reindex(a.index)
    active = r.events.notna()
    coherent = ~active | (r.complete.eq(True) & r.before.eq(0))
    a["active"] = active
    a["match"] = coherent
    for name in (
        "net",
        "gross",
        "paid",
        "listed",
        "funding",
        "net_regular",
        "volume",
        "maker_volume",
        "events",
        "liquidated",
        "opposite",
        "q_net",
        "after",
    ):
        a["next_" + name] = r[name].where(active, 0.0).where(coherent)
    a["next_primary"] = r.primary.eq(True) & coherent
    return a.reset_index()
