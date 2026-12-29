"""All statistics here are aggregates. USD-like PnL and turnover, never account CAGR."""

from __future__ import annotations

import argparse
import json
import numpy as np
import pandas as pd

from fill_collect import read_month
from fill_cohorts import transfer
from public_fills import COINS, MONTHS
from public_data import T, sha, ROOT
from public_fills import OUT
from market import csv


def align_risk(x, hits):
    """The trade's liquidation_method is shared by BOTH sides.

    The dedicated liquidation export contains only the party actually
    liquidated. This ex-post annotation must never enter leader selection.
    """
    assert hits.key.is_unique and x.key.is_unique
    count = hits.set_index("key")[["market", "backstop"]].sum(axis=1)
    assert count.index.isin(x.key).all()
    liquidated = count.reindex(x.key, fill_value=0).to_numpy()
    both = x.liquidated.to_numpy()
    assert (liquidated <= both).all()
    assert both.sum() == 2 * liquidated.sum()
    return x.assign(both_roles=both, liquidated=liquidated)


def annotated(c, d):
    tag = d.strftime("%Y-%m")
    p = OUT / f"risk_{tag}.parquet"
    receipt = json.loads((OUT / f"risk_{tag}.json").read_bytes())
    assert receipt[1:] == [sha(ROOT / "public_risk.py"), sha(p)]
    hits = pd.read_parquet(p)
    x = read_month(c, d)
    return align_risk(x, hits[hits.coin.eq(c)])


def fraction(a):
    s = pd.Series(a).dropna()
    return float(s.mean()) if len(s) else np.nan


def positives(a):
    return int(np.sum(np.asarray(a) > 0))


def median(x):
    a = np.asarray(x, float)
    a = a[np.isfinite(a)]
    return float(np.median(a)) if len(a) else np.nan


def per(x, y):
    return 1e4 * x / y if y else np.nan


def grouped(x):
    return dict(
        observed=x,
        continuous=x[x.complete],
        one=x[x.complete & (x.q_n >= 1)],
        active=x[x.complete & x.many],
        primary=x[x.primary],
        small=x[x.primary & x.small],
        strict_cash=x[x.primary & x.reconciled],
        taker80=x[x.primary & (x.maker_volume <= 0.20 * x.volume)],
        maker80=x[x.primary & (x.maker_volume >= 0.80 * x.volume)],
    )


def descriptive(x):
    n = len(x)
    volumes = x.volume.sum()
    maker = x.maker_volume.sum()
    size = x.paid / x.volume * 1e4
    makers = x.maker_fees / (x.maker_volume.replace(0, np.nan)) * 1e4
    takers = (
        (x.paid - x.maker_fees)
        / (x.volume - x.maker_volume).where(x.volume - x.maker_volume > 1e-7)
        * 1e4
    )
    charge = x.gross + x.funding
    net = x.net
    fees = x.paid
    uniform = charge - x.volume * 0.0005
    flat = x[x.flat]

    def flag(y):
        return int(((y > 0) != (net > 0)).sum())

    return dict(
        n=n,
        distinct=x.key.nunique(),
        flat=len(flat),
        capital_known=int(x.equity.notna().sum()),
        liquidation_flags=int((x.liquidated > 0).sum()),
        both_roles=int((x.both_roles > 0).sum()),
        cycles=int(x.q_n.sum()),
        overnight=int(x.joined.sum()),
        winning_cycles=int(x.q_win.sum()),
        active_days_median=median(x.active_days),
        qualifying_days_median=median(x.q_days),
        positive=int((net > 0).sum()),
        negative=int((net < 0).sum()),
        share=fraction(net > 0),
        gross_positive=positives(x.gross),
        before_fees=positives(charge),
        hit_by_fee=int(((charge > 0) & (net <= 0)).sum()),
        regular_positive=positives(x.net_regular),
        flat5_positive=positives(uniform),
        no_funding_positive=positives(x.gross - fees),
        reverse_ties_positive=positives(net + x.opposite),
        funding_sign_changes=flag(x.gross - fees),
        timing_sign_changes=flag(net + x.opposite),
        q_only_positive=positives(x.q_net),
        flat_identity_fail=int((~flat.reconciled).sum()),
        identity_median=median(flat.identity),
        identity_bp=per(flat.identity.sum(), flat.volume.sum()),
        reported_field_change=int(
            ((flat.realized - flat.paid + flat.funding > 0) != (flat.net > 0)).sum()
        ),
        reported_after_fee_change=int(
            ((flat.realized + flat.funding > 0) != (flat.net > 0)).sum()
        ),
        volume=volumes,
        taker_volume=volumes - maker,
        maker_volume=maker,
        fees=fees.sum(),
        usd_builder=x.builder.sum(),
        maker_fees=x.maker_fees.sum(),
        actual_fee_bp=per(fees.sum(), volumes),
        paid_taker_bp=per((fees - x.maker_fees).sum(), volumes - maker),
        paid_maker_bp=per(x.maker_fees.sum(), maker),
        median_fee_bp=median(size),
        median_taker_bp=median(takers),
        median_maker_bp=median(makers),
        maker_rebates=positives(-makers),
        taker_over5=positives(takers - 5.0001),
        taker_seen=int(takers.notna().sum()),
        funding=x.funding.sum(),
        gross=x.gross.sum(),
        net=net.sum(),
        net_listed=x.net_regular.sum(),
        median_net=median(net),
        median_turn_bp=median(x.bp),
        weighted_bp=per(net.sum(), volumes),
        excl_best5=net.sum() - net.nlargest(5).sum(),
    )


def follow(a):
    z = a[a.match]
    active = z[z.active]
    ongoing = active[active.next_after != 0]
    net = z.next_net
    return dict(
        n=len(a),
        unique=a.key.nunique(),
        inconsistent=int((~a.match).sum()),
        assessed=len(z),
        quiet=int((~a.active).sum()),
        active=len(active),
        retained=int(a.next_primary.sum()),
        nonflat_end=len(ongoing),
        future_flags=positives(z.next_liquidated),
        prior_winners=positives(z.net),
        positive=positives(net),
        negative=positives(-net),
        lower_unknowns_as_loss=positives(net) / len(a) if len(a) else np.nan,
        upper_unknowns_as_win=(positives(net) + len(a) - len(z)) / len(a)
        if len(a)
        else np.nan,
        share=fraction(net > 0),
        active_share=fraction(active.next_net > 0),
        without_fee=positives(net + z.next_paid),
        next_regular=positives(z.next_net_regular),
        median_next=median(net),
        median_next_active=median(active.next_net),
        sum_next=net.sum(),
        without_top5=net.sum() - net.nlargest(5).sum(),
        median_prior_bp=median(z.bp),
        median_active_bp=median(active.next_net / active.next_volume * 1e4),
        prior_bp=per(z.net.sum(), z.volume.sum()),
        next_bp=per(net.sum(), z.next_volume.sum()),
        next_turn=z.next_volume.sum(),
        median_prior_net=median(z.net),
        next_fees=z.next_paid.sum(),
        next_funding=z.next_funding.sum(),
    )


def progression(y):
    return dict(
        all=y,
        winners=y[y.net > 0],
        others=y[y.net <= 0],
        top=y[y.top],
        bottom=y[y.bottom],
        small=y[y.small],
        small_winners=y[y.small & (y.net > 0)],
        small_others=y[y.small & (y.net <= 0)],
        taker80=y[y.maker_volume <= 0.20 * y.volume],
        maker80=y[y.maker_volume >= 0.80 * y.volume],
    )


def streak(base, the_rest):
    p = base[base.primary].copy().set_index("key")
    ok = p.net.gt(0)
    considered = p.primary.copy()
    for x in the_rest:
        y = x.set_index("key").reindex(p.index)
        considered &= y.primary.eq(True)
        ok &= y.primary.eq(True) & y.net.gt(0)
    return dict(
        n=len(p),
        won_first=positives(p.net),
        eligible_three=int(considered.sum()),
        won_three=int(ok.sum()),
        share=fraction(ok),
        small=int(p.small.sum()),
        small_won_three=int((p.small & ok).sum()),
    )


def reduce(c, months):
    stats = []
    change = []
    streaks = []
    keep = []
    obs = []
    lag = None
    triple = []
    for d in months:
        x = annotated(c, d)
        assert not x.key.duplicated().any()
        assert (x.primary <= x.continuous).all()
        label = d.strftime("%Y-%m")
        for key, z in grouped(x).items():
            stats.append(dict(asset=c, period=label, group=key, **descriptive(z)))
        keep.append(x[x.primary])
        if lag is not None:
            v = transfer(lag, x)
            for key, sel in progression(v).items():
                change.append(dict(asset=c, next_month=label, group=key, **follow(sel)))
            obs.append(v)
        triple.append(x[x.primary][["key", "primary", "net", "small"]])
        if len(triple) == 3:
            streaks.append(dict(asset=c, end=label, **streak(triple[0], triple[1:])))
            triple = triple[1:]
        lag = x[x.primary]
    all_eligible = pd.concat(keep, ignore_index=True)
    for key, z in grouped(all_eligible).items():
        if key in ("primary", "small", "strict_cash", "taker80", "maker80"):
            stats.append(dict(asset=c, period="pooled", group=key, **descriptive(z)))
    if obs:
        for key, sel in progression(pd.concat(obs, ignore_index=True)).items():
            change.append(dict(asset=c, next_month="pooled", group=key, **follow(sel)))
    return stats, change, streaks


def run(n=7):
    results = [reduce(c, MONTHS[:n]) for c in COINS]
    for i, k in enumerate(("participants", "follow", "streaks")):
        df = pd.DataFrame(results[0][i] + results[1][i])
        if n == 7:
            csv(df, T / ("public_" + k + ".csv"))
        elif len(df):
            t = (
                df[df.group.eq("primary")]
                if i == 0
                else df[df.group.isin(["all", "top", "bottom"])]
                if i == 1
                else df
            )
            print(k, t.iloc[:, :15].to_string(index=False), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--months", type=int, choices=range(1, 8), default=7)
    run(p.parse_args().months)
