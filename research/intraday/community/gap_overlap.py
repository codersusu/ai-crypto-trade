"""Was an actual holding interval exposed to the residual archive gaps?"""

from __future__ import annotations

import argparse
from datetime import date
import numpy as np
import pandas as pd
from public_data import CACHE, T, D0
from market import csv
from bars import single

FIRST = date(2024, 1, 4)


def marks():
    c = pd.read_csv(T / "mark_coverage.csv")
    pieces = {}
    for r in c.loc[c.remaining.gt(0)].itertuples():
        v = np.load(CACHE / "markfix" / f"{r.symbol}_{r.tag}.npy")
        offset = (date.fromisoformat(r.tag + "-01") - D0).days * 1440
        miss = offset + v[~np.isfinite(v[:, 1]), 0].astype(int)
        assert len(miss) == r.remaining
        if r.symbol.endswith("USDC"):
            miss = miss[miss >= (FIRST - D0).days * 1440]
        if len(miss):
            pieces.setdefault(r.symbol, []).extend(miss.tolist())
    result = {k: np.unique(v) for k, v in pieces.items()}
    assert sum(map(len, result.values())) == 15
    return result


def spot():
    days = pd.read_csv(T / "spot_gaps.csv")
    pieces = {}
    for r in days.itertuples():
        offset = (date.fromisoformat(r.day) - D0).days * 1440
        assert not r.restored_daily
        start = (date.fromisoformat(r.day).day - 1) * 1440
        z, _ = single("spot", r.symbol, r.day[:7])
        hits = np.flatnonzero(~np.isfinite(z[start : start + 1440, 0]))
        assert len(hits) == r.missing and hits[0] == r.start and hits[-1] + 1 == r.end
        pieces.setdefault(r.symbol, []).extend((offset + hits).tolist())
    result = {k: np.unique(v) for k, v in pieces.items()}
    assert sum(map(len, result.values())) == 5806
    return result


def inventory(t, q, gaps):
    """Signed exchange units in force after orders for a minute."""
    assert (np.diff(t) >= 0).all() and np.sum(q) == 0
    return np.r_[0, np.cumsum(q)][np.searchsorted(t, gaps, side="right")]


def summary(gaps, live, fills):
    return dict(
        total=len(gaps),
        exposed=int(live.sum()),
        exposed_days=len(np.unique(gaps[live] // 1440)),
        orders_in_gap=int(np.isin(fills, gaps).sum()),
    )


def scan(majors):
    result = []
    ss, mm = spot(), marks()
    for prefix, hyp, groups, clock, lots in [
        (
            "carry_fills",
            "carry",
            ["symbol", "period", "rule", "case", "leg"],
            "minute",
            "lots",
        ),
        (
            "dynamic_ledger",
            "grid_spot",
            ["symbol", "period", "rule", "case"],
            "minute",
            "units",
        ),
        ("spot_promo_ledger", "spot", ["period", "rule", "scenario"], "fill", "units"),
    ]:
        x = pd.read_csv(T / (prefix + ".csv.gz"))
        if hyp == "spot":
            x["symbol"] = "BTCUSDT"
            x[clock] -= (D0 - date(1970, 1, 1)).days * 1440
        for _, g in x.groupby(groups):
            s = g.symbol.iat[0]
            isperp = hyp == "carry" and g.leg.iat[0] == "perp"
            gaps = mm.get(s) if isperp else ss[s]
            if gaps is None:
                continue
            if hyp != "spot":
                gaps = gaps[gaps >= 0]
            t = g[clock].to_numpy(dtype=int)
            live = inventory(t, g[lots].to_numpy(dtype=int), gaps) != 0
            result.append(
                dict(
                    family=hyp,
                    symbol=s,
                    period=g.period.iat[0],
                    rule=g.rule.iat[0],
                    case=g.scenario.iat[0] if hyp == "spot" else g.case.iat[0],
                    kind="mark" if isperp else "spot",
                    **summary(gaps, live, t),
                )
            )
    for s, miss in mm.items():
        usd = s.endswith("USDC")
        if usd:
            samples = [
                (
                    "orb",
                    pd.read_parquet(
                        CACHE / "orb" / f"{s[:3]}_USDC" / "tickets.parquet"
                    ),
                    "window",
                    FIRST,
                )
            ]
        elif majors:
            samples = [
                (name, pd.read_csv(T / f"eth_{k}tickets.csv.gz"), "rule", D0)
                for name, k in (("primary", ""), ("additional", "extra_"))
            ]
        else:
            continue
        for name, x, group, first in samples:
            for rule, g in x.groupby(group):
                off = (first - D0).days * 1440
                start = g.entry.to_numpy(dtype=int) // 60 + off
                end = g.exit.to_numpy(dtype=int) // 60 + off
                assert (end >= start).all()
                # Include partial minutes at BOTH ends, even if the exit was on the boundary.
                live = (
                    (start[:, None] <= miss[None, :]) & (end[:, None] >= miss[None, :])
                ).any(axis=0)
                result.append(
                    dict(
                        family=name,
                        symbol=s,
                        period="whole",
                        rule=rule,
                        case="standard",
                        kind="mark",
                        **summary(miss, live, np.r_[start, end]),
                    )
                )
    return pd.DataFrame(result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--partial", action="store_true")
    args = cli.parse_args()
    z = scan(not args.partial)
    path = CACHE if args.partial else T
    csv(z, path / "gap_overlap.csv")
    print(
        z.groupby(["family", "kind"])[["exposed", "orders_in_gap"]].agg(
            ["size", "sum", "max"]
        )
    )
