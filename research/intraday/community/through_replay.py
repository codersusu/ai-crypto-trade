"""Execution sensitivity for all ETHUSDC passive rules. No refit or new signals."""

from __future__ import annotations

from datetime import date
import numpy as np
import pandas as pd

from market import csv
from public_data import T
from post_model import variants, replay
from post_replay import A, K, N, PATH, assemble, assert_clock, drift, signature
from promo_model import curve
from research import stat
from through_data import COIN, load, START
from through_model import MODES, run, conditions, flow_for
from through_audit import historical, impact
from uncertainty import weights, logret, inference


def pair(signals, raw, orders):
    """Does the volume cited for the original fill hold up at its own timestamp?"""
    index = signals.tickets[:, 0].searchsorted(orders.minute.to_numpy())
    np.testing.assert_array_equal(signals.tickets[index, 0], orders.minute)
    np.testing.assert_array_equal(signals.tickets[index, 1], orders.side)
    z = flow_for(raw, signals)[index]
    k = conditions(z, "signed_second")
    target = orders.entry.to_numpy() - 60 * orders.minute.to_numpy()
    earlier = (z[:, 1] < 57000) & (k[:, 1] < target)
    same = k[:, 1] == target
    after = (z[:, 1] < 57000) & (k[:, 1] > target)
    absent = z[:, 1] == 57000
    np.testing.assert_allclose(z[:, 0] * 1.0e-4, orders.entry_px, atol=1.0e-7, rtol=0.0)
    lots = orders.lots.to_numpy()
    return dict(
        trades=len(orders),
        earlier=earlier.sum(),
        same=same.sum(),
        later=after.sum(),
        no_signed=absent.sum(),
        same_any=(same & (k[:, 2] > 0)).sum(),
        same_full=(same & (k[:, 2] >= lots)).sum(),
        same_full_ms=(same & (conditions(z, "signed_ms")[:, 2] >= lots)).sum(),
        original_lots=lots.sum(),
        same_supported_lots=(np.minimum(k[:, 2], lots) * same).sum(),
    )


def bands(daily):
    rows = []
    for period in ("prior", "year"):
        chunk = daily[daily.period == period]
        base = chunk.pivot(index="day", columns=["scenario", "rule"], values="nav")
        calc = {s: logret(base[s].to_numpy()) for s in ("signed_second", "posted")}
        assert base.shape[1] == 58 and base["posted"].columns.equals(
            base["signed_second"].columns
        )
        n = len(base)
        for k in (30, 90):
            w = weights(n, k)
            for x, ref in [
                (calc["signed_second"], "cash"),
                (calc["signed_second"] - calc["posted"], "posted"),
            ]:
                r = inference(x, n, k, w)
                r["rule"] = base["posted"].columns.to_numpy()
                rows.append(r.assign(period=period, benchmark=ref))
    return pd.concat(rows, ignore_index=True)


def main():
    folder = PATH / COIN
    assert (folder / "signature").read_text() == signature() and START == A
    ref = pd.read_parquet(folder / "accounting.parquet").set_index(
        ["rule", "period", "scenario"]
    )
    sec, y, plans = assemble("ETH", "USDC", False)
    assert len(plans) == 29 and assert_clock(y) == N * 3
    costs = curve(A, N)
    raw = load()
    print("assembled", len(y), len(raw), flush=True)
    bad = historical()
    hits = []
    records, checks, daily, match = [], [], [], []
    for name, b in plans.items():
        for label, (left, right) in {"prior": (0, K), "year": (K, N)}.items():
            env = dict(symbol=COIN, rule=name, period=label)
            for mode in ("posted", *MODES):
                if mode == "posted":
                    d, r, f, audit, stats, flags = replay(
                        b, sec, y, variants("USDC")["posted"], costs, left, right, 100
                    )
                    assert (
                        audit["movement_hash"]
                        == ref.loc[(name, label, mode), "movement_hash"]
                    )
                    match.append(dict(**env, **pair(b, raw, r)))
                else:
                    d, r, f, audit, stats, flags = run(
                        b, sec, y, costs, left, right, raw, mode
                    )
                tag = dict(**env, scenario=mode)
                hits.append(dict(**tag, **impact(b, flags, r, f, bad)))
                row = stat(d, r)
                row.update(
                    start=str(A + date.resolution * left),
                    stop=str(A + date.resolution * right),
                )
                records.append(dict(**tag, **row, **stats, **drift(r, sec)))
                checks.append(dict(**tag, **audit))
                if mode in ("posted", "signed_second"):
                    daily.append(
                        d[["nav", "stress", "entries", "open", "turnover"]]
                        .reset_index()
                        .assign(**tag)
                    )
        print(name, len(records), flush=True)
    days = pd.concat(daily, ignore_index=True)
    assert len(records) == len(checks) == 232 and len(match) == 58
    out = pd.DataFrame(records)
    for k, data in (
        ("performance", out),
        ("accounting", pd.DataFrame(checks)),
        ("daily", days),
        ("matches", pd.DataFrame(match)),
        ("intersection", pd.DataFrame(hits)),
        ("uncertainty", bands(days)),
    ):
        csv(data, T / f"through_{k}.csv.gz")
    for k, g in out.groupby(["period", "scenario"]):
        best = g.loc[g.final.idxmax()]
        print(
            k,
            int((g.final > 1000).sum()),
            g.trades.sum(),
            best.rule,
            round(best.final, 4),
            round(best.outside_top5, 4),
            flush=True,
        )


if __name__ == "__main__":
    main()
