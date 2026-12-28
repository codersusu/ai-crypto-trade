"""Reprice fixed-size attempts at the observed top of book, never selecting on exits.

These are disjoint first-of-month diagnostics only. Price/size shown at arrival
can disappear, and exits outside the observed grid require a minute proxy.
"""

import argparse

import numpy as np
import pandas as pd

from archive import CACHE
from clock_audit import price, lot
from evaluate import write_csv
from inference import SEED, REPS, bounds
from more_quotes import OLD, MORE, portion
from panel import CAL, calendar, panel, CLOSE, VOLUME, VWAP
from replay import signal, resolve_rules
from signals import HORIZONS

DEPTH = (1.0, 0.5)
ZERO = dict(
    entry=0.0,
    net=0.0,
    modeled=0.0,
    funding=0.0,
    retry=0,
    lost=0.0,
    fee=0.0,
    partial=0,
    quote_exit=0.0,
    fallback=0.0,
    exit_total=0.0,
    entry_shortfall=np.nan,
)


def ioc(depth, level, direction, step):
    """Integer units available on the opposite side at arrival."""
    col = 3 if direction > 0 else 1
    return level[col], lot(level[col + 1] * depth, step)


def ticket(
    tape, mark, fund, row, side, minute, holding, grid, minimum, depth, snap, good
):
    def failed(label):
        return dict(status=label, **ZERO)

    t = minute // 15
    assert minute == 15 * t + 2
    if not good[:2, t].all():
        return failed("invalid")
    prep, prev, now = tape[row, minute - 2 : minute + 1]
    if not (prep[CLOSE] > 0 and prep[VOLUME] > 0 and grid > 0):
        return failed("missing")
    want = lot(min(50.0 / prep[CLOSE], prep[VOLUME] * 0.001), grid)
    if want * grid * prep[CLOSE] + 1e-9 < minimum:
        return failed("minimum")
    entry_px, top = ioc(depth, snap[1, t], side, grid)
    available = lot(min(prev[VOLUME], now[VOLUME]) * 0.001, grid)
    if not (prev[CLOSE] > 0 and now[VWAP] > 0 and available > 0):
        return failed("no_capacity")
    filled = min(want, available, top)
    if not filled:
        return failed("no_depth")
    ref = (snap[0, t, 1] + snap[0, t, 3]) * 0.5
    entry = filled * grid * entry_px
    model_in = filled * grid * price(now, side)
    remaining = filled
    due = minute + holding
    quote_exit = fallback = model_exit = funding = 0.0
    last = entry_px
    for u in range(minute + 1, 2880):
        r = row + u // 1440
        m = u % 1440
        if m % 60 == 0:
            rate = fund[r, m // 60, 0]
            if np.isfinite(rate):
                px = mark[r, m // 5, 0]
                funding -= side * remaining * grid * (px if px > 0 else last) * rate
        bar = tape[r, m]
        if bar[CLOSE] > 0:
            last = bar[CLOSE]
        if u < due:
            continue
        past = tape[row + (u - 1) // 1440, (u - 1) % 1440]
        if not (past[CLOSE] > 0 and bar[VWAP] > 0):
            continue
        qty = min(remaining, lot(min(bar[VOLUME], past[VOLUME]) * 0.001, grid))
        model_px = price(bar, -side)
        if u == due and u < 1440 and good[1, u // 15]:
            take, cap = ioc(depth, snap[1, u // 15], -side, grid)
            qty = min(qty, cap)
            quote_exit += grid * qty * take
        else:
            fallback += grid * qty * model_px
        model_exit += grid * qty * model_px
        remaining -= qty
        if not remaining:
            break
    residual = remaining * grid * last
    lost = residual * (1 if side == 1 else 5)
    fee = (entry + quote_exit) * 0.0005 + fallback * 0.0012
    net = side * (quote_exit + fallback + residual - entry) + funding - fee - lost
    modeled = (
        side * (model_exit + residual - model_in)
        + funding
        - (model_in + model_exit) * 0.0012
        - lost
    )
    return dict(
        status="filled",
        entry=entry,
        net=net,
        modeled=modeled,
        funding=funding,
        retry=u - due,
        lost=lost,
        fee=fee,
        partial=int(filled < want),
        quote_exit=quote_exit,
        fallback=fallback,
        exit_total=quote_exit + fallback,
        entry_shortfall=side * (entry_px / ref - 1) * 1e4,
    )


def run(added, names):
    z, r = calendar()
    rules = resolve_rules()
    sig = {k: signal(k) for k in names}
    tape, mark, fund = [np.asarray(panel(k)) for k in ("minute", "mark", "fund")]
    folder = MORE if added else OLD
    res = []
    for d, symbol, rank in portion(added):
        day = CAL.get_loc(d)
        row = r[day, rank - 1]
        assert z.pair.iloc[row] == symbol and z.id.iloc[row] == z.id.iloc[row + 1]
        step, minimum, _ = rules[row]
        with np.load(folder / f"{d:%Y-%m-%d}_{symbol}_snapshot.npz") as x:
            snap = x["snap"]
            good = x["good"]
        for rule in names:
            h = HORIZONS[rule]
            slots = sig[rule][day * 96 : (day + 1) * 96, rank - 1]
            for depth in DEPTH:
                busy = -1
                for t in np.flatnonzero(slots):
                    side = int(slots[t])
                    minute = int(t * 15 + 2)
                    if minute <= busy:
                        result = dict(status="overlap", **ZERO)
                    else:
                        result = ticket(
                            tape,
                            mark,
                            fund,
                            row,
                            side,
                            minute,
                            h,
                            step,
                            minimum,
                            depth,
                            snap,
                            good,
                        )
                        if result["entry"] > 0:
                            busy = minute + h + result["retry"]
                    res.append(
                        dict(
                            rule=rule,
                            depth=depth,
                            day=d,
                            rank=rank,
                            minute=minute,
                            **result,
                        )
                    )
    return pd.DataFrame(res)


def report(added, frame):
    sample = "additional" if added else "initial"
    dates = sorted({d for d, s, r in portion(added)})
    out = []
    names = list(HORIZONS)
    for depth in DEPTH:
        f = frame[frame.depth == depth]
        daily = (
            f.groupby(["day", "rule"])
            .net.sum()
            .unstack()
            .reindex(index=dates, columns=names)
            .fillna(0.0)
        )
        x = daily.to_numpy()
        take = np.random.default_rng(SEED).integers(len(dates), size=(REPS, len(dates)))
        ci = bounds(x.mean(0), x[take].mean(axis=1))
        for j, k in enumerate(names):
            g = f[f.rule == k]
            p = daily[k]
            active = g[g.entry > 0]
            n = active.day.nunique()
            net = p.sum()
            assert np.isclose(net, g.net.sum())
            delta = net - g.modeled.sum()
            out.append(
                dict(
                    rule=k,
                    sample=sample,
                    depth=depth,
                    days=len(dates),
                    signals=len(g),
                    blocked=g.status.eq("overlap").sum(),
                    invalid=g.status.isin(["invalid", "missing"]).sum(),
                    below_min=g.status.eq("minimum").sum(),
                    unfilled=g.status.isin(["no_depth", "no_capacity"]).sum(),
                    fills=len(active),
                    fill_days=n,
                    partial=g.partial.sum(),
                    retries=(g.retry > 0).sum(),
                    unresolved=(g.lost > 0).sum(),
                    entry=g.entry.sum(),
                    exit=g.exit_total.sum(),
                    quote_exit=g.quote_exit.sum(),
                    fallback=g.fallback.sum(),
                    entry_shortfall_bp=active.entry_shortfall.mean(),
                    fee=g.fee.sum(),
                    funding=g.funding.sum(),
                    net=net,
                    ex_best=net - p.max(),
                    worst=p.min(),
                    same_size_model=g.modeled.sum(),
                    model_difference=delta,
                    restored_bp=delta * 10000 / g.entry.sum() if n else np.nan,
                    net_bp=net * 10000 / g.entry.sum() if n else np.nan,
                    mean_day=p.mean(),
                    simultaneous_lower=ci["simultaneous_low"][j] if n > 1 else np.nan,
                    simultaneous_upper=ci["simultaneous_high"][j] if n > 1 else np.nan,
                )
            )
    df = pd.DataFrame(out)
    assert (
        df.signals
        == df[["blocked", "invalid", "below_min", "unfilled", "fills"]].sum(axis=1)
    ).all()
    np.testing.assert_allclose(df.exit, df.quote_exit + df.fallback)
    return df


def main(modes):
    both = []
    for added in (False, True):
        for mode in modes:
            names = [
                k
                for k in HORIZONS
                if (k in ("DROP", "BUILD", "OI_CTRL")) == (mode == "oi")
            ]
            q = run(added, names)
            q.to_parquet(CACHE / f"arrival_{added}_{mode}.parquet", index=False)
            print(added, mode, q.status.value_counts().to_dict(), flush=True)
        if "oi" in modes:
            a = pd.concat(
                [
                    pd.read_parquet(CACHE / f"arrival_{added}_{m}.parquet")
                    for m in ("main", "oi")
                ],
                ignore_index=True,
            )
            both.append(report(added, a))
    if both:
        results = pd.concat(both, ignore_index=True)
        write_csv(results, "arrival")
        print(
            results.query("depth==1")[
                [
                    "rule",
                    "sample",
                    "signals",
                    "fills",
                    "fill_days",
                    "net",
                    "same_size_model",
                    "restored_bp",
                    "simultaneous_lower",
                ]
            ]
            .round(3)
            .to_string(index=False)
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("modes", nargs="+", choices=["main", "oi"])
    main(p.parse_args().modes)
