"""Cross-venue execution with independent cash accounts and matched event diagnostics."""

from __future__ import annotations

import argparse
import numpy as np
import pandas as pd

from comparison import decode, live, PRICES
from depth_history import days
from pair_data import load
from pair_core import Panel, MODES, LIMITS, account, quote, spread, EXTRA, TAKER, SIDES
from market import csv
from public_data import T, epoch_ms
from quotes import CACHE
from pulse import COINS, END


def sample(market, c, d=None, stop=None):
    symbols = (c + "USDT", c + "F0:USTF0")
    if market == "history":
        grid = epoch_ms(d) + np.arange(43200) * 2000
        frames = []
        for symbol in symbols:
            x = load(symbol, d)
            v = pd.DataFrame(x[:, 2:], columns=PRICES)
            v["sample"] = grid
            v["s"] = symbol
            v["server"] = x[:, 0] / 1000
            v["recv"] = x[:, 1] / 1000
            v["lag"] = np.nan
            frames.append(v[x[:, 1] > 0])
        frame = pd.concat(frames, ignore_index=True)
    else:
        frame, grid, _ = live(stop or END)
    b = [decode(frame, grid, s, "local", 250.0) for s in symbols]
    return Panel(c, grid, b)


def diagnose(panel, mode):
    """Fixed budget, no inventory veto. Keep misses in the denominator."""
    distinct = panel.valid_at(mode.age)
    size = panel.size(250)
    possible = (
        panel.schedule
        & distinct.all(1)
        & (size > 0)
        & (size * 0.001 * panel.mid[:, 0] >= panel.floor - 1e-8)
    )
    candidates = panel.screen(mode.age, min(LIMITS)) & possible
    levels = {}
    for k in np.flatnonzero(candidates):
        u = size[k]
        side = panel.long[k]
        levels[k] = []
        for lag in (0, mode.lag):
            n, cost, _ = quote(panel, k + lag, mode, distinct, side, [u, u])
            levels[k].append((n, cost))
    out = []
    for threshold in LIMITS:
        bids = panel.best[:, 0]
        asks = panel.best[:, 1]
        ok = np.flatnonzero(possible & (np.maximum(bids, asks) >= threshold))
        counts = dict(
            requested=len(panel.grid),
            window=panel.schedule.sum(),
            ready=possible.sum(),
            touch=len(ok),
            threshold=threshold,
        )
        receipts = []
        for k in ok:
            u = size[k]
            side = panel.long[k]
            (a, decision), (n, opening) = levels[k]
            if a.min() < u:
                continue
            edge = spread(panel, k, decision, u, side)
            if edge < threshold:
                continue
            row = dict(
                k=k,
                initial=edge,
                full=n.min() == u,
                one=(n == u).sum() == 1,
                neither=n.max() < u,
                partial=(n.min() < u) & (n.max() > 0),
                clear=distinct[k + mode.lag].all(),
                paired=np.nan,
                net15=np.nan,
                net60=np.nan,
            )
            if row["full"]:
                row["paired"] = spread(panel, k + mode.lag, opening, u, side)
                capital = opening.mean()
                for length in (15, 60):
                    close = k + mode.lag + length * 30
                    assert panel.grid[close] < panel.period_end[k]
                    f, end, _ = quote(panel, close, mode, distinct, -side, [u, u])
                    if f.min() < u:
                        continue
                    gross = (SIDES * side * (end - opening)).sum()
                    costs = ((opening + end) * (TAKER + EXTRA)).sum()
                    row[f"net{length}"] = (gross - costs) / capital * 1e4
            receipts.append(row)
        z = pd.DataFrame(
            receipts,
            columns="k initial full one neither partial clear paired net15 net60".split(),
        )
        for field in ("full", "one", "neither", "partial", "clear"):
            counts[field] = z[field].sum()
        assert counts["full"] + counts["one"] + counts["neither"] == len(z)
        counts["triggers"] = len(z)
        counts["runs"] = np.sum(np.diff(z.k.to_numpy(dtype="i8"), prepend=-10) > 1)
        for field in ("initial", "paired", "net15", "net60"):
            values = z[field].dropna().to_numpy(float)
            counts[field + "_bp"] = values.mean() if len(values) else np.nan
            counts[field + "_n"] = len(values)
            counts[field + "_sum"] = values.sum()
            counts[field + "_positive"] = (values > 0).sum()
        out.append(counts)
    return out


def check(log, fee):
    if log.empty:
        return
    assert (log.arrival - log.decision == fee.delay * 1000).all()
    assert (log.paired == np.minimum(log.filled_bn, log.filled_bf)).all()
    assert (log.imbalance == abs(log.filled_bn - log.filled_bf)).all()
    busy = log[["close_s", "repair_s"]].max(axis=1).fillna(0)
    end = log.arrival + busy * 1e3
    assert (end.iloc[:-1].values < log.decision.iloc[1:].values).all()
    assert ((end // 28_800_000) == (log.decision // 28_800_000)).all()
    for venue, sign_bp in (("bn", 1), ("bf", -1)):
        balance = log["cash_" + venue]
        purchase = log["entry_" + venue]
        sale = log["exit_" + venue]
        flow = log.side * sign_bp * (sale - purchase)
        charges = (purchase + sale) * (0.0006 if venue == "bn" else 0.0001)
        np.testing.assert_allclose(
            500 + (flow - charges).cumsum(), balance, atol=1.0e-7, rtol=0.0
        )
    np.testing.assert_allclose(
        1000 + log.pnl.cumsum(), log.cash_bn + log.cash_bf, atol=1.0e-7, rtol=0.0
    )
    assert log.loc[log.paired > 0, "exit_decision_s"].between(900, 3600).all()


def stats(h, x):
    out = dict(
        complete=0,
        partial_pair=0,
        one_leg=0,
        miss=0,
        repair=0,
        rounds=0,
        converged=0,
        mixed_closes=0,
        wins=0,
        net=0.0,
        gross=0.0,
        fee=0.0,
        impact=0.0,
        turnover=0.0,
        end_bn=500.0,
        end_bf=500.0,
        one_leg_net=0.0,
        repair_max_s=np.nan,
        worst=np.nan,
    )
    if len(x):
        paired = x.paired > 0
        full = x.paired == x.lots
        orphan = (~paired) & (x.imbalance > 0)
        zero = (x.paired == 0) & (x.imbalance == 0)
        out.update(
            complete=full.sum(),
            partial_pair=(paired & ~full).sum(),
            one_leg=orphan.sum(),
            miss=zero.sum(),
            repair=(x.imbalance > 0).sum(),
            rounds=paired.sum(),
            converged=x.converged.sum(),
            mixed_closes=(x.close_gap_s > 0).sum(),
            wins=(x.pnl > 0).sum(),
            net=x.pnl.sum(),
            gross=x.gross.sum(),
            fee=x.fee.sum(),
            impact=x.impact.sum(),
            turnover=x.turnover.sum(),
            end_bn=x.cash_bn.iloc[-1],
            end_bf=x.cash_bf.iloc[-1],
            one_leg_net=x.loc[orphan, "pnl"].sum(),
            repair_max_s=x.repair_s.max(),
            worst=x.pnl.min(),
        )
    assert out["rounds"] + out["one_leg"] + out["miss"] == h["sent"]
    return {**h, **out}


def run(market, small=False, stop=None):
    history = market == "history"
    dates = (days()[:1] if small else days()) if history else [None]
    target = T if not small and not stop else CACHE / "preview"
    target.mkdir(exist_ok=True, parents=True)
    events = []
    summaries = []
    attempts = []
    for d in dates:
        for c in COINS:
            p = sample(market, c, d, stop)
            for tag, mode in MODES.items():
                key = dict(
                    asset=c,
                    date=str(d) if history else "live",
                    case=tag,
                    delay=mode.delay,
                    depth=mode.depth,
                    age=mode.age,
                )
                for data in diagnose(p, mode):
                    events.append({**key, **data})
                for level in LIMITS:
                    chart = {**key, "threshold": level}
                    h, log = account(p, mode, level)
                    check(log, mode)
                    summaries.append({**chart, **stats(h, log)})
                    if len(log):
                        attempts.append(log.assign(**chart))
            print(market, d, c, "complete", flush=True)
    out = {
        "events": pd.DataFrame(events),
        "accounts": pd.DataFrame(summaries),
        "orders": pd.concat(attempts, ignore_index=True)
        if attempts
        else pd.DataFrame(columns=["decision"]),
    }
    for k, frame in out.items():
        csv(frame, target / ("pair_" + market + "_" + k + ".csv.gz"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("market", choices=("history", "field"))
    p.add_argument("--small", action="store_true")
    p.add_argument("--until", type=lambda s: int(pd.Timestamp(s).timestamp() * 1000))
    a = p.parse_args()
    run(a.market, a.small, a.until)
