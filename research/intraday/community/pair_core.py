"""Independent, pre-funded perpetual markets. No transfers and no portfolio netting.

The resampling step is 2s. Orders are not allowed to select a venue based on
future book availability. Each venue may match partially, or not at all.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd
from comparison import minimum, STEP

TAKER = np.array([5e-4, 0.0])
EXTRA = 1e-4
CYCLE = 8 * 3600 * 1000
EXIT_MIN = 15 * 30
EXIT_MAX = 60 * 30
SIDES = np.array([1, -1])


@dataclass(frozen=True)
class Mode:
    depth: float = 0.5
    delay: int = 2
    age: int = 1

    @property
    def lag(self):
        assert self.delay in (2, 10, 60)
        return self.delay // 2


MODES = {
    "standard": Mode(),
    "full": Mode(depth=1.0),
    "age5": Mode(age=5),
    "wait10": Mode(delay=10),
    "wait60": Mode(delay=60),
}
LIMITS = (20, 10, 30)


class Panel:
    def __init__(self, c, ts, markets):
        assert c in ("BTC", "ETH")
        self.grid = ts
        assert (np.diff(ts) == 2000).all()
        self.a = np.stack([m["a"] for m in markets], axis=1)
        assert self.a.shape == (len(ts), 2, 2, 5, 2)
        self.mid = np.column_stack([m["mid"] for m in markets])
        self.mean = self.mid.mean(axis=1)
        self.age = np.column_stack([m["age"] for m in markets])
        self.valid = np.column_stack([m["valid"] for m in markets])
        self.floor = minimum(c + "USDT", ts)
        self.period_end = np.minimum((ts // CYCLE + 1) * CYCLE, ts[-1] + 2000)
        self.schedule = (ts - np.maximum(ts // CYCLE * CYCLE, ts[0]) >= 60_000) & (
            self.period_end - ts > 65 * 60_000
        )
        bid, ask = self.a[:, :, 0, 0, 0], self.a[:, :, 1, 0, 0]
        with np.errstate(invalid="ignore", divide="ignore"):
            self.best = (bid[:, ::-1] - ask) / self.mean[:, None] * 1e4
        self.long = np.where(self.best[:, 0] > self.best[:, 1], 1, -1)

    def valid_at(self, age):
        return self.valid & (self.age >= 0) & (self.age <= 1000 * age)

    def size(self, budget):
        high = self.mid.max(axis=1)
        return np.floor(
            budget / np.where(high > 0, high, np.inf) / STEP + 1.0e-10
        ).astype("i8")

    def screen(self, age, level):
        return (
            self.valid_at(age).all(axis=1)
            & self.schedule
            & (self.best.max(axis=1) >= level - 1e-10)
        )


def walk(levels, want, side, depth, limit=np.inf):
    """Integer simultaneous lot clips, quantities can aggregate across prices."""
    assert side in (1, -1) and want >= 0
    size = 0.0
    for p, q in levels:
        if np.isfinite(limit) and side * (p - limit) > 1e-9:
            break
        size += q * depth
    n = min(int(want), int(np.floor(size / STEP + 1.0e-10)))
    left = n * STEP
    dollars, last = 0.0, 0.0
    for p, q in levels:
        if left <= 1.0e-13:
            break
        take = min(left, q * depth)
        left -= take
        dollars += p * take
        last = p
    assert left <= 1e-12
    return n, dollars, last


def quote(panel, k, mode, valid, side, want, limit=None):
    n = np.zeros(2, dtype="i8")
    money = np.zeros(2)
    last = np.zeros(2)
    for i, direction in enumerate(SIDES * side):
        if not valid[k, i] or want[i] <= 0:
            continue
        levels = panel.a[k, i, int(direction > 0)]
        guard = np.inf if limit is None else limit[i]
        n[i], money[i], last[i] = walk(levels, want[i], direction, mode.depth, guard)
    return n, money, last


def spread(panel, k, dollars, qty, side):
    return float((dollars[1] - dollars[0]) * side / (panel.mean[k] * STEP * qty) * 1e4)


def market_exit(panel, first, mode, valid, side, units, last_ok):
    left = units.copy()
    k = first
    dollars = np.zeros(2)
    done = np.full(2, -1, dtype="i8")
    while left.sum() > 0:
        if k >= len(panel.grid) or panel.grid[k] >= last_ok:
            raise RuntimeError(
                ("unresolved crossing", panel.grid[first], k, left.tolist())
            )
        n, m, _ = quote(panel, k, mode, valid, side, left)
        dollars += m
        left -= n
        done[n > 0] = k
        k += 1
    return dollars, done


def account(panel, mode, threshold):
    valid = panel.valid_at(mode.age)
    moments = np.flatnonzero(panel.screen(mode.age, threshold))
    sizes = panel.size(250)
    cash = np.array([500.0, 500.0])
    ready = 0
    log = []
    too_small = shortfall = unavailable = overlap = 0
    for k in moments:
        if k < ready:
            overlap += 1
            continue
        budget = cash.min() * 0.5
        u = int(np.floor(budget / panel.mid[k].max() / STEP + 1.0e-10))
        if budget == 250:
            assert u == sizes[k]
        if u <= 0 or u * STEP * panel.mid[k, 0] < panel.floor[k] - 1e-8:
            too_small += 1
            continue
        side = panel.long[k]
        direction = SIDES * side
        n, preview, last = quote(panel, k, mode, valid, side, [u, u])
        if n.min() < u:
            shortfall += 1
            continue
        edge = spread(panel, k, preview, u, side)
        if edge < threshold:
            unavailable += 1
            continue
        guard = last * (1 + direction * 3e-4)
        t = k + mode.lag
        lots, entry, _ = quote(panel, t, mode, valid, side, [u, u], guard)
        assert (lots <= u).all() and (entry >= 0).all()
        matched = int(lots.min())
        residual = lots - matched
        last_ok = panel.period_end[k]
        ready = t + 1
        repair, done = market_exit(
            panel, t + mode.lag, mode, valid, -side, residual, last_ok
        )
        wait = max(-1, int(done.max()))
        ready = max(ready, wait + 1)
        trigger = scheduled = -1
        closing = np.zeros(2)
        filled = np.array([-1, -1])
        signal_exit = np.nan
        if matched > 0:
            have = np.array([matched, matched])
            trigger = t + EXIT_MAX
            # A top level failing the test cannot pass it at positive depth.
            reach = panel.best[t + EXIT_MIN : t + EXIT_MAX, int(side > 0)]
            for j in np.flatnonzero(reach >= -2.0 - 1e-10) + t + EXIT_MIN:
                if not valid[j].all():
                    continue
                m, preview, _ = quote(panel, j, mode, valid, -side, have)
                if m.min() == matched:
                    rev = spread(panel, j, preview, matched, -side)
                    if rev >= -2:
                        trigger = j
                        signal_exit = rev
                        break
            scheduled = trigger + mode.lag
            # If a repair order is still outstanding, net simultaneous reductions
            # cannot independently take the same depth in an execution snapshot.
            if wait >= scheduled:
                raise RuntimeError(("overlapping repair/close", panel.grid[t]))
            closing, filled = market_exit(
                panel, scheduled, mode, valid, -side, have, last_ok
            )
            ready = max(ready, filled.max() + 1)
        exit_value = repair + closing
        turn = entry + exit_value
        gross = direction * (exit_value - entry)
        cost = turn * EXTRA
        # The adverse 1 bp is a cash haircut including on marketable limits.
        fees = turn * TAKER
        after = gross - cost - fees
        cash += after
        assert (cash > 0).all()
        assert panel.grid[ready - 1] < last_ok
        log.append(
            dict(
                decision=int(panel.grid[k]),
                arrival=int(panel.grid[t]),
                side=int(side),
                lots=u,
                spread=edge,
                age_bn=panel.age[k, 0],
                age_bf=panel.age[k, 1],
                valid_arrivals=int(valid[t].sum()),
                paired=matched,
                filled_bn=lots[0],
                filled_bf=lots[1],
                imbalance=int(residual.sum()),
                repair_s=(wait - t) * 2 if wait >= 0 else np.nan,
                exit_decision_s=(trigger - t) * 2 if matched else np.nan,
                close_s=(filled.max() - t) * 2 if matched else np.nan,
                close_gap_s=abs(filled[1] - filled[0]) * 2 if matched else np.nan,
                exit_edge=signal_exit,
                converged=int(np.isfinite(signal_exit)),
                gross=gross.sum(),
                fee=fees.sum(),
                impact=cost.sum(),
                pnl=after.sum(),
                gross_bn=gross[0],
                gross_bf=gross[1],
                cash_bn=cash[0],
                cash_bf=cash[1],
                entry_bn=entry[0],
                entry_bf=entry[1],
                exit_bn=exit_value[0],
                exit_bf=exit_value[1],
                turnover=turn.sum(),
            )
        )
    summary = dict(
        touch=len(moments),
        busy=overlap,
        submin=too_small,
        shallow=shortfall,
        impact_reject=unavailable,
        sent=len(log),
    )
    assert len(moments) == overlap + too_small + shortfall + unavailable + len(log)
    return summary, pd.DataFrame(log)
