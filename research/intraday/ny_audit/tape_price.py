"""Chronological participation accounting. The order is rounded, not every print."""

import numpy as np
from sim import when, lots


def curve(ts, px, signed, side, start, lag=500):
    left = start + lag
    i, j = np.searchsorted(ts, [left, left + 60000])
    select = side * signed[i:j] > 0
    size = np.abs(signed[i:j][select])
    price = px[i:j][select]
    ticks = ts[i:j][select]
    return ticks, price, np.cumsum(size), np.cumsum(size * price)


def spend(order, requested, lot, participation, deadline):
    times, prices, q, dollars = order
    if not len(q):
        return 0, 0.0, 0.0, deadline
    total = q[-1]
    units = min(requested, lots(total * participation, lot))
    if not units:
        return 0, 0.0, total, deadline
    needed = units * lot / participation
    j = int(np.searchsorted(q, needed - 1e-10))
    if j == len(q):
        j -= 1
    assert q[j] >= needed - 1e-7
    value = dollars[j] - (q[j] - needed) * prices[j]
    return units, value / needed, total, int(times[j])


class Participation:
    def reset(self):
        self.bytime = {}
        self.request_cache = {}
        self.full_size = {}
        self.lag = 500
        self.fraction = 0.01

    def request(self, s, i, side):
        if i not in self.bytime[s]:
            raise KeyError(("unstaged order", s, i))
        key = s, i, side, self.lag
        if key not in self.request_cache:
            t, p, q = self.bytime[s][i]
            self.request_cache[key] = curve(t, p, q, side, when(i), self.lag)
        return self.request_cache[key]

    def quote(self, asset, minute, side, requested, step, case):
        if case.capacity != "tape":
            return super().quote(asset, minute, side, requested, step, case)
        x = self.request(asset, minute, side)
        units, px, volume, ts = spend(
            x, requested, step, self.fraction, when(minute) + 60000 + self.lag - 1
        )
        available = self.full_size.get((asset, minute, side, self.lag), volume)
        if units < requested and available > volume + 1e-6:
            raise ValueError(
                (
                    "retained volume too small",
                    asset,
                    minute,
                    requested,
                    volume,
                    available,
                )
            )
        return units, px, available, ts
