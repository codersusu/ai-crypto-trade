"""Audit only. Reconstruct the 13 round-9 pools and all weights day by day.

This uses the same archived price and trade panels. Selection, ranks, funding
windows and aggregation are recomputed without the production strategy functions.
There is no P&L loop or search for new parameters.
"""
from collections import defaultdict, deque
from math import fsum
import numpy as np


def payments(m):
    """Walk every settlement once and paint a seven-calendar-day flag."""
    c = m.fc.shape[1]
    paid = np.zeros((m.t, c), bool)
    pos = np.zeros_like(paid)
    neg = np.zeros_like(paid)
    prev = {}
    for i in np.argsort(m.dates.astype('i8') * 24 + m.hours, kind='stable'):
        day, j = int(m.dates[i]), int(m.contracts[i])
        h = day * 24 + int(m.hours[i])
        span = min(8, h - prev.get(j, h - 1))
        assert span >= 1
        paid[day, j] = True
        if abs(m.fee[i]) >= 0.001 * span / 8:
            side = pos if m.fee[i] > 0 else neg
            side[day:day + 7, j] = True
        prev[j] = h
    return paid, pos, neg


def daily_pool(close, quote, taker, payments_today, d):
    """Use only the last 90 calendar items at the observation date."""
    q = quote[d - 29:d + 1]
    price = close[max(d - 89, 0):d + 1]
    good = np.isfinite(price[-30:]).all(0) & (q[-1] >= 1_250_000)
    good &= payments_today[d - 6:d + 1].all(0)
    good &= np.isfinite(q).all(0) & (q[-14:] > 0).all(0)
    candidates = np.nonzero(good)[0]
    vol30 = np.median(q[:, candidates], axis=0)
    ids = candidates[vol30 >= 5_000_000]
    b = taker[d - 13:d + 1, ids]
    qq = q[-14:, ids]
    active = np.isfinite(b) & (b >= 0) & (b <= qq)
    ids = ids[active.all(0)]
    if not len(ids):
        return [], [], [], {}, {}
    vol30 = dict(zip(ids, np.median(q[:, ids], axis=0)))
    vol7 = dict(zip(ids, np.median(q[-7:, ids], axis=0)))
    buy = taker[d - 13:d + 1, ids]
    imbalance = (2 * buy - q[-14:, ids]) / q[-14:, ids]
    flow = dict(zip(ids, imbalance.mean(axis=0)))
    returns = price[-21:, ids] / price[-22:-1, ids] - 1
    sigma = dict(zip(ids, np.maximum(0.015, np.std(returns, axis=0, ddof=1))))
    old = np.isfinite(price[:, ids]).sum(axis=0) == 90
    normal = sorted(ids[old], key=lambda j: -vol30[j])[:72]
    young = sorted(ids[~old], key=lambda j: -vol30[j])
    quick = sorted(ids[old], key=lambda j: -vol7[j])[:36]
    return normal, young, quick, flow, sigma


def directional_history(m, d, mature, history, ids):
    """Mark the price outcome on its ending date only, never on the signal date."""
    start, stop, mark = m.fo.iloc[d - 1], m.fo.iloc[d], m.mark.iloc[d - 1]
    if mature:
        moves = {}
        for j in mature:
            a, b = start.iat[j], stop.iat[j]
            moves[j] = (b if np.isfinite(b) else mark.iat[j]) / a - 1 if np.isfinite(a) else 0.
        market = fsum(moves.values()) / len(moves)
        for j, sign in mature.items():
            value = 0.
            if sign and np.isfinite(start.iat[j]):
                value = sign * (moves[j] - market)
                if not np.isfinite(stop.iat[j]):
                    value -= .05 * (1 + moves[j])
            history[j].append((d, value))
    score = {}
    for j in ids:
        queue = history[j]
        while queue and queue[0][0] <= d - 365:
            queue.popleft()
        if len(queue) >= 90:
            score[j] = np.round(fsum(x for _, x in queue) / len(queue), 12)
    return score


def reconstruct_pools(base, young, fast, pos, neg, score):
    head, tail = base[:36], base[36:]
    def hot(j):
        return pos[j] or neg[j]
    extra = [j for j in tail if hot(j)][:6]
    prior = sorted([j for j in tail if score.get(j, 0.) > 0], key=lambda j: -score[j])
    fill = sorted(base[30:], key=lambda j: not hot(j))[:6]
    return dict(core=head, hot=head + extra, matched=base[:36 + len(extra)],
                replace=base[:30] + fill, liquid42=base[:42], wide72=base,
                middle=base[6:42], fast=fast,
                young=head + [j for j in young if hot(j)][:6],
                positive=head + [j for j in tail if pos[j]][:6],
                negative=head + [j for j in tail if neg[j]][:6],
                history=head + prior[:6], both=head + [j for j in prior if hot(j)][:6])


def tranche(ids, flow, sigma):
    """Build both sides of one cohort and its middle-of-rank percentiles."""
    n = len(ids)
    ordered = sorted(ids, key=flow.__getitem__)
    ranks = {}
    i = 0
    while i < n:
        end = i + 1
        while end < n and flow[ordered[end]] == flow[ordered[i]]:
            end += 1
        for j in ordered[i:end]:
            ranks[j] = (i + end) / n - 1
        i = end
    legs = {}
    if n >= 10:
        for names, sign, cap in ((ordered[-3:], 1, .22), (ordered[:3], -1, .14)):
            total = fsum(1 / sigma[j] for j in names)
            for j in names:
                legs[j] = sign * min(cap, .4 / sigma[j] / total)
    return legs, ranks


def portfolio(queue, ids):
    gross = defaultdict(float)
    for legs, _ in queue:
        for j, amount in legs.items():
            gross[j] += amount
    longs = {j: val / len(queue) for j, val in gross.items() if val > 1e-12}
    short = {}
    if len(queue) == 7 and len(ids) >= 10:
        for j in ids:
            if j not in longs and all(j in rank for _, rank in queue):
                short[j] = np.round(fsum(rank[j] for _, rank in queue) / 7, 12)
    weakest = sorted(short, key=short.__getitem__)[:6]
    return longs, weakest


def check():
    from lab9 import load_locked, delayed, indices
    m, r, pools, plans = load_locked()
    lagged = delayed(r, plans)
    target_dates = indices(m, 'whole') - 2
    pay, pos, neg = payments(m)
    assert np.array_equal(pos, r.pos) and np.array_equal(neg, r.neg)
    history = defaultdict(deque)
    maturation = {}
    batches = defaultdict(lambda: deque(maxlen=7))
    close, quote, taker = m.fc.to_numpy(), m.fq.to_numpy(), m.taker.to_numpy()
    max_error, days, targets, nonzero = 0., 0, 0, 0
    for d in range(29, target_dates[-1] + 1):
        ids, young, fast, flow, sigma = daily_pool(close, quote, taker, pay, d)
        score = directional_history(m, d, maturation.pop(d, {}), history, ids)
        if ids:
            middle = np.median([flow[k] for k in ids])
            maturation[d + 3] = {k: np.sign(flow[k] - middle) for k in ids}
        groups = reconstruct_pools(ids, young, fast, pos[d], neg[d], score)
        if d >= target_dates[0]:
            days += 1
            for j in ids:
                assert np.isclose(score.get(j, np.nan), r.prior[d, j], equal_nan=True,
                                  rtol=0., atol=1e-12), (d, j)
        for pool, names in groups.items():
            q = batches[pool]
            q.append(tranche(names, flow, sigma))
            if d < target_dates[0]:
                continue
            assert names == [k for k in pools[pool][d] if k >= 0], (pool, d)
            longs, shorts = portfolio(q, names)
            for lag, table in ((2, plans), (3, lagged)):
                if d + lag >= m.t:
                    continue
                clear = [j for j in shorts if not neg[d + lag - 1, j]]
                for kind in ('open', 'limit', 'veto', 'guard'):
                    scale = kind in ('limit', 'guard')
                    veto = kind in ('veto', 'guard')
                    side = clear if veto else shorts
                    keep = len(side) / max(1, len(shorts)) if veto else 1.
                    desired = {int(j): -.05 if scale else -.06 for j in side}
                    if keep:
                        for j, w in longs.items():
                            desired[int(j)] = keep * (min(.10, 5 * w / 6) if scale else w)
                    tickers, weights = table[pool + '_' + kind]
                    actual = {int(k) - m.s: w for k, w in zip(tickers[d], weights[d]) if abs(w) > 1e-12}
                    assert desired.keys() == actual.keys(), (pool, d, lag, kind, desired, actual)
                    err = max((abs(w - actual[k]) for k, w in desired.items()), default=0.)
                    assert err < 1e-9, (pool, d, lag, kind, err)
                    max_error = max(max_error, err)
                    targets += 1
                    nonzero += len(actual)
    assert days == len(target_dates) and targets == (2 * days - 1) * 52
    print('Independent reconstruction passed.', days, 'days,', targets, 'portfolios,',
          nonzero, 'nonzero positions, maximum difference', max_error)


if __name__ == '__main__':
    check()
