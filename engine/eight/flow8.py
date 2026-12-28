"""One signal, two opportunity sets, and a manager that can only shrink risk.

The price panel, settlement register and lot rules are exactly those of round 7.
All t-indexed portfolio outputs are formed at the end of UTC day t.
"""
import sys
import hashlib
import json
from pathlib import Path
from dataclasses import dataclass

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'engine/seven'))
from book import Book, SPANS, DATA, DAY, CUTOFF, OUT7, csv, export
from strategies import Research, top, flows
from factors import Plan, Universe, col, flow
from round6 import weak_order, book

OUT = ROOT / 'results/round8'
IN = ROOT / 'research/data8/inputs'
CACHE = ROOT / 'cache/round8'
for directory in (OUT, CACHE):
    directory.mkdir(exist_ok=True, parents=True)
FOUR = frozenset(['BTW', 'EVAA', 'LAB', 'SIREN'])
METHODS = ('volume', 'day', 'clock')
SCOPES = ('all', 'quiet')
RISK = ('full', 'risk', 'flat')
NAMES = tuple(f'{f}_{s}_{b}' for f in METHODS for s in SCOPES for b in RISK)
LEGACY = tuple(f'{f}_{s}_old' for f in METHODS for s in SCOPES) + ('core7',)
PRIMARY = 'clock_quiet_risk'
MATCH = ('clock_quiet_full', PRIMARY, 'clock_quiet_flat')
BASE = 'volume_all_full'
SPOTCHECK = (BASE, 'clock_all_full', 'volume_quiet_risk', *MATCH,
             'volume_all_old', 'core7')
MAIN = ('whole', 'post', 'late')
PERIODS = ('whole', 'dev', 'pair1', 'pair2', 'val', 'post', 'late')
CAPS = (1000, 100, 10000)


def write(name, data):
    export(name, data, folder=OUT)


def record(name, fields):
    (OUT / name).write_text(json.dumps(fields, allow_nan=False, sort_keys=True,
                                       ensure_ascii=False, indent=2) + '\n')


def fingerprint(plan, n=None):
    ids, weights = plan
    # Ignore all-zero trailing storage columns in truncated legacy plans.
    k = max(1, (ids[:n] >= 0).sum(axis=1).max())
    assert (weights[:n, k:] == 0).all()
    z = hashlib.sha256()
    for data in (ids[:n, :k], weights[:n, :k].round(13)):
        z.update(np.ascontiguousarray(data).tobytes())
    return z.hexdigest()


def elapsed(m):
    # Ordered by settlement time inside each symbol. Use actual timestamps,
    # never the next fee, and do arithmetic on a wide integer.
    t = m.dates.astype('i8') * 24 + m.hours
    gap = pd.Series(t).groupby(m.contracts).diff().to_numpy()
    assert np.all(gap[~np.isnan(gap)] >= 1)
    return np.minimum(8, np.nan_to_num(gap, nan=1.))


def calm(m):
    hours = elapsed(m)
    big = np.abs(m.fee) >= .001 * hours / 8.
    state = pd.DataFrame(m.sum_event(big), index=m.idx, columns=m.fc.columns)
    return state.rolling(7).sum().eq(0.)


def hourly_imbalance(m, details=False):
    """Align compact independently extracted hour totals to the corrected daily panel."""
    assert m.src == 'binance'
    with np.load(IN / 'clock.npz') as raw:
        a = {k: raw[k] for k in raw.files}
    symbols, dates = a['symbols'][a['asset']], a['time']
    day = (dates // DAY - m.idx[0].value // 10**6 // DAY).astype('i')
    assert (dates % DAY == 0).all()
    assert np.unique(day.astype('i8')*len(a['symbols']) + a['asset']).size == len(day)
    q, b = m.fq.to_numpy(), m.taker.to_numpy()
    ok = (q > 0) & (b >= 0) & (b <= q)
    out = np.full(q.shape, np.nan)
    flags = np.where(ok, 1, 0).astype('i1')
    peak = np.full(q.shape, np.nan) if details else None
    for suffix in (['', '@'] if m.expanded else ['']):
        ids = m.fc.columns.get_indexer(symbols if not suffix else np.char.add(symbols, suffix))
        src = np.flatnonzero((day >= 0) & (day < m.t) & (ids >= 0))
        i, j = day[src], ids[src]
        use = ok[i, j]
        src, i, j = src[use], i[use], j[use]
        full = (a['rows'][src] == 24) & (a['valid'][src] == 24)
        equal_q = abs(a['quote'][src] - q[i, j]) <= 1.e-4*q[i, j]
        equal_b = abs(a['taker'][src] - b[i, j]) <= 1.e-4*b[i, j]
        good = full & equal_q & equal_b
        assert np.isfinite(a['avg'][src[good]]).all() and (abs(a['avg'][src[good]]) <= 1.).all()
        flags[i, j] = np.where(~full, 2, np.where(good, 4, 3))
        out[i[good], j[good]] = a['avg'][src[good]]
        if details:
            peak[i[good], j[good]] = a['peak_share'][src[good]]
    return pd.DataFrame(out, index=m.idx, columns=m.fc.columns), flags, peak


def conflict(m):
    x = csv(OUT7 / 'perp_resolution.csv', parse_dates=['date'])
    x = x[x.source.eq('uncertain') & x.date.isin(m.idx) & x.symbol.isin(m.fc.columns)]
    mask = np.zeros(m.fc.shape, dtype=bool)
    mask[m.idx.get_indexer(x.date), m.fc.columns.get_indexer(x.symbol)] = True
    return mask


def signals(m, clean=False):
    hourly, flags, peak = hourly_imbalance(m, details=True)
    q = m.fq
    b = m.taker.where(q.gt(0) & m.taker.ge(0) & m.taker.le(q))
    daily = (2.*b - q) / q
    if clean:
        mask = conflict(m)
        hourly = hourly.mask(mask)
        b = b.mask(mask)
        daily = daily.mask(mask)
    return {'volume': flow(b, q, 14), 'day': daily.rolling(14).mean(),
            'clock': hourly.fillna(daily).rolling(14).mean(),
            'complete': hourly.rolling(14).mean()}, flags, peak


def shocks(m):
    bounds = []
    for field, mode in ((3, 'min'), (4, 'max')):
        mark = pd.DataFrame(m.buf[field, :, m.s:], index=m.idx, columns=m.fc.columns)
        ratio = (mark.where(mark > 0) / m.mark.shift()).rolling(30)
        bounds.append(ratio.min().clip(upper=1.).to_numpy() if mode == 'min'
                      else ratio.max().clip(lower=1.).to_numpy())
    return bounds


def budget(m, plan, bounds, fixed=None):
    ids, w = plan
    long, short = ids[:, :6] - m.s, ids[:, 6:] - m.s
    active = ids[:, 0] >= 0
    low = np.where(active[:, None], col(bounds[0], long), 1.)
    high = np.where(active[:, None], col(bounds[1], short), 1.)
    assert np.isfinite(low + high).all()
    # Long: 1 - low + .05 low. Short: high - 1 + .05 high.
    # Joint extra shock is applied on top of both already stressed short prices.
    loss = .05 * ((1. - .95*low).sum(1) + (1.05*high - 1.).sum(1))
    cascade = .05 * 5. * 1.05 * np.sort(high, axis=1)[:, -2:].sum(1)
    need = np.where(active, loss + cascade, 0.)
    scale = np.minimum(1., .80 / np.maximum(need, 1.e-12))
    train = (m.idx >= '2020-12-30') & (m.idx <= '2023-12-29') & active
    if fixed is None:
        assert train.any(), 'use a previously frozen scale when the venue has no development data'
        fixed = float(scale[train].mean())
    assert 0. < fixed <= 1.
    assert (scale*need <= .8000000001).all()
    variants = {'full': plan, 'risk': (ids, w*scale[:, None]), 'flat': (ids, w*fixed)}
    return variants, need, scale, fixed


def symmetric(m, u, score):
    strong = np.argsort(-score, axis=1, kind='stable')[:, :6]
    weak = np.argsort(score, axis=1, kind='stable')[:, :6]
    on = (np.isfinite(score).sum(1) >= 12) & (col(score, strong)[:, -1] > col(score, weak)[:, -1])
    ids = np.ascontiguousarray(col(u.ids, np.column_stack([strong, weak])) + m.s, dtype='i')
    ids[~on] = -1
    assert (np.diff(np.sort(ids[on], axis=1), axis=1) > 0).all()
    w = np.zeros(ids.shape)
    w[on, :6], w[on, 6:] = .05, -.05
    return ids, w


@dataclass
class Panel:
    ids: np.ndarray
    raw: np.ndarray
    score: np.ndarray
    need: np.ndarray
    scale: np.ndarray
    fixed: float
    active: np.ndarray


class Lab:
    """Precompute venue panels once. Membership filters operate before top-36."""
    def __init__(self, m, source=None, clean=False):
        self.m = m
        if source is None:
            self.data, self.flags, self.peak = signals(m, clean)
            self.join = None
        else:
            assert m.src == 'bybit'
            mapped = source.m.fc.reindex_like(m.fc)
            self.join = (m.fc / mapped - 1.).abs() <= .10
            self.data = {k: v.reindex_like(m.fc).where(self.join) for k, v in source.data.items()}
        self.liquidity, self.allowed = top(m)
        self.mature = top(m, 'mature')[0]
        self.quiet = calm(m)
        self.bounds = shocks(m)
        self.vol = m.fc.pct_change(fill_method=None).rolling(21).std().to_numpy()

    def make(self, methods=METHODS, scopes=SCOPES, *, exclude=(), members=None,
             mature=False, unrestricted=False, complete=False, legacy=False, fixed=None):
        m = self.m
        liq = (self.mature if mature else self.liquidity).copy()
        if self.join is not None:
            liq = liq.where(self.join)
        names = m.fc.columns.str.rstrip('@')
        if exclude:
            liq.loc[:, names.isin(exclude)] = np.nan
        if members is not None:
            liq.loc[:, ~names.isin(members)] = np.nan
        allow = self.allowed.to_numpy() if not unrestricted else np.ones(liq.shape, bool)
        p, panels = {}, {}
        for s in scopes:
            assert s in SCOPES
            q = liq.where(self.quiet) if s == 'quiet' else liq
            for f in methods:
                key = f'{f}_{s}'
                x = self.data['complete' if f == 'clock' and complete else f]
                data = ({'regular': q.to_numpy()}, allow, dict(f14=x.to_numpy(), vol=self.vol))
                u = Universe(m, data, 'top36')
                score = np.round(weak_order(m, u), 12)
                plan = symmetric(m, u, score)
                sizes, need, scale, c = budget(m, plan, self.bounds, None if fixed is None else fixed[key])
                panels[key] = Panel(u.ids, np.where(u.ok, u.d['f14'], np.nan), score,
                                    need, scale, c, plan[0][:, 0] >= 0)
                for k, pp in sizes.items():
                    p[key + '_' + k] = pp
                if legacy:
                    leg = u.plan(Plan())
                    empty = np.full((m.t, 1), -1, dtype='i'), np.zeros((m.t, 1))
                    p[key + '_old'] = book(m, u, score, leg, empty, np.ones(m.t), np.zeros(m.t), buffer=False)
        return p, panels

    def main(self):
        p, panels = self.make(legacy=True)
        reference = Research(self.m)
        p['core7'] = reference.plans['core']
        for left, right in zip(reference.plans['flow'], p['volume_all_old']):
            np.testing.assert_array_equal(left, right)
        assert set(p) == set(NAMES + LEGACY)
        return p, panels


def locked(lab):
    p, panels = lab.main()
    drop, alt = lab.make(exclude=FOUR, legacy=True)
    drop['core7'] = Research(lab.m, pool='exclude4').plans['core']
    stamp = json.loads((OUT / 'lock.json').read_text())
    for name, plans in [('base', p), ('exclude4', drop)]:
        assert {k: fingerprint(v) for k, v in plans.items()} == stamp[name]
    return p, drop, panels, alt
