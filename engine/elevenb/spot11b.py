"""Round 11b. Long-only spot controls matched to contemporaneous perpetual pools.

Run --freeze before looking at performance. Existing locks are never overwritten.
Run without options to check targets and rebuild the accounts. Run --verify to
check the published account tables only. Full replay needs the inputs listed
in spot_inputs.csv, the R7 simulator, g++ and the R11 Python environment.

The original R7 spot archive has 587 symbols and 12 discontinuities. It does
not include subsequent Unicode additions. Exchange filters are a snapshot,
with R7 fallback terms for NBT. The matched universes are ranks in perpetual
turnover, then filtered for available liquid spot listings. No market caps,
cross-venue routes, short selling, funding income or leverage enter this book.
The R7 all40 reference also excludes restored NBT. A day without three eligible
names contributes zero to the seven-day target average. The gate comes after
smoothing. Previously held dust can survive a gate closure. A missing open
means zero recovery, regardless of the cause. NAV marks remaining inventory
to the close. Hourly capacity and notional checks are diagnostics only.
"""
from pathlib import Path
from types import SimpleNamespace
import argparse
import gzip
import hashlib
import os
import sys

for env in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[env] = '1'
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'results' / 'round11b'
INPUTS = {
    'cache/round7/spot.csv': '5e17ea76ae85df1adb0491b233e9dd4e5874aa9368f6cf52b26b2e3f93ee333e',
    'inputs/spot/bn_symbols.csv': '6d9d8b47291c9f16e6127fbf80d717ffff23e9d32b41046eacda13e644266b01',
    'research/data11/inputs/calendar.npz': '8d6a0203e90de28af191dc5290e7d4fb8033506548c37ab5db0690b819bd765a',
    'results/round7/signals.csv.gz': 'fa7047ebf51c80b5531e0b3153709e33e402b01ce675fb396a5725f4d9359680',
}
UNITS = {'1000SHIB', '1000XEC', '1000LUNC', '1000PEPE', '1000BONK', '1000FLOKI'}
START, LATE, END = '2021-01-01', '2025-01-01', '2026-12-26'
CAP = 1000.
POOLS = ['all40', 'front', 'outside', 'thin']
SIDES = ['lowvol', 'strength']


def source(label):
    path = ROOT / label
    reader = open
    if not path.exists() and label == 'cache/round7/spot.csv':
        path = path.with_suffix('.csv.gz')
        reader = gzip.open
    with reader(path, 'rb') as f:
        assert hashlib.file_digest(f, 'sha256').hexdigest() == INPUTS[label], label
    return path


def read(file, **kwargs):
    return pd.read_csv(file, keep_default_na=False, na_values=[''], **kwargs)


def output(name, rows):
    data = pd.DataFrame(rows)
    compression = dict(method='gzip', compresslevel=5, mtime=0) if name.endswith('.gz') else None
    data.to_csv(OUT / name, index=False, compression=compression)


def load_spot():
    """Split every discontinuity. A zero-recovery event cannot reopen the next listing."""
    names = read(source('inputs/spot/bn_symbols.csv')).query("pool=='include'").set_index('symbol')
    fields = ['symbol', 'time', 'o', 'h', 'l', 'c', 'quote', 'restored']
    raw = read(source('cache/round7/spot.csv'), usecols=fields)
    assert not raw.duplicated(['symbol', 'time']).any()
    assert (raw.time % 86_400_000 == 0).all()
    assert (raw[['o', 'h', 'l', 'c', 'quote']] > 0).all().all()
    assert set(raw.loc[raw.restored == 1, 'symbol']) == {'NBT'}
    assert set(raw.loc[raw.restored == 0, 'symbol']) <= set(names.index)
    raw['date'] = pd.to_datetime(raw.time, unit='ms')
    diff = raw.groupby('symbol').date.diff().dt.days
    assert (diff.dropna() >= 1).all()
    episode = (diff > 1).groupby(raw.symbol).cumsum()
    assert (diff > 1).sum() == 12
    raw['key'] = raw.symbol + ':' + episode.astype(str)
    directory = (raw[['key', 'symbol', 'restored']].drop_duplicates()
                 .sort_values(['symbol', 'key']).set_index('key'))
    assert directory.index.is_unique and len(directory) == 599
    terms = names.reindex(directory.symbol)[['minimum', 'step', 'max_market_qty']].copy()
    terms.loc['NBT'] = [5., .001, 1.e8]
    terms.loc[terms.max_market_qty <= 0, 'max_market_qty'] = 1.e18
    terms['kind'] = 0.
    rules = np.ascontiguousarray(terms, dtype='d')
    assert np.isfinite(rules).all() and (rules[:, 1:3] > 0).all()
    idx = pd.date_range('2019-01-01', END)
    grid = raw.set_index(['date', 'key'])[['o', 'c', 'quote', 'l', 'h']].unstack()
    def panel(key):
        return grid[key].reindex(index=idx, columns=directory.index)
    px, q = panel('c'), panel('quote')
    liq = q.rolling(30).median()
    ok = px.rolling(90).count().eq(90) & liq.ge(2e6) & q.ge(5e5)
    adv = q.rolling(30, min_periods=15).median().clip(upper=q, axis=None).shift()
    buf = np.zeros((9, len(idx), len(directory)), dtype='d')
    for k, frame in enumerate([panel('o'), px, adv, panel('l'), panel('h')]):
        buf[k] = frame.fillna(0.).to_numpy()
    cols = ('nav spot perp_long perp_short fee funding fills skips limited damage '
            'adverse liquidated turnover decision state retries target').split()
    market = SimpleNamespace(idx=idx, t=len(idx), n=len(directory), symbol=directory.index.tolist(),
                             names=cols, rules=rules, buf=buf)
    return market, directory, px, liq.where(ok)


def matched_masks(m, directory, px):
    """Contract units and contemporaneous price consistency are checked before ranking."""
    with np.load(source('research/data11/inputs/calendar.npz'), allow_pickle=False) as data:
        assert m.idx.equals(pd.DatetimeIndex(data['days']))
        symbols = np.char.rstrip(data['symbols'], '@')
        cells = data['cells']
        def field(name, fill):
            panel = np.full((m.t, len(symbols)), fill)
            panel.flat[cells] = data[name]
            return panel
        q = pd.DataFrame(field('quote', np.nan))
        close = field('close', np.nan)
        known = field('age', False) & field('qualified', False)
        paid = np.zeros_like(known, dtype=bool)
        paid[data['day'], data['asset']] = True
    liquid = q.rolling(30).median()
    ranks = liquid.where(known).rank(axis=1, ascending=False, method='first').to_numpy()
    # The thin diagnostic has its own minimum liquidity and settlement requirements.
    thin = (pd.DataFrame(close).rolling(90).count().eq(90) &
            pd.DataFrame(paid).rolling(7).sum().eq(7) &
            liquid.ge(1.e6) & liquid.lt(5.e6) & q.ge(250_000.)).to_numpy()
    first, end = m.idx.get_loc(START) - 2, m.t - 2
    tiers = dict(front=ranks <= 36, outside=ranks > 72, thin=thin)
    assert [tier[first:end].sum() for tier in tiers.values()] == [78696, 218968, 154057]
    result = {}
    for key, tier in tiers.items():
        seen = np.zeros((m.t, m.n), dtype=bool)
        comparable = np.zeros_like(seen)
        for k, symbol in enumerate(symbols):
            if not tier[:, k].any():
                continue
            root, scale = (symbol[4:], 1000.) if symbol in UNITS else (symbol, 1.)
            for j in np.flatnonzero(directory.symbol.to_numpy() == root):
                price = px.iloc[:, j].to_numpy() * scale
                marked = tier[:, k] & np.isfinite(price)
                assert not (seen[:, j] & marked).any()
                seen[:, j] |= marked
                comparable[:, j] |= marked & (np.abs(close[:, k] / price - 1.) <= .10)
        result[key] = (tier, seen, comparable)
    return result


def signals(m, directory, px, liquid, net):
    legacy = np.broadcast_to(directory.restored.to_numpy() == 0, liquid.shape)
    all40 = liquid.where(legacy).rank(axis=1, ascending=False, method='first') <= 40
    btc = px.loc[:, directory.symbol == 'BTC'].squeeze(axis=1)
    breadth = ((px > px.rolling(50).mean()) & all40).sum(axis=1) / all40.sum(axis=1).clip(lower=1)
    btc_ok = btc > btc.rolling(100).mean()
    gate = (btc_ok & (breadth >= .5)).to_numpy()
    old = read(source('results/round7/signals.csv.gz'), usecols=['date', 'btc100', 'breadth'],
               parse_dates=['date']).set_index('date')
    np.testing.assert_array_equal(btc_ok.loc[old.index], old.btc100)
    np.testing.assert_allclose(breadth.loc[old.index], old.breadth, atol=1e-12)
    masks = matched_masks(m, directory, px)
    universe = px.notna().to_numpy() & legacy
    masks['all40'] = (universe, universe, universe)
    ret = px.pct_change(fill_method=None)
    score = dict(lowvol=-ret.rolling(21).std().clip(lower=.009), strength=px.shift(2) / px.shift(32) - 1.)
    coverage, plans = [], {}
    for key in POOLS:
        tier, seen, paired = masks[key]
        active = liquid.where(paired).rank(axis=1, ascending=False, method='first') <= 40
        for period, start in [('whole', START), ('late', LATE)]:
            use = slice(m.idx.get_loc(start) - 2, m.t - 2)
            counts = active.sum(axis=1).to_numpy()[use]
            coverage.append(dict(pool=key, period=period, days=len(counts),
                pool_days=tier[use].sum(), spot_days=seen[use].sum(), aligned=paired[use].sum(),
                qualified=(liquid.notna().to_numpy() & paired)[use].sum(), top_days=counts.sum(),
                active_days=(counts >= 3).sum(), gated_days=(gate[use] & (counts >= 3)).sum(),
                median_names=np.median(counts), unique_segments=active.iloc[use].any().sum()))
        for style, value in score.items():
            raw = value.where(active).to_numpy()
            selected = np.argsort(-raw, axis=1, kind='stable')[:, :3]
            enough = np.isfinite(np.take_along_axis(raw, selected, axis=1)).all(axis=1)
            assert np.array_equal(enough, active.sum(axis=1).to_numpy() >= 3)
            ids, weights = net((selected, np.broadcast_to(enough[:, None] / 3., selected.shape)), 7, m.n)
            # Round 7 volatility estimator uses the current smoothed basket on trailing returns.
            sample = np.zeros((m.t, 21))
            for lag in range(21):
                history = np.take_along_axis(ret.to_numpy()[:m.t-lag], ids[lag:], axis=1)
                sample[lag:, lag] = (np.nan_to_num(history) * weights[lag:]).sum(axis=1)
            scale = np.minimum(1., .25 / np.maximum(np.std(sample, axis=1, ddof=1) * np.sqrt(365), .12))
            for mode in ('always', 'gate'):
                w = np.ascontiguousarray(weights * scale[:, None])
                if mode == 'gate':
                    w[~gate] = 0.
                assert (w >= 0.).all() and (w.sum(axis=1) <= 1.+1.e-10).all()
                plans[f'{key}_{style}_{mode}'] = (ids, w)
    return coverage, plans

HOURS = {
    'cache/round7/tape_spot.csv': '4a1ed4b5e0efa757acaaf0d3948e7e414d9146d1d2dcbaa0293ab86c25390f15',
    'cache/round7/session_spot.csv': 'fc8165bbc8e767c50a0423f426a20a4240e9c8172113f5d1f8a86c63bd431274',
    'research/data7/inputs/hours_spot.csv.gz': '0b5667ac7c2784b5cc89b827ec365d7497fc6573bdb42bc82ca09da283b6d89f',
    'research/data7/inputs/add_hours_spot.csv.gz': 'b1556ce5a7fba9d20857eed346a77a540690713adcc0ad4be95f6f0e31271867',
}
INPUTS.update(HOURS)


def same(name, records):
    pd.testing.assert_frame_equal(pd.DataFrame(records), read(OUT / name),
                                  rtol=1e-11, atol=1e-11, check_dtype=False)


def frozen(freeze):
    sys.path.insert(0, str(ROOT / 'engine' / 'seven'))
    from simulate import net
    m, directory, px, liquid = load_spot()
    coverage, plans = signals(m, directory, px, liquid, net)
    locks = []
    for name, (ids, w) in plans.items():
        h = hashlib.sha256('\n'.join(m.symbol).encode())
        h.update(ids.astype('<i4').tobytes())
        h.update(w.astype('<f8').tobytes())
        locks.append(dict(name=name, rows=len(ids), width=ids.shape[1], days=(w.sum(1)>0).sum(),
                          sha256=h.hexdigest()))
    for key in HOURS:
        source(key)
    for name, records in [('spot_lock.csv', locks), ('spot_pools.csv', coverage),
                          ('spot_inputs.csv', [dict(file=f, sha256=v) for f, v in INPUTS.items()])]:
        if freeze and not (OUT / name).exists():
            output(name, records)
        same(name, records)
    print('Locked', len(plans), 'spot accounts')
    return m, directory, plans


def hourly(m, directory):
    """Compare order units to 1 bp of the smaller adjacent hourly volume ex post.

    A sale uses UTC hours 00/01. A purchase uses 01/02. These diagnostics never
    affect today's fills. They cannot establish whether the open was tradable.
    """
    fields = ['symbol', 'time', 'slots', 'v0', 'v1', 'v2', 'px1', 'px2']
    frames = [read(source(k), usecols=fields) for k in HOURS]
    h = pd.concat(frames, ignore_index=True).drop_duplicates(['symbol', 'time'])
    h = h[h.symbol.isin(directory.symbol)]
    names = pd.Index(directory.symbol.unique())
    rows = m.idx.get_indexer(pd.to_datetime(h.time, unit='ms'))
    cols = names.get_indexer(h.symbol)
    assert rows.min() >= 0 and cols.min() >= 0
    lim = np.full((2, m.t, len(names)), np.nan)
    vwap = np.full_like(lim, np.nan)
    slots = h.slots.to_numpy(dtype=int)
    for k in (0, 1):
        mask = 3 << k
        volume = np.minimum(h[f'v{k}'], h[f'v{k+1}'])
        capacity = np.where(h[f'px{k+1}'] > 0., volume * .0001, 0.)
        lim[k, rows, cols] = np.where((slots & mask) == mask, capacity, np.nan)
        vwap[k, rows, cols] = np.where((slots & mask) == mask, h[f'px{k+1}'], np.nan)
    return lim, vwap, names.get_indexer(directory.symbol)


def audit(m, y, trades, lag, mult, hour):
    """Independently rebuild spot positions, USDT and the mark from the fill ledger."""
    assert trades.kind.isin([1, 2]).all()
    active = trades.kind.eq(1).to_numpy()
    t = m.idx.get_indexer(trades.time)
    j = trades.id.to_numpy(dtype=int)
    offset = m.idx.get_loc(y.index[0])
    d = t - offset
    qty = trades.units.to_numpy()
    price = trades.price.to_numpy()
    cost = trades.cost.to_numpy()
    values = np.abs(qty * price)
    assert (t[active] - m.idx.get_indexer(trades.signal[active]) == lag).all()
    assert (m.buf[0, t[~active], j[~active]] == 0.).all()
    assert (price[~active] == 0.).all() and (cost[~active] == 0.).all()
    np.testing.assert_array_equal(m.buf[0, t[active], j[active]], price[active])
    lots = qty / m.rules[j, 1]
    assert (np.abs(lots - np.rint(lots)) < .001).all()
    assert (values[active] + 1e-7 >= np.maximum(5., m.rules[j[active], 0])).all()
    assert (np.abs(qty[active]) <= m.rules[j[active], 2] + m.rules[j[active], 1]*1e-6).all()
    assert (values[active] <= .0002*m.buf[2, t[active], j[active]] + 1e-7).all()
    fee = cost[active] / values[active]
    assert ((fee >= .0018*mult-1e-12) & (fee <= .0036*mult+1e-12)).all()
    assert not trades.duplicated(['time', 'id']).any()
    ix, col = np.unique(j, return_inverse=True)
    pos = np.zeros((len(y), len(ix)))
    pos[d, col] = qty
    pos = pos.cumsum(axis=0)
    pos[np.abs(pos) < m.rules[None, ix, 1]*.0001] = 0.
    assert (pos >= 0.).all()
    np.testing.assert_allclose(pos[d, col], trades.position, rtol=1e-9, atol=1e-6)
    cash = CAP - np.bincount(d, weights=qty*price+cost, minlength=len(y)).cumsum()
    assert cash.min() > -1e-7 and trades.cash.min() > -1e-7
    marked = pos * m.buf[1, offset:offset+len(y)][:, ix]
    np.testing.assert_allclose(cash + marked.sum(1), y.nav, rtol=1e-10, atol=1e-6)
    np.testing.assert_allclose(marked.sum(1), y.spot, rtol=1e-10, atol=1e-6)
    dust = np.where(marked+1e-8 < np.maximum(5., m.rules[ix, 0]), marked, 0.).sum(1)
    lim, vwap, aliases = hour
    pair = ((qty[active] > 0).astype(int), t[active], aliases[j[active]])
    allowed = lim[pair]
    missing = np.isnan(allowed)
    shortfall = np.abs(qty[active]) > allowed + 1e-10
    required = np.maximum(5., m.rules[j[active], 0])
    minimum = (~shortfall) & (np.abs(qty[active])*vwap[pair] + 1e-7 < required)
    return dict(hour_missing=missing.sum(), hour_short=shortfall.sum(),
                hour_minimum=minimum.sum(),
                hour_missing_share=values[active][missing].sum()/values.sum(),
                hour_short_share=values[active][shortfall].sum()/values.sum(),
                hour_minimum_share=values[active][minimum].sum()/values.sum(),
                min_cash=cash.min(), peak_weight=(marked.max(1)/y.nav).max(),
                last_dust=dust[-1], peak_dust=(dust/y.nav).max())


def windows():
    for label, start in [('whole', START), ('late', LATE)]:
        yield label, 'base', start, END
        yield label, 'joint', start, END
    for start in pd.date_range(START, LATE, freq='MS'):
        yield 'restart', 'base', str(start.date()), str((start + pd.Timedelta(days=719)).date())


def replay(m, directory, plans):
    from simulate import simulate
    hour = hourly(m, directory)
    rows, curves = [], []
    for name, plan in plans.items():
        for period, case, start, end in windows():
            lag, mult = (2, 1.) if case == 'base' else (3, 2.)
            full = period != 'restart'
            record = simulate(m, plan, (start, end), cap=CAP, lag=lag, mult=mult,
                              mode='full' if full else 'summary')
            stats, extra = record, {}
            if full:
                stats, y, orders = record
                assert (y[['perp_long', 'perp_short', 'funding', 'liquidated']] == 0).all().all()
                assert y.nav.min() > 0 and (y.spot <= y.nav+1e-7).all()
                extra = audit(m, y, orders, lag, mult, hour)
                curves.append(y[['nav']].reset_index().assign(name=name, period=period, case=case))
            assert stats['fund'] == stats['over1x'] == stats['ruin'] == 0
            keys = ('final cagr dd stress sharpe trades skip cost cap_hits gross turn worst '
                    'forced lost ruin over1x').split()
            rows.append(dict(name=name, period=period, case=case, start=start, end=end,
                             days=(pd.Timestamp(end)-pd.Timestamp(start)).days+1,
                             **{k: stats[k] for k in keys}, **extra))
    output('spot_accounts.csv.gz', rows)
    # Wide format keeps all four daily equity curves per name in a compact archive.
    nav = pd.concat(curves, ignore_index=True)
    curves = nav.pivot(index=['period','case','date'], columns='name', values='nav')
    output('spot_nav.csv.gz', curves.reset_index())
    output('spot_summary.csv', summarize(pd.DataFrame(rows)))


def summarize(frame):
    rows = []
    for name, group in frame.groupby('name', sort=False):
        pool, style, mode = name.split('_')
        main = group[group.period != 'restart'].set_index(['period', 'case'])
        whole, late = main.loc[('whole', 'base')], main.loc[('late', 'base')]
        reset = group[group.period == 'restart']
        assert len(reset) == 49 and (reset.days == 720).all()
        rows.append(dict(name=name, pool=pool, style=style, mode=mode,
                         whole=whole.cagr, late=late.cagr, restart=reset.cagr.median(),
                         positive=(reset.cagr > 0).sum(), over50=(reset.cagr >= .50).sum(),
                         whole_dd=whole.dd, late_dd=late.dd, restart_max_dd=reset.dd.max(),
                         whole_joint=main.loc[('whole','joint'), 'cagr'],
                         late_joint=main.loc[('late','joint'), 'cagr'],
                         whole_final=whole.final, whole_gross=whole.gross,
                         whole_cost=whole.cost, whole_trades=whole.trades, whole_forced=whole.forced,
                         whole_lost=whole.lost, hour_missing=whole.hour_missing,
                         hour_short=whole.hour_short, hour_minimum=whole.hour_minimum))
    return pd.DataFrame(rows)


def verify():
    frame = read(OUT / 'spot_accounts.csv.gz')
    nav = read(OUT / 'spot_nav.csv.gz', parse_dates=['date'])
    locked = read(OUT / 'spot_lock.csv')
    expected = {f'{p}_{s}_{g}' for p in POOLS for s in SIDES for g in ['always', 'gate']}
    assert set(locked.name) == set(frame.name) == set(nav.columns[3:]) == expected
    assert len(locked) == 16 and len(frame) == 16*53 and len(nav) == 2*(2186+725)
    assert frame[['over1x','ruin']].eq(0.).all().all()
    assert (frame.final > 0.).all() and frame.gross.between(0., 1.).all()
    assert frame.dd.between(0., 1.).all()
    np.testing.assert_allclose((frame.final/CAP)**(365./frame.days)-1., frame.cagr, atol=1e-11)
    assert not nav.duplicated(['date', 'period', 'case']).any()
    for name, group in frame.groupby('name', sort=False):
        assert list(group[['period','case','start','end']].itertuples(index=False, name=None)) == list(windows())
        for row in group[group.period != 'restart'].itertuples():
            view = nav[(nav.period == row.period) & (nav.case == row.case)]
            assert pd.DatetimeIndex(view.date).equals(pd.date_range(row.start, row.end))
            curve = np.r_[CAP, view[name]]
            np.testing.assert_allclose(curve[-1], row.final)
            np.testing.assert_allclose((1.-curve/np.maximum.accumulate(curve)).max(), row.dd)
            assert row.min_cash >= -1e-7 and row.peak_weight <= 1.+1e-7
            assert row.hour_short + row.hour_missing + row.hour_minimum <= row.trades
            assert row.hour_short_share + row.hour_missing_share + row.hour_minimum_share <= 1.+1e-9
    # Published R7 strategies.csv, lowvol / whole / 1000, same daily book.
    ref = frame.query("name=='all40_lowvol_always' and period=='whole' and case=='base'").iloc[0]
    np.testing.assert_allclose([ref.final, ref.cost, ref.dd, ref.trades],
                               [1957.712649561251, 613.7841411187519, .5865545415502076, 6863],
                               rtol=1e-10)
    summary = summarize(frame)
    same('spot_summary.csv', summary)
    print(summary[['name','whole','late','restart','whole_dd','late_dd','whole_joint','late_joint']].to_string(index=False))
    print('Spot tables verified:', len(frame), 'windows')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    flags = parser.add_mutually_exclusive_group()
    flags.add_argument('--freeze', action='store_true')
    flags.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    if args.freeze:
        OUT.mkdir(exist_ok=True, parents=True)
        frozen(True)
    elif args.verify:
        verify()
    else:
        replay(*frozen(False))
        verify()
