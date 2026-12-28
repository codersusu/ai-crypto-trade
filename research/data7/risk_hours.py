"""Acquire only missing high/low marks for the supplementary margin checks.

Optional source step. Reproduction uses the frozen risk_bounds.npz, with a
separate signature from the original tape. Never changes signals or fills.
"""
from pathlib import Path
import sys
import pandas as pd
import numpy as np
from sessions import info
from bounds import validated, HOUR, IN, HERE, load, write, jobs, pull


def build(path=None, check=False):
    with np.load(IN/'bounds.npz') as raw:
        symbols, old = raw['symbols'], raw['keys']
    if path is not None:
        needs = pd.read_csv(path, na_filter=False, parse_dates=['date']).sort_values('code').reset_index(drop=True)
    else:
        # Only the list of contract-days is supplied. OHLC comes from the
        # hash-checked monthly archive and the corroborating daily files.
        with np.load(IN/'risk_bounds.npz') as supplemental:
            codes = supplemental['keys']
        dates = pd.Timestamp('2019-01-01') + pd.to_timedelta(codes // len(symbols), unit='D')
        needs = pd.DataFrame(dict(symbol=symbols[codes % len(symbols)], date=dates, code=codes))
    keys = needs.code.to_numpy()
    assert np.all(np.diff(keys) > 0) and not np.intersect1d(old, keys).size
    np.testing.assert_array_equal(symbols[keys % len(symbols)], needs.symbol)
    np.testing.assert_array_equal(keys // len(symbols), (needs.date - pd.Timestamp('2019-01-01')).dt.days)
    needs['month'] = needs.date.dt.strftime('%Y-%m')
    needs['x'] = needs.symbol.str.slice(2)
    assert needs.symbol.str.startswith('p.').all()
    table = {(v['symbol'], v['month']): v for key in ['markhour_sources', 'add_marks_sources']
             for v in load(IN/(key + '.csv'))}
    groups = needs.groupby(['x','month'])
    pending = [('perp', x, 'markPriceKlines', '1h', mo) for x, mo in groups.groups if (x, mo) not in table]
    extra = jobs(pending, pull, workers=2)
    assert len(extra) == len(pending)
    for row in extra:
        table[row['symbol'],row['month']] = row
    lo = np.zeros((len(needs),24))
    hi = np.zeros_like(lo)
    for (x, mo), group in groups:
        bars = validated(table[x,mo])
        if bars is None:
            continue
        stamp = bars[:,0].astype('i8') // HOUR
        aim = (group.date.to_numpy().astype('datetime64[D]').astype('i8')[:,None]*24 + np.arange(24)).ravel()
        idx = np.searchsorted(stamp,aim).clip(0, len(stamp)-1)
        matched = stamp[idx] == aim
        lo[group.index] = np.where(matched, bars[idx,3], 0.).reshape(-1,24)
        hi[group.index] = np.where(matched, bars[idx,2], 0.).reshape(-1,24)
    missing = (lo <= 0).any(axis=1)
    tasks = [('perp', r.x, r.date.strftime('%Y-%m-%d'), 'markPriceKlines')
             for r in needs[missing].itertuples()]
    print('needed', len(keys), 'month gaps', len(tasks), flush=True)
    by_day = {(r.x, r.date):r.Index for r in needs[missing].itertuples()}
    sources = [dict(url=r['url'],sha256=r['sha256']) for r in extra]
    checked = jobs(tasks, info, workers=3)
    assert len(checked) == len(tasks)
    for src, _, joined in checked:
        sources.extend(dict(url=r['url'],sha256=r['sha256']) for r in src)
        for bar in joined:
            i = by_day[bar['symbol'],pd.Timestamp(bar['time'],unit='ms')]
            h = bar['hour']
            if lo[i,h] == 0:
                lo[i,h],hi[i,h] = bar['l'],bar['h']
    assert np.all((hi >= lo) & (lo >= 0.))
    sources = sorted(sources, key=lambda r:r['url'])
    if check:
        assert sources == load(HERE/'risk_sources.csv')
        with np.load(IN/'risk_bounds.npz') as data:
            for field, a in [('keys', keys), ('lo', lo), ('hi', hi), ('symbols', symbols)]:
                np.testing.assert_array_equal(a, data[field])
    else:
        write(HERE/'risk_sources.csv', sources)
        np.savez_compressed(IN/'risk_bounds.npz', keys=keys, lo=lo, hi=hi, symbols=symbols)
    print('remaining cells', int((lo<=0).sum()), 'sources', len(sources))


if __name__ == '__main__':
    if sys.argv[1:] == ['--check']:
        build(check=True)
    else:
        build(Path(sys.argv[1]) if len(sys.argv)>1 else None)
