"""Optional recovery from the official archive only. Never amend a signed signal.

The compact supplements used by the offline runner are separately checksummed.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[1]
sys.path.insert(0,str(LAB / 'research/data7'))
from aggregate import FIELDS, reduce_file, archive, tail
from bounds import validated, HOUR, IN, load, write, jobs, pull
from sessions import info

OUT = HERE/'inputs'
CACHE = LAB/'cache/round8'
OUT.mkdir(exist_ok=True, parents=True)


def fill_hours(check):
    if check:
        src = load(HERE/'execution_sources.csv')
    else:
        gaps = pd.read_csv(CACHE/'initial_gaps.csv', na_filter=False)
        months = {('perp', x[2:], 'klines', '1h', d[:7]) for x, d in zip(gaps.symbol, gaps.date)}
        src = [r for key in sorted(months) for r in (tail(key) if key[-1]=='2026-12' else archive(key))]
        assert all(r['sha256'] for r in src) and len(src) == len(months)
    frame = pd.DataFrame([day for row in src for day in reduce_file(row)], columns=FIELDS)
    assert not frame.duplicated(['symbol','time']).any()
    assert (frame.slots==7).all() and (frame.n==24).all() and not frame.errors.any()
    daily = pd.read_csv(LAB/'cache/round7/perp.csv',na_filter=False)
    cmp = frame.merge(daily, on=['symbol','time'], validate='one_to_one', suffixes=['','_daily'])
    assert len(cmp)==len(frame)
    for k in ('quote','taker','volume','o','h','l','c'):
        np.testing.assert_allclose(cmp[k],cmp[k+'_daily'],rtol=1.e-4)
    data = frame.to_csv(index=False)
    if check:
        assert data == (OUT/'execution.csv').read_text()
    else:
        write(HERE/'execution_sources.csv',src)
        (OUT/'execution.csv').write_text(data)
    print('execution',len(frame),'days',flush=True)


def mark_hours(check):
    with np.load(IN/'bounds.npz') as raw:
        symbols, old = raw['symbols'], raw['keys']
    with np.load(IN/'risk_bounds.npz') as raw:
        old = np.r_[old,raw['keys']]
    if check:
        with np.load(OUT/'marks.npz') as f:
            codes = f['keys']
        needs = pd.DataFrame(dict(symbol=symbols[codes%len(symbols)],code=codes,
                date=pd.Timestamp('2019-01-01') + pd.to_timedelta(codes//len(symbols),unit='D')))
    else:
        needs = pd.read_csv(CACHE/'required_marks.csv',na_filter=False,parse_dates=['date'])
    keys = needs.code.to_numpy()
    assert np.all(np.diff(keys)>0) and not np.intersect1d(old,keys).size
    np.testing.assert_array_equal(symbols[keys%len(symbols)], needs.symbol)
    np.testing.assert_array_equal(keys//len(symbols), (needs.date-pd.Timestamp('2019-01-01')).dt.days)
    needs['month'] = needs.date.dt.strftime('%Y-%m')
    needs['x'] = needs.symbol.str.slice(2)
    assert needs.symbol.str.startswith('p.').all()
    table = {(v['symbol'],v['month']):v for key in ('markhour_sources','add_marks_sources')
             for v in load(IN/(key+'.csv'))}
    groups = needs.groupby(['x','month'])
    pending = [('perp',x,'markPriceKlines','1h',mo) for x,mo in groups.groups if (x,mo) not in table]
    extra = jobs(pending,pull,workers=2)
    assert len(extra)==len(pending)
    for row in extra:
        table[row['symbol'],row['month']] = row
    lo = np.zeros((len(needs),24))
    hi = np.zeros_like(lo)
    for (x,mo), group in groups:
        bars = validated(table[x,mo])
        if bars is None:
            continue
        stamp = bars[:,0].astype('i8')//HOUR
        aim = (group.date.to_numpy().astype('datetime64[D]').astype('i8')[:,None]*24 + np.arange(24)).ravel()
        idx = np.searchsorted(stamp,aim).clip(0, len(stamp)-1)
        matched = stamp[idx] == aim
        lo[group.index] = np.where(matched,bars[idx,3],0.).reshape(-1,24)
        hi[group.index] = np.where(matched,bars[idx,2],0.).reshape(-1,24)
    missing = (lo<=0).any(axis=1)
    tasks = [('perp',r.x,r.date.strftime('%Y-%m-%d'),'markPriceKlines')
             for r in needs[missing].itertuples()]
    print('needed',len(keys),'month gaps',len(tasks),flush=True)
    by_day = {(r.x,r.date):r.Index for r in needs[missing].itertuples()}
    sources = [dict(url=r['url'],sha256=r['sha256']) for r in extra]
    checked = jobs(tasks,info,workers=3)
    assert len(tasks)==len(checked)
    for src,_,joined in checked:
        sources.extend(dict(url=r['url'],sha256=r['sha256']) for r in src)
        for bar in joined:
            i = by_day[bar['symbol'],pd.Timestamp(bar['time'],unit='ms')]
            h = bar['hour']
            if lo[i,h]==0:
                lo[i,h],hi[i,h] = bar['l'],bar['h']
    assert np.all((hi>=lo)&(lo>=0.))
    sources = sorted(sources,key=lambda r:r['url'])
    if check:
        if sources:
            assert sources==load(HERE/'mark_sources.csv')
        with np.load(OUT/'marks.npz') as data:
            for field,a in [('keys',keys),('lo',lo),('hi',hi),('symbols',symbols)]:
                np.testing.assert_array_equal(a,data[field])
    else:
        if sources:
            write(HERE/'mark_sources.csv',sources)
        np.savez_compressed(OUT/'marks.npz',keys=keys,lo=lo,hi=hi,symbols=symbols)
    print('remaining cells',int((lo<=0).sum()),'new files',len(sources))


if __name__ == '__main__':
    {'execution':fill_hours,'marks':mark_hours}[sys.argv[1]]('--check' in sys.argv)
