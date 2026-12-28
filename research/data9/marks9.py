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
from bounds import validated, HOUR, IN, load, write, jobs, pull
from sessions import info

OUT = HERE/'inputs'
CACHE = LAB/'cache/round9'
OUT.mkdir(exist_ok=True, parents=True)


def main(check):
    small='--monthly' in sys.argv
    target=OUT/('cohorts.npz' if small else 'marks.npz')
    extra_sources=HERE/('cohort_sources.csv' if small else 'mark_sources.csv')
    if check:
        with np.load(target) as data:
            symbols,codes=data['symbols'],data['keys']
        needs=pd.DataFrame(dict(symbol=symbols[codes%len(symbols)],code=codes,
                date=pd.Timestamp('2019-01-01')+pd.to_timedelta(codes//len(symbols),unit='D')))
    else:
        needs=pd.read_csv(CACHE/('cohort_needs.csv' if small else 'required_marks.csv'),na_filter=False,parse_dates=['date'])
        symbols=np.load(CACHE/'symbols.npy')
    keys=needs.code.to_numpy()
    assert np.all(np.diff(keys)>0)
    np.testing.assert_array_equal(symbols[keys%len(symbols)], needs.symbol)
    np.testing.assert_array_equal(keys//len(symbols), (needs.date-pd.Timestamp('2019-01-01')).dt.days)
    needs['month'] = needs.date.dt.strftime('%Y-%m')
    needs['x'] = needs.symbol.str.slice(2).str.rstrip("@")
    assert needs.symbol.str.startswith('p.').all()
    table = {(v['symbol'],v['month']):v for key in ('markhour_sources','add_marks_sources')
             for v in load(IN/(key+'.csv'))}
    groups = needs.groupby(['x','month'])
    pending = [('perp',x,'markPriceKlines','1h',mo) for x,mo in groups.groups if (x,mo) not in table]
    print('requested',len(keys),'contract-days in',len(groups),'months, new months',len(pending),flush=True)
    extra = jobs(pending,pull,workers=3)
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
    if (lo<=0.).any():
        needs.loc[(lo<=0.).any(axis=1)].to_csv(CACHE/'gaps_marks.csv',index=False)
        raise ValueError(f'Unresolved hours {(lo<=0.).sum()}')
    if check:
        if sources:
            assert sources==load(extra_sources)
        with np.load(target) as data:
            for field,a in [('keys',keys),('lo',lo),('hi',hi),('symbols',symbols)]:
                np.testing.assert_array_equal(a,data[field])
    else:
        if sources:
            write(extra_sources,sources)
        np.savez_compressed(target,keys=keys,lo=lo,hi=hi,symbols=symbols)
    print('remaining cells',int((lo<=0).sum()),'new files',len(sources))


if __name__ == '__main__':
    main('--check' in sys.argv)
