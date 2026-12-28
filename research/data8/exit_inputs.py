"""Audit supplement. Seven-day wind-down, volume limits and realized intrahour trading ranges."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from clock_data import sources,getbartape,DAY,HOUR,END,HERE,ROOT
from collect import load

TARGET = HERE/'exit_capacity.csv.gz'


def main(check):
    rows = [r for r in sources()+load(HERE/'execution_sources.csv')+load(HERE/'tail_sources.csv')
            if r['month']=='2026-12' and r['sha256']]
    assert len(set(q['symbol'] for q in rows))==len(rows)
    tape = []
    for r in sorted(rows,key=lambda v:v['symbol']):
        x = getbartape(r)
        if not x:
            continue
        z = np.asarray([a[:11] for a in x],dtype='d')
        t = z[:,0].astype('i8')
        assert (t%HOUR==0).all() and (np.diff(t)>0).all() and t.max()<END
        valid = ((z[:,6]-t==HOUR-1)&(z[:,3]>0.)&(z[:,3]<=z[:,[1,4]].min(1))&
                 (z[:,2]>=z[:,[1,4]].max(1))&(z[:,10]>=0.)&(z[:,10]<=z[:,7]+1.e-6)&
                 (z[:,5]>=0.)&(z[:,7]>=z[:,3]*z[:,5]*(1.-1.e-6)-.01)&
                 (z[:,7]<=z[:,2]*z[:,5]*(1.+1.e-6)+.01))
        for day in range(END-7*DAY,END,DAY):
            when = np.arange(day-HOUR,day+DAY,HOUR)
            loc = np.searchsorted(t,when).clip(max=len(t)-1)
            known = (t[loc]==when)&valid[loc]
            vol = z[loc,5]
            cap = np.where(known[1:]&known[:-1],.0001*np.minimum(vol[1:],vol[:-1]),0.)
            match = z[loc[1:],7].sum() if known[1:].all() else np.nan
            record = dict(symbol=r['symbol'],time=day,complete=int(known.sum()),amount=match)
            record.update({'q'+str(h):v for h,v in enumerate(cap)})
            current = z[loc[1:]]
            vwap = np.divide(current[:,7],current[:,5],out=np.zeros(24),where=current[:,5]>0.)
            for tag,values in [('px',vwap),('high',current[:,2]),('low',current[:,3])]:
                record.update({tag+str(h):v for h,v in enumerate(values)})
            tape.append(record)
    panel = pd.DataFrame(tape)
    daily = pd.read_csv(ROOT/'cache/round7/perp.csv',na_filter=False,usecols=['symbol','time','quote'])
    combined = panel.merge(daily,on=['symbol','time'],how='inner',validate='one_to_one')
    good = np.isclose(combined['amount'],combined.quote,rtol=1.e-4,atol=1.e-7)
    out = combined[good].drop(columns=['quote','amount']).reset_index(drop=True)
    if check:
        pd.testing.assert_frame_equal(out,pd.read_csv(TARGET,na_filter=False,float_precision='round_trip'))
    else:
        out.to_csv(TARGET,index=False,compression=dict(method='gzip',mtime=0))
    print('full wind-down days',len(out),'symbols',out.symbol.nunique(),'partial or conflicts',int((~good).sum()))


if __name__ == '__main__':
    main('--check' in sys.argv)
