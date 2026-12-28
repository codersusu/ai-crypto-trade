"""Identify the new day/hour disagreements without reading any portfolios or returns."""
import sys
import pandas as pd
import numpy as np
from new9 import HOME, OUT, HOUR, DAY, read, store
from raw_check import one
from sessions import getday
from collect import apipages


def main(check):
    daily=read(OUT/'new_days.csv.gz')
    h=read(OUT/'new_hours.csv.gz')
    h['day']=h.time//DAY*DAY
    q=h.groupby(['symbol','day']).agg(quote=('quote','sum'),taker=('taker','sum'),
           trades=('trades','sum'),volume=('volume','sum')).reset_index().rename(columns={'day':'time'})
    z=daily.merge(q,on=['symbol','time'],suffixes=['','_h'],validate='one_to_one')
    keys=['quote','taker','trades','volume']
    ix=np.logical_or.reduce([~np.isclose(z[k],z[k+'_h'],rtol=.0001,atol=.000001) for k in keys])
    records=[]
    sources=[]
    for row in z[ix].to_dict('records'):
        s=row['symbol'];d=pd.Timestamp(row['time'],unit='ms').strftime('%Y-%m-%d')
        src,raw=one((d,s),minute_profile={})[0]
        meta,vals=getday('perp',s,d,'klines','1m')
        assert len(vals)==1440 and raw['unordered']==0
        sources.extend(dict(url=p['url'],sha256=p['sha256']) for p in (src,meta))
        mins={'quote':sum(vals[:,7]),'taker':sum(vals[:,10]),'trades':sum(vals[:,8]),'volume':sum(vals[:,5])}
        def match(side):
            return all(np.isclose(raw[k],side[k],rtol=1.e-6,atol=.000001) for k in keys)
        assert all(np.isclose(raw[k],row[k],rtol=1.e-6) for k in ['o','c'])
        record=dict(symbol=s,time=row['time'],date=d,raw_count=raw['trades'],holes=raw['errors'],
                    day=match(row),hour=match({k:row[k+'_h'] for k in keys}),minute=match(mins))
        print(record,flush=True)
        record['confirmed']=record['day'] or record['hour'] or record['minute'] or not raw['errors']
        records.append(dict(**record,**{k:raw[k] for k in keys+['v0','v1','v2','px1','px2']}))
    f=read(OUT/'new_funding.csv.gz')
    h=read(OUT/'new_bounds.csv.gz')
    g=f.merge(h,on=['symbol','time'],validate='one_to_one')
    bad=g[(g.mark<g.l*.999)|(g.mark>g.h*1.001)]
    result=[]
    for r in bad.itertuples():
        s=r.symbol
        args=('perp',s,'markPriceKlines','1h',int(r.time)-HOUR,int(r.time)+HOUR)
        meta,obs=list(apipages('round9_edge',*args))[0]
        prices=np.array([v[:5] for v in obs],dtype=float)
        assert len(prices)==2 and prices[1,0]==r.time
        sources.append(dict(url=meta['url'],sha256=meta['sha256']))
        result.append(dict(symbol=s,time=r.time,mark=r.mark,estimate=r.estimate,
               prev_close=prices[0,4],open=prices[1,1],low=r.l,high=r.h))
    print(result,flush=True)
    for d,tag in [(sources,'conflict_sources'),(records,'trade_review'),(result,'settlement_review')]:
        store(pd.DataFrame(d),HOME/(tag+'.csv'),check)


if __name__=='__main__':
    main('--check' in sys.argv)
