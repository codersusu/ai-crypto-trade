"""Audit the entire impacted day for all involved names, not just the flagged hour."""
from new9 import HOME, LAB, read, store, DAY, HOUR, jobs, OUT
from sessions import getday
from collect import fetch,FAPI,urlencode,sha
import json
import numpy as np
import pandas as pd
import sys


def one(item):
    s,d=item
    meta,tf=getday('perp',s,d,'markPriceKlines','1m')
    sources=[dict(url=meta['url'],sha256=meta['sha256'])]
    if not len(tf):
        # The directory has no daily ZIP for some Unicode symbols.
        a=pd.Timestamp(d).value//10**6
        uri=FAPI+'markPriceKlines?'+urlencode(dict(symbol=s+'USDT',interval='1m',startTime=a,endTime=a+DAY-1,limit=1500))
        data=fetch('r9_minutes/'+s+'_'+d+'.json',uri)
        bars=json.loads(data)
        assert len(bars)==1440
        tf=np.asarray([u[:11] for u in bars],dtype='d')
        sources.append(dict(url=uri,sha256=sha(data)))
    trace=[]
    if len(tf):
        t=tf[:,0].astype('i8')
        assert (np.diff(t)>0.).all() and (t%60000==0).all()
        assert (t//DAY==pd.Timestamp(d).value//10**6//DAY).all()
        for h in range(24):
            hour=tf[t%DAY//HOUR==h]
            if not len(hour):
                continue
            assert np.all(hour[:,3]>0) and np.all(hour[:,3]<=hour[:,2])
            trace.append(dict(symbol=s,date=d,hour=h,n=len(hour),low=hour[:,3].min(),high=hour[:,2].max()))
    return [(sources,trace)]


def main(check):
    flags=read(HOME/'flag_review.csv')
    held=read(LAB/'cache/round9/held.csv')
    d=held[held.date.isin(flags.date)]
    items=sorted(set(zip(d.symbol.str[2:].str.rstrip('@'),d.date)))
    print('checking',len(items),'contract-days')
    raw=jobs(items,one,workers=3)
    assert len(raw)==len(items)
    src=pd.DataFrame([s for group,j in raw for s in group]).sort_values('url')
    data=pd.DataFrame([q for s,j in raw for q in j]).sort_values(['symbol','date','hour'])
    assert not data.duplicated(['symbol','date','hour']).any()
    print('hours found',len(data),'full',int(data.n.eq(60).sum()),'expected',24*len(items))
    assert data.n.eq(60).all() and len(data)==len(items)*24
    src['sha256']=src.sha256.replace('',np.nan)
    store(src,HOME/'envelope_sources.csv',check)
    store(data,OUT/'envelope.csv.gz',check)


if __name__=='__main__':
    main('--check' in sys.argv)
