"""Cross-check flagged direct funding prices and absent trading sessions independently."""
from new9 import HOME, LAB, read, store, DAY, HOUR
from collect import apipages,jobs
from sessions import getday
import numpy as np
import pandas as pd
import sys
ROOT=LAB/'results/round9'


def price(request):
    s=request.symbol
    time=pd.Timestamp(request.date).value//10**6+int(request.hour)*HOUR
    source,f=list(apipages('r9_edges','perp',s,'fundingRate','1h',time,time+HOUR))[0]
    assert len(f)==1
    v=f[0]
    assert np.isclose(float(v['markPrice']),request.mark,rtol=1.e-9) and np.isclose(float(v['fundingRate']),request.rate,rtol=1.e-9)
    assert time<=v['fundingTime']<time+60000
    stamps=[(time-HOUR)//DAY*DAY,time//DAY*DAY]
    data=[];sources=[source]
    for day in sorted(set(stamps)):
        d=pd.Timestamp(day,unit='ms').strftime('%Y-%m-%d')
        a,z=getday('perp',s,d,'markPriceKlines','1m')
        assert len(z)
        sources.append(a);data.append(z)
    m=np.concatenate(data)
    prev=m[m[:,0]==time-60000]
    now=m[m[:,0]==time]
    assert len(prev)==len(now)==1
    span=m[(m[:,0]>=time)&(m[:,0]<time+HOUR)]
    assert len(span)>0 and np.all(np.diff(span[:,0])>0)
    y=dict(minutes=len(span),hour_low=span[:,3].min(),hour_high=span[:,2].max(),symbol=s,date=request.date,hour=request.hour,mark=request.mark,rate=request.rate,
           start_difference_ms=v['fundingTime']-time,prev=prev[0,4],open=now[0,1],minute_low=now[0,3],
           minute_high=now[0,2],minute_agrees=bool(now[0,3]<=request.mark<=now[0,2]))
    return [(sources,y)]


def session(request):
    x,d=request
    a,z=getday('perp',x,d,'klines','1h')
    trades=0 if not len(z) else z[:,8].sum()
    return [([a],dict(symbol=x,date=d,hours=len(z),trades=trades))]


def main(check):
    flags=read(ROOT/'settlement_flags.csv')
    needs=read(ROOT/'open_absences.csv.gz')
    items=sorted(set(zip(needs.symbol.str[2:].str.rstrip('@'),needs.session)))
    sources=[]
    for group,work,fn in [('flag_review',list(flags.itertuples()),price),('absence_review',items,session)]:
        result=jobs(work,fn,workers=3)
        assert len(result)==len(work)
        records=[]
        for src,row in result:
            sources.extend(dict(url=r['url'],sha256=r['sha256']) for r in src)
            records.append(row)
        table=pd.DataFrame(records).sort_values(['symbol','date'])
        print(group,table.head(8).to_string(index=False),flush=True)
        if group=='absence_review':
            print('active trades',table.trades.sum(),flush=True)
        store(table,HOME/(group+'.csv'),check)
    s=pd.DataFrame(sources).drop_duplicates().sort_values('url')
    s['sha256']=s.sha256.replace('',np.nan)
    store(s,HOME/'edge_sources.csv',check)


if __name__=='__main__':
    main('--check' in sys.argv)
