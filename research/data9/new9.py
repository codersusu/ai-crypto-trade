"""Supplement COIN futures missing from the round 8 registry.

Uses Binance public history, never account credentials. Compact evidence only.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
HOME = Path(__file__).resolve().parent
LAB = HOME.parents[1]
OUT = HOME/'inputs'
OUT.mkdir(exist_ok=True,parents=True)
sys.path.insert(0,str(LAB/'research/data7'))
from collect import FIRST,END,DAY,HOUR,jobs,load,write,apipages,IN
from histories import data

K = ['symbol','time']
COLUMNS = 'symbol time o h l c quote taker volume trades'.split()


def read(path,**kw):
    return pd.read_csv(path,keep_default_na=False,na_values=[''],float_precision='round_trip',**kw)


def store(frame,target,check):
    frame=frame.reset_index(drop=True)
    if check:
        pd.testing.assert_frame_equal(frame,read(target),check_dtype=False)
    else:
        frame.to_csv(target,index=False,compression={'method':'gzip','mtime':0} if str(target).endswith('.gz') else None)


def intraday(item):
    sym,start,field=item
    allrows,records=[],[]
    for src,obs in apipages('round9','perp',sym,field,'1h',start,END):
        records.append(dict(url=src['url'],sha256=src['sha256']))
        allrows.extend([(sym,int(z[0]),*[float(z[k]) for k in (1,2,3,4,7,10,5,8)],int(z[6])) for z in obs])
    return [(field,sym,records,allrows)]


def collect(check):
    spec=read(IN/'rules.csv')
    old=read(LAB/'inputs/data/contracts.csv')
    symbols=sorted(set(spec[(spec.side=='perp')&(spec.kind=='COIN')].symbol)-set(old.symbol))
    assert len(symbols)==9
    parts={}
    logs=[]
    print('add',symbols,flush=True)
    for field in ('klines','markPriceKlines','fundingRate'):
        prior=read(IN/('unicode_perp_'+field+'.csv.gz'))
        tasks=[('perp',x,field) for x in symbols if x not in set(prior.symbol)]
        got=jobs(tasks,data,workers=3)
        assert len(got)==len(tasks)
        v=[]
        for _,src,obs in got:
            logs.extend(dict(url=r['url'],sha256=r['sha256']) for r in src)
            v+=obs
        z=pd.concat([prior,pd.DataFrame(v,columns=prior.columns)],ignore_index=True)
        assert set(z.symbol)==set(symbols) and not z.duplicated(K).any() and z.time.max()<END
        parts[field]=z.sort_values(K)
    base=parts['klines'].query('quote>0').copy()
    mark=parts['markPriceKlines']
    f=parts['fundingRate'].copy()
    assert (f.time%HOUR<60000).all() and (abs(f.rate)<=.10).all()
    f['time']=f.time//HOUR*HOUR
    assert not f.duplicated(K).any()
    assert (base.time%DAY==0).all() and (base.o>0.).all() and (base.c>0.).all()
    assert (base.l<=base[['o','c']].min(1)).all() and (base.h>=base[['o','c']].max(1)).all()
    assert (base.taker>=0.).all() and (base.taker<=base.quote).all()
    assert ((base.quote/base.volume).between(base.l*.99999,base.h*1.00001)).all()
    base=base.merge(mark[K+['o','h','l','c']].rename(columns=dict(o='opening',h='hi',l='lo',c='closing')),
                    on=K,how='left',validate='one_to_one')
    assert (base.lo>0.).all() and (base.lo<=base[['opening','closing']].min(1)).all() and (base.hi>=base[['opening','closing']].max(1)).all()
    print('days',len(base),'funding',len(f),'empty marks',f.mark.isna().sum(),flush=True)
    req=[(sym,int(start),tag) for sym,start in base.groupby('symbol').time.min().items()
         for tag in ('klines','markPriceKlines')]
    fetched=jobs(req,intraday,workers=4)
    assert len(fetched)==len(req)
    arrays={'klines':[],'markPriceKlines':[]}
    for kind,sym,files,values in fetched:
        logs+=files
        arrays[kind]+=values
    bars,marks=[pd.DataFrame(v,columns=COLUMNS+['end']).sort_values(K).reset_index(drop=True)
                for v in arrays.values()]
    for z in (bars,marks):
        assert not z.duplicated(K).any() and (z.time%HOUR==0).all() and (z.time<END).all()
        assert (z.o>0.).all() and (z.l>0.).all() and (z.l<=z[['o','c']].min(1)).all() and (z.h>=z[['o','c']].max(1)).all()
        z['day']=z.time//DAY*DAY
        z['hr']=(z.time-z.day)//HOUR
        z['complete']=z.end-z.time==HOUR-1
    assert (bars.taker>=0.).all() and (bars.taker<=bars.quote+.0001).all()
    assert (bars.quote>=bars.volume*bars.l*.99999-.01).all() and (bars.quote<=bars.volume*bars.h*1.00001+.01).all()
    g=bars.groupby(['symbol','day']).agg(n=('time','size'),o=('o','first'),h=('h','max'),l=('l','min'),c=('c','last'),
           quote=('quote','sum'),taker=('taker','sum'),volume=('volume','sum'),trades=('trades','sum'),
           complete=('complete','sum')).reset_index().rename(columns={'day':'time'})
    g=g.merge(base,on=K,how='right',suffixes=['_hour',''],validate='one_to_one')
    for k in ('o','h','l','c','quote','taker','volume','trades'):
        g['match_'+k]=np.isclose(g[k+'_hour'],g[k],rtol=1.e-4,atol=1.e-6)
    g['ok']=g.filter(regex='^match_').all(axis=1)
    print('hours',len(bars),len(marks),'differences',int((~g.ok).sum()),'partial',int((g.complete!=24).sum()),flush=True)
    print(g[~g.ok][K+['quote','quote_hour','taker','taker_hour']].head().to_string(index=False),flush=True)
    f=f.merge(marks[K+['o','l','h']],on=K,how='left',validate='one_to_one')
    f['day']=f.time//DAY*DAY
    f=f.merge(base[K].rename(columns={'time':'day'}),on=['symbol','day'],how='inner',validate='many_to_one')
    f['estimate']=(~(f.mark>0)).astype(int)
    f['mark']=f.mark.where(f.mark>0,f.o)
    assert (f.mark>0).all()
    diag=[]
    for sym,x in g.groupby('symbol'):
        y=f[f.symbol==sym]
        diag.append(dict(symbol=sym,first=pd.Timestamp(x.time.min(),unit='ms').date().isoformat(),
                 last=pd.Timestamp(x.time.max(),unit='ms').date().isoformat(),days=len(x),
                 full=int((x.complete==24).sum()),diff=int((~x.ok).sum()),payments=len(y),
                 proxy=int(y.estimate.sum()),missing_bounds=int(y.o.isna().sum()),
                 outside=int(((y.mark<y.l*.999)|(y.mark>y.h*1.001)).sum())))
    records=pd.DataFrame(logs).sort_values('url')
    assert records.url.is_unique
    for z,filename in [(records,HOME/'new_sources.csv'),(pd.DataFrame(diag),HOME/'new_audit.csv'),
                       (base,OUT/'new_days.csv.gz'),(f[K+['rate','mark','estimate']],OUT/'new_funding.csv.gz'),
                       (bars[COLUMNS+['complete']],OUT/'new_hours.csv.gz'),
                       (marks[K+['l','h','complete']],OUT/'new_bounds.csv.gz')]:
        store(z,filename,check)
    print(pd.DataFrame(diag).to_string(index=False),flush=True)


if __name__=='__main__':
    collect('--check' in sys.argv)
