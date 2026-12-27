"""Standardize V5 snapshots with python3 prepare.py <crypto2> <crypto4> after fetch.py."""
import sys,hashlib
from pathlib import Path
import pandas as pd
import numpy as np
HERE=Path(__file__).resolve().parent
IN=HERE/'inputs'
START=pd.Timestamp('2024-06-01',tz='UTC')
END=pd.Timestamp('2026-12-27',tz='UTC')
def load(p):
    return pd.read_csv(p,keep_default_na=False,na_values=[''])
def write(x,path):
    x.to_csv(path,index=False,compression={'method':'gzip','mtime':0,'compresslevel':4} if path.suffix=='.gz' else None)
def run(spot,perp,extra):
    target=IN/'frozen'
    target.mkdir(exist_ok=True,parents=True)
    metadata=[]
    sources=[]
    for src,kind in [(spot,'spot'),(perp,'core'),(extra,'extra')]:
        urls=load(src/('by_sources.csv' if src==spot else 'sources.csv'))
        urls['venue_sample']=kind
        sources.append(urls)
    write(pd.concat(sources,ignore_index=True),target/'sources.csv.gz')
    rules=load(perp/'contracts.csv').sort_values('symbol')
    assert len(rules)==492 and rules['sample'].sum()==240 and not rules.symbol.duplicated().any()
    assert (rules.step.gt(0)&rules.max_market_qty.gt(0)&rules.minimum.gt(0)).all()
    write(rules,target/'perp_rules.csv')
    s=load(spot/'by_symbols.csv').query("pool=='include'").sort_values('symbol')
    assert len(s)==349 and not s.symbol.duplicated().any()
    write(s,target/'spot_rules.csv')
    d=load(spot/'by.csv.gz')
    d=d[(d.date>=str(START.date()))&(d.date<str(END.date()))]
    d=d[['symbol','date','o','h','l','c','quote']].sort_values(['symbol','date'])
    assert set(d.symbol)<=set(s.symbol) and not d.duplicated(['symbol','date']).any()
    write(d,target/'spot.csv.gz')
    for f,k in [('klines','price'),('markPriceKlines','mark'),('fundingRate','fund')]:
        logs=[]
        for src,old in [(perp,True),(extra,False)]:
            if not (src/(f+'.csv.gz')).exists():
                if old:raise FileNotFoundError(f)
                continue
            b=load(src/(f+'.csv.gz'))
            assert set(b.symbol)<=set(rules[rules['sample']==old].symbol)
            b=b[(b.time>=START.value//1000000)&(b.time<END.value//1000000)]
            logs.append(b)
        x=pd.concat(logs,ignore_index=True).sort_values(['symbol','time'])
        assert not x.duplicated(['symbol','time']).any()
        assert ((x.time%(3600000 if k=='fund' else 86400000))==0).all()
        counts=x.groupby('symbol').agg(first=('time','min'),last=('time','max'),days=('time','size'))
        counts['missing_open']=x.groupby('symbol').mark.apply(lambda r:(r.fillna(0)<=0).sum()) if k=='fund' else x.groupby('symbol').o.apply(lambda r:(r.fillna(0)<=0).sum())
        counts['kind']=k
        metadata.append(counts.reset_index())
        write(x,target/(k+'.csv.gz'))
    q=pd.concat(metadata,ignore_index=True)
    q['start']=pd.to_datetime(q['first'],unit='ms')
    q['end']=pd.to_datetime(q['last'],unit='ms')
    print(q.groupby('kind').agg(symbols=('symbol','size'),rows=('days','sum'),missing=('missing_open','sum'),last=('end','max')))
    write(q,HERE/'sample.csv')
    files=sorted(p for p in target.iterdir() if p.is_file())
    (HERE/'inputs.sha256').write_text(''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p.relative_to(HERE))+'\n' for p in files))
if __name__=='__main__':
    run(Path(sys.argv[1])/'spot/data',Path(sys.argv[2])/'inputs/transfer',IN/'extra')
