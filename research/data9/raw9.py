"""Independently verify sessions on which the hourly and minute archives disagree."""
from new9 import HOME, OUT, HOUR, DAY, read, store
from raw_check import one
from sessions import info
import pandas as pd
import numpy as np
import sys


def main(check):
    daily=read(HOME.parents[1]/'cache/round7/perp.csv').set_index(['symbol','time'])
    needs=read(HOME/'pair_audit.csv')
    audit=[];sources=[];fills=[]
    for row in needs[~needs.verified].itertuples():
        s,d=row.symbol,row.date
        src,v=one((d,s),minute_profile={})[0]
        assert v and not v['unordered']
        sources.append(dict(url=src['url'],sha256=src['sha256']))
        _,r,bars=info(('perp',s,d,'klines'))[0]
        base=daily.loc[s,v['time']]
        def eq(b):
            return all(np.isclose(v[k],b[k],rtol=1.e-6,atol=1.e-6) for k in ('quote','taker','trades'))
        def good(step):
            return eq({k:r[k+'_'+step] for k in ('quote','taker','trades')})
        early=sum(b['hour']<3 for b in bars)
        assert np.isclose(v['o'],base.o,rtol=1.e-6)
        accept=(not v['errors']) or (early==3 and (good('1h') or good('1m')))
        a=dict(symbol=s,date=d,raw_count=v['n'],holes=v['errors'],day=eq(base),hour=good('1h'),
               minute=good('1m'),early=early,accepted=accept,
               day_quote=base.quote,raw_quote=v['quote'],day_taker=base.taker,raw_taker=v['taker'])
        print(a,flush=True)
        audit.append(a)
        if accept:
            fills.append(dict(symbol=s,time=v['time'],slots=7,
                    **{k:v[k] for k in ('v0','v1','v2','px1','px2')}))
    for f,where in [(sources,HOME/'raw_sources.csv'),(audit,HOME/'raw_audit.csv'),
                    (fills,OUT/'additional.csv.gz')]:
        store(pd.DataFrame(f),where,check)


if __name__=='__main__':
    main('--check' in sys.argv)
