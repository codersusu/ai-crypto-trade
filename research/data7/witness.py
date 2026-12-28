"""When every candle interval omits the same trades, check containment against every minute.
A sequence gap between trade IDs alone is insufficient proof of a missed public execution.
"""
from intraday import *
import os
OUT=LAB/'results/round7'
def proof(pair):
    x,t=pair
    day=pd.Timestamp(t,unit='ms').strftime('%Y-%m-%d')
    minute=CACHE/endpoint(('perp',x,t,'minute'))[0]
    rawfile=CACHE/('data/futures/um/daily/trades/'+x+'USDT/'+x+'USDT-trades-'+day+'.zip')
    if not rawfile.exists() or not minute.exists():return [None]
    k=np.array([v[:11] for v in csvzip(minute.read_bytes())],float)
    start=1440-len(k)
    if start<0 or not len(k) or not np.array_equal(k[:,0],np.arange(t+start*60000,t+DAY,60000)):return [None]
    if start:
        # A partial day is only admissible on a first listing with every subsequent
        # minute present and no earlier raw executions anywhere in the UTC day.
        activity=pd.read_csv(LAB/'cache/round7/perp.csv',na_filter=False,usecols=['symbol','time'])
        if activity.loc[activity.symbol==x,'time'].min()!=t:return [None]
    a=zipfile.ZipFile(rawfile)
    name=a.namelist()[0]
    skip=int(not a.open(name).readline().split(b',')[0].isdigit())
    records=pd.read_csv(a.open(name),header=None,usecols=range(6),skiprows=skip,chunksize=100000)
    n=np.zeros(1440,dtype=int);size=np.zeros(1440);amount=np.zeros(1440);buyers=np.zeros(1440)
    previous=-1;clock=-1
    seq_error=0
    for part in records:
        q,p,u,money,stamp,maker=[part[j].values for j in range(6)]
        assert maker.dtype==np.dtype('bool') and (stamp//DAY==t//DAY).all()
        seq_error+=int(q[0]<=previous)+int(stamp[0]<clock)+int((np.diff(q)<=0).sum())+int((np.diff(stamp)<0).sum())
        previous=q[-1];clock=stamp[-1]
        z=(stamp-t)//60000
        n+=np.bincount(z,minlength=1440)
        size+=np.bincount(z,weights=u,minlength=1440)
        amount+=np.bincount(z,weights=p*u,minlength=1440)
        buyers+=np.bincount(z,weights=(~maker)*p*u,minlength=1440)
    return [assess(pair,k,n,size,amount,buyers,seq_error)]
def assess(pair,k,n,size,amount,buyers,seq_error):
    x,t=pair
    day=pd.Timestamp(t,unit='ms').strftime('%Y-%m-%d')
    start=1440-len(k)
    if start<0 or not len(k) or not np.array_equal(k[:,0],np.arange(t+start*60000,t+DAY,60000)):return None
    assert (n>=0).all() and (amount>=0).all()
    if start:
        if n[:start].any():return None
        n,size,amount,buyers=(v[start:] for v in (n,size,amount,buyers))
    equal=n==k[:,8];superset=n>=k[:,8]
    for v,w in [(amount,k[:,7]),(buyers,k[:,10]),(amount-buyers,k[:,7]-k[:,10]),(size,k[:,5])]:
        tol=np.maximum(1.e-6,np.abs(w)*1.e-7)
        superset&=(v+tol>=w)
        superset&=(~equal)|(abs(v-w)<=tol)
    mismatch=np.flatnonzero(~equal)
    blank=(n>0)&(k[:,8]==0)
    return dict(symbol=x,time=t,day=day,minutes_with_more=int((n>k[:,8]).sum()),minutes_with_less=int((n<k[:,8]).sum()),
          empty_with_fills=int(blank.sum()),additional_fills=int(n.sum()-k[:,8].sum()),
          first=int(mismatch[0])+start if len(mismatch) else -1,last=int(mismatch[-1])+start if len(mismatch) else -1,
          bad_minutes=int((~superset).sum()),bad_sequence=seq_error,raw_count=int(n.sum()),total=float(amount.sum()),buy=float(buyers.sum()),
          supports_fills=bool(superset.all() and seq_error==0 and blank.any()))
def taskset():
    # Include the observed outage and further contradictions in the raw-vs-minute audit.
    d=pd.read_csv(LAB/'cache/round7/perp.csv',na_filter=False,usecols=['symbol','time'])
    fixed=set(map(tuple,d.loc[d.time==1730073600000,['symbol','time']].values))
    if 'first' in sys.argv:return {(x,t) for x,t in fixed if (CACHE/endpoint(('perp',x,t,'minute'))[0]).exists()}
    from edges import read7
    a=pd.concat([read7(k) for k in ['checks','raw_checks']],ignore_index=True)
    b=a[a.side=='perp'].drop_duplicates(['symbol','time','kind'])
    c=b.pivot(index=['symbol','time'],columns='kind',values='quote')
    more=c.raw>c.minute*1.0001
    return fixed|set(c[more].index)
def main():
    keys=taskset()
    path=IN/'minute_witness.csv.gz'
    if path.exists():prior=pd.read_csv(path,na_filter=False,float_precision='round_trip')
    else:prior=None
    wanted=keys if prior is None else keys-set(map(tuple,prior[['symbol','time']].to_numpy()))
    print('minute-contained checks',len(keys),'new',len(wanted),flush=True)
    if wanted:
        records=jobs(wanted,proof,workers=2)
        assert len(records)==len(wanted)
        tab=pd.DataFrame([x for x in records if x is not None])
        if prior is not None:tab=pd.concat([prior,tab],ignore_index=True)
        store(tab.sort_values(['symbol','time']),'minute_witness')
    a=pd.read_csv(path,na_filter=False,float_precision='round_trip')
    if (IN/'extension_witness.csv.gz').exists():
        b=pd.read_csv(IN/'extension_witness.csv.gz',na_filter=False,float_precision='round_trip')
        a=pd.concat([a,b],ignore_index=True).drop_duplicates(['symbol','time'])
        store(a.sort_values(['symbol','time']),'minute_witness')
    print(a.groupby('day').agg(checked=('symbol','size'),extra=('additional_fills','sum'),supported=('supports_fills','sum')).to_string(),flush=True)
if __name__=='__main__':main()
