"""Count distinct, rather than repeatedly simulated, price and funding discrepancies."""
from coverage10 import *
from ledger8 import prepare


def main():
    m=Market()
    prepare(m)
    held=np.union1d(np.load(CACHE/'held.npy'),np.load(CACHE/'months.npy'))
    keys,lo,hi=marks(m)
    ids=keys
    # Additional minute evidence only widens collateral boundaries.
    extra=csv(IN/'envelope.csv.gz')
    t=m.idx.get_indexer(pd.to_datetime(extra.date))
    j=m.fc.columns.get_indexer(extra.symbol)+m.s
    j2=m.fc.columns.get_indexer(extra.symbol+'@')+m.s
    bad=(j<m.s)|(m.buf[0,t,j]<=0.)
    j[bad]=j2[bad]
    assert (t>=0).all() and (j>=m.s).all() and (m.buf[0,t,j]>0).all()
    ix=np.searchsorted(ids,t*m.n+j)
    assert np.array_equal(ids[ix],t*m.n+j)
    h=extra.hour.to_numpy()
    a,b=lo[ix,h],hi[ix,h]
    assert len(extra)==936 and (extra.n==60).all()
    lo[ix,h]=np.minimum(extra.low,a)
    hi[ix,h]=np.maximum(extra.high,b)
    diff=(lo[ix,h]<a)|(hi[ix,h]>b)
    large=(lo[ix,h]<a*.999)|(hi[ix,h]>b*1.001)
    print('added minutes',len(extra),'wider',int(diff.sum()),'over10bp',int(large.sum()))
    assert not diff.any(), 'Widen the bounds before running the account audit'
    ix=np.searchsorted(keys,held)
    assert np.array_equal(keys[ix],held)
    t,j=np.divmod(held,m.n)
    lo,hi=lo[ix],hi[ix]
    dlow,dhigh=m.buf[3,t,j],m.buf[4,t,j]
    assert (dlow>0.).all() and (dhigh>=dlow).all()
    # Days on which the separate daily archive is more adverse by over 10bp.
    low=lo.min(1)
    high=hi.max(1)
    bad=(dlow<low*.999)|(dhigh>high*1.001)
    rows=listing(m,held).assign(day_low=dlow,min_hour=low,day_high=dhigh,max_hour=high)
    put('bounds_differences.csv',rows[bad])
    start=m.boundary[held]
    size=m.boundary[held+1]-start
    cell=np.repeat(np.arange(len(held)),size)
    src=m.event_map[start[cell]+np.arange(len(cell))-(np.cumsum(size)-size)[cell]]
    u=m.hours[src].astype(int)
    a=lo[cell,u]
    b=hi[cell,u]
    p=m.settle[src]
    # A settlement can differ from the subsequently published mark OHLC.
    # Prior-period audit results are linked only when the exact key matches.
    out=(p>b*1.001)|(p<a*.999)
    flagged=pd.DataFrame(dict(symbol=m.fc.columns[j[cell]-m.s],date=m.idx[t[cell]].strftime('%Y-%m-%d'),
        hour=u,price=p,hour_low=a,hour_high=b,rate=m.fee[src],proxy=m.est[src]))
    prior=csv(NINE.parent/'flag_review.csv')
    merged=flagged[out].merge(prior[['symbol','date','hour','minute_low','minute_high','minute_agrees']],
                               how='left',on=['symbol','date','hour'],validate='one_to_one')
    minute=csv(IN/'envelope.csv.gz')
    for i,r in merged[merged.minute_low.isna()].iterrows():
        a=minute[(minute.symbol==r.symbol)&(minute.date==r.date)&(minute.hour==r.hour)]
        assert len(a)==1
        item=a.iloc[0]
        merged.loc[i,['minute_low','minute_high','minute_agrees']]=[
            item.low,item.high,bool(item.low*.999<=r.price<=item.high*1.001)]
    put('rate_differences.csv',merged)
    stats=dict(minute_hours=len(extra),expanded=int(diff.sum()),potential_positions=len(held),distinct_settlements=len(src),proxy=int((m.est[src]!=0).sum()),
        over10bp=int(out.sum()),direct_outside=int((out&(m.est[src]==0)).sum()),
        daily_outside=int(bad.sum()),minute_checked=int(merged.minute_low.notna().sum()))
    print(stats)
    record('quality.json',stats)


if __name__=='__main__':main()
