"""Distinct date windows for the last, as-yet-unpublished funding month.
This checks REST pagination, not a second venue or a second pricing provider.
"""
from edges import *
START=1796083200000
def readday(item):
    x,ts,end=item
    q=list(apipages('late_rates','perp',x,'fundingRate','1h',ts,end))
    assert len(q)==1
    s,a=q[0]
    assert len(a)<1000
    data=[]
    for r in a:
        assert r['symbol']==x+'USDT' and ts<=int(r['fundingTime'])<end
        data.append(dict(symbol=x,stamp=int(r['fundingTime']),rate=float(r['fundingRate']),
               mark=float(r.get('markPrice') or 'nan'),kind=r.get('rateType','unknown')))
    return [(s,data)]
def download():
    x=pd.read_csv(LAB/'cache/round7/perp.csv',na_filter=False,usecols=['time','symbol','restored'])
    names=x[(x.time>=START)&(x.restored==0)].symbol.unique()
    items=[(s,START,END) for s in names]+[('JUP',1706659200000,1706659200000+DAY*2)]
    entries=jobs(items,readday,workers=3)
    assert len(entries)==len(items)
    write(HERE/'tail_rate_sources.csv',sorted([m for m,x in entries],key=lambda t:t['url']))
    d=pd.DataFrame([r for m,a in entries for r in a]).sort_values(['symbol','stamp'])
    store(d,'tail_rates')
    print('last month',len(names),'symbols',len(d),'records',flush=True)
def report():
    x=read7('tail_rates')
    x['time']=x.stamp//HOUR*HOUR
    assert (x.stamp-x.time<60000).all() and not x.duplicated(['symbol','time']).any()
    f=pd.read_csv(LAB/'cache/round7/fund.csv',na_filter=False)
    z=f[(f.time>=START)&(f.restored==0)]
    candidate=x[x.time>=START]
    check=z.merge(candidate,on=['symbol','time'],how='outer',indicator=True,validate='one_to_one',suffixes=['','_new'])
    check['missing']=check._merge!='both'
    check['rate_error']=(check.rate-check.rate_new).abs()>1.e-10
    check['price_error']=~np.isclose(check.mark,check.mark_new,rtol=1.e-10,atol=1.e-10)
    check['large']=check.rate.abs()>.005
    check['day']=pd.to_datetime(check.time//DAY,unit='D')
    result=LAB/'results/round7'
    fields=['symbol','time','rate','rate_new','mark','mark_new','missing']
    check[check.missing|check.rate_error|check.price_error][fields].to_csv(result/'tail_rate_exceptions.csv',index=False)
    q=check.groupby(['day','kind'],dropna=False).agg(symbols=('symbol','nunique'),records=('symbol','size'),
       missing=('missing','sum'),rate_error=('rate_error','sum'),price_error=('price_error','sum'),large=('large','sum'))
    q.to_csv(result/'tail_rates.csv')
    print(q.sum().to_dict(),flush=True)
    daily=pd.read_csv(IN/'rules.csv',na_filter=False).query('side=="perp"').copy()
    daily.onboard=pd.to_numeric(daily.onboard,errors='raise').astype('int64')
    jup=daily[daily.symbol=='JUP'].iloc[0].onboard
    fresh=x[x.symbol=='JUP'].time.min()
    assert fresh==f.loc[f.symbol=='JUP','time'].min() and jup<fresh and jup//DAY+1==fresh//DAY
    print('JUP listing',pd.Timestamp(jup,unit='ms'),'first event',pd.Timestamp(fresh,unit='ms'))
    g=f[f.estimate==2].merge(daily[['symbol','onboard']],on='symbol',validate='many_to_one')
    assert len(g)==(f.estimate==2).sum()
    print('day proxies',len(g),'on listing day',(g.time//DAY==g.onboard//DAY).sum(),'before listing',(g.time<g.onboard).sum())
    g['hours_since_listing']=(g.time-g.onboard)/HOUR
    g['listed']=pd.to_datetime(g.onboard,unit='ms')
    g['settled']=pd.to_datetime(g.time,unit='ms')
    g[['symbol','listed','settled','hours_since_listing']].to_csv(result/'proxy_timing.csv',index=False)
if __name__=='__main__':
    if 'collect' in sys.argv:download()
    else:report()
