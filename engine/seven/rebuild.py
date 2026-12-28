"""Independent arithmetic checks of eligibility, the two order-flow books and the allocation calendar.
The checks run after model lock. Nothing from this program is fed to any account.
"""
from suite import *
from scipy.stats import rankdata
def panels(m):
    # Reopen source rows independently, with symbols in the original rule directories.
    specs=csv(ROOT7/'inputs/data/contracts.csv').sort_values('symbol')
    spot=csv(ROOT7/'inputs/spot/bn_symbols.csv').query("pool=='include'").sort_values('symbol')
    assert list('s.'+spot.symbol)+list('p.'+specs.symbol)==m.symbol
    def load(side,ids):
        d=csv(CACHE/(side+'.csv'),usecols=['symbol','time','c','quote','taker','restored']).query('restored==0')
        y=d.set_index(['time','symbol'])[['c','quote','taker']].unstack()
        t=m.idx.asi8//1000000
        return [y[k].reindex(index=t,columns=ids).to_numpy() for k in ('c','quote','taker')]
    p,q,buy=load('perp',specs.symbol)
    s,v,taker=load('spot',spot.symbol)
    f=csv(CACHE/'fund.csv',usecols=['symbol','time','rate','restored']).query('restored==0')
    stamp=pd.to_datetime(f.time//DAY,unit='D')
    count=np.zeros_like(p,dtype=int)
    np.add.at(count,(m.idx.get_indexer(stamp),pd.Index(specs.symbol).get_indexer(f.symbol)),1)
    names=pd.Index(spot.symbol)
    units=[];links=[]
    for token in specs.symbol:
        multiple=token not in names and token.startswith('1000') and token[4:] in names
        links.append(names.get_loc(token[4:] if multiple else token) if multiple or token in names else -1)
        units.append(1000 if multiple else 1)
    assert sum(v==1000 for v in units)==6
    return specs,p,q,buy,s,v,taker,count,np.array(links),np.array(units)
def scaled_rank(x):
    keep=np.isfinite(x)
    res=np.full(len(x),np.nan)
    if keep.any():
        r=rankdata(x[keep])
        res[keep]=(2*r-1-len(r))/len(r)
    return res
def recent_liquid(d,c,q,median_min,last_min):
    # All eligibility windows physically end at this day. No values are backfilled.
    enough=np.isfinite(c[d-89:d+1]).all(axis=0)&(q[d]>=last_min)
    where=np.flatnonzero(enough)
    med=np.median(q[d-29:d+1,where],axis=0)
    order=np.argsort(-med,kind='stable')
    return where[order[med[order]>=median_min]]
def manual(m,r,plans):
    specs,p,q,t,s,v,b,count,link,unit=panels(m)
    minorder=specs.minimum.to_numpy();step=specs.step.to_numpy()
    keys=('core','flow')
    engine_targets={}
    for k in keys:
        i,w=plans[k]
        a=np.zeros_like(p)
        d,j=np.nonzero(w)
        np.add.at(a,(d,i[d,j]-m.s),w[d,j])
        engine_targets[k]=a
    signed={k:np.zeros_like(p) for k in keys}
    ordinal=np.full_like(p,np.nan)
    out=[];ref=r.indicators
    btc=m.sc.columns.get_loc('BTC')
    def imbalance(buy,quote,d,names):
        a=buy[d-13:d+1,names]
        total=quote[d-13:d+1,names].sum(axis=0)
        # Compute twice the taker share less one, separately from the simulator.
        return 2.*a.sum(axis=0)/np.where(total>0.,total,np.nan)-1.
    first=m.idx.get_loc('2020-12-28')
    for day in range(first-6,len(m.idx)):
        pool=recent_liquid(day,p,q,5e6,1250000)
        eligible=pool[(count[day-6:day+1,pool]>0).all(axis=0)][:36]
        ids=eligible[(minorder[eligible]<=12.)&(p[day,eligible]*step[eligible]<=12.)]
        stocks=recent_liquid(day,s,v,2.e6,500000)[:40]
        breadth=np.count_nonzero(s[day,stocks]>s[day-49:day+1,stocks].mean(axis=0))/max(1,len(stocks))
        up=s[day,btc]>s[day-99:day+1,btc].mean()
        flow=imbalance(t,q,day,ids)
        secondary=imbalance(b,v,day,link[ids])
        basis=p[day,ids]/(unit[ids]*s[day,link[ids]])-1.
        ok=(link[ids]>=0)&(np.abs(basis)<=.10)
        secondary[~ok]=np.nan;basis[~ok]=np.nan
        ordinal[day,ids]=scaled_rank(flow)
        combined=(ordinal[day,ids]+.35*np.nan_to_num(scaled_rank(secondary))-.2*np.nan_to_num(scaled_rank(basis)))
        ret=p[day-20:day+1,ids]/p[day-21:day,ids]-1.
        inv=1./np.maximum(.015,np.std(ret,axis=0,ddof=1))
        record=dict(date=m.idx[day],eligible=len(ids),breadth=breadth,standing=int(up))
        for key,x in [('flow',flow),('core',np.round(combined,12))]:
            active=np.flatnonzero(np.isfinite(flow)&np.isfinite(x))
            if len(active)>=10:
                buy=sorted(active,key=lambda i:x[i])[-3:]
                sell=sorted([i for i in active if i not in buy],key=lambda i:flow[i])[:3]
                for selected,cap,sign in [(buy,.22,1.),(sell,.14,-1.)]:
                    val=inv[selected]
                    signed[key][day,ids[selected]]=sign*np.minimum(.4*val/val.sum(),cap)
            if day<first:continue
            expected=np.maximum(0.,signed[key][day-6:day+1].mean(axis=0))
            ranks=np.round(ordinal[day-6:day+1,ids].mean(axis=0),12)
            valid=[i for i in range(len(ids)) if np.isfinite(ranks[i]) and expected[ids[i]]<=1.e-10]
            if np.isfinite(flow).sum()>=10:
                bottom=sorted(valid,key=lambda i:ranks[i])[:6]
                expected[ids[bottom]]=-.06
            actual=engine_targets[key][day]
            record[key+'_gap']=float(abs(actual-expected).sum())
            record[key+'_different']=int(((abs(actual-expected)>1.e-8)).sum())
        if day<first:continue
        row=ref.iloc[day]
        record['eligible_error']=abs(row.eligible-len(ids))
        record['spot_error']=abs(row.spot_count-len(stocks))
        record['breadth_error']=abs(row.breadth-breadth)
        record['btc_error']=int(row.btc100!=up)
        out.append(record)
    d=pd.DataFrame(out)
    d['year']=d.date.dt.year
    return d
def calendar(r,a):
    # Use direct empirical CDFs instead of a time-series rank operator.
    raw=r.indicators
    days=raw.index
    use=days>='2020-12-28'
    indicators=['flow_gap','persistence','dispersion','efficiency','fee_gap','fee_persist','abs_vol','btc_vol','volume_ratio']
    rr={}
    for key in indicators:
        x=raw[key].values
        ranks=np.full(len(x),.5)
        for t in range(179,len(days)):
            q=x[t-179:t+1];n=np.isfinite(q).sum()
            if n>=60 and np.isfinite(x[t]):
                ranks[t]=(np.sum(q<x[t])+.5*(np.sum(q==x[t])+1))/n
        np.testing.assert_allclose(ranks[use],raw['r_'+key].values[use],atol=1.e-12)
        rr[key]=ranks
    b=raw.breadth.values;tr=raw.trend_fraction.values
    bull=raw.btc100.values*1.
    width=rr['dispersion'];direction=abs(tr)
    with np.errstate(invalid='ignore'):
        components=np.column_stack([rr['flow_gap']+width+rr['volume_ratio'],
                rr['efficiency']+direction+2.*abs(b-.5),rr['persistence']+width+rr['efficiency'],
                2.-rr['persistence']+width-rr['efficiency'],rr['fee_gap']+rr['fee_persist']+1.-direction,
                bull+b+1.-rr['abs_vol'],bull+(raw.btc30.values>0.)+1.-b,2.-bull-b+np.maximum(0.,-tr)])/3.
    scores=a.scores.to_numpy();available=a.avail.to_numpy()
    allocations=a.allocate('focus').to_numpy()
    weekly=[]
    for day in np.flatnonzero(use&(days.dayofweek==0)):
        s=components[day-6:day+1].mean(axis=0)
        np.testing.assert_allclose(s,scores[day],atol=1.e-12)
        winners=[k for k in range(1,len(s)) if available[day,k]]
        other=max(winners,key=lambda k:round(s[k],12))
        shift=round(s[other],12)>=.60 and round(s[other]-s[0],12)>=.05
        shock=raw.btc3.iat[day]<-.10 or ((raw.btc_vol.iat[day]>.05 or rr['abs_vol'][day]>.95) and rr['volume_ratio'][day]<.25)
        reserve=.30 if shock else .15 if round(max(s[other],s[0]),12)<.50 else 0.
        weight=np.zeros(9);weight[-1]=reserve
        weight[0]=1.-reserve
        if shift:
            weight[other]=.4*(1.-reserve)
            weight[0]-=weight[other]
        gap=float(abs(allocations[day:day+7]-weight).max())
        weekly.append(dict(signal=days[day],trade=days[day]+pd.Timedelta(days=2),
                choices=len(winners),alternative=SLEEVES[other],chosen=SLEEVES[other] if shift else 'core',
                core_score=s[0],best_score=s[other],cash=reserve,max_difference=gap))
    return pd.DataFrame(weekly)
def integer_rates(m,r,a,p):
    # All rates have at most 8 decimal places. Exact integer totals avoid tie drift.
    assert np.abs(m.fee*1e8-np.rint(m.fee*1e8)).max()<1.e-6
    original=m.fr
    try:
        m.fr=np.rint(m.fr*1.e8)
        q=Research(m)
        b=Allocator(q,use_oi=True)
        s={**q.plans,**b.plans(fixed_table())}
        dates=m.idx>='2020-12-28'
        out=[]
        for field in ('r_fee_gap','r_fee_persist'):
            diff=(r.indicators[field]-q.indicators[field]).abs()[dates]
            out.append(dict(item=field,days=(diff>1.e-9).sum(),max_difference=diff.max()))
        for name in p:
            i,w=net((np.column_stack([p[name][0],s[name][0]]),np.column_stack([p[name][1],-s[name][1]])),1,m.n)
            l1=abs(w).sum(axis=1)[dates]
            out.append(dict(item=name,days=sum(l1>1.e-9),max_difference=l1.max()))
        return pd.DataFrame(out)
    finally:m.fr=original
def main():
    m,r,a,p=setup()
    d=manual(m,r,p)
    x=calendar(r,a)
    h=integer_rates(m,r,a,p)
    export('calendar_check.csv',x)
    export('rate_rounding.csv',h)
    export('signal_check.csv',d.groupby('year').agg(days=('date','size'),eligible=('eligible_error','max'),spot=('spot_error','max'),
        breadth=('breadth_error','max'),btc=('btc_error','max'),core_names=('core_different','sum'),flow_names=('flow_different','sum'),
        max_core_error=('core_gap','max'),max_flow_error=('flow_gap','max')).reset_index())
    print('manual reconstruction',len(d),'days',len(x),'weeks max weight error',x.max_difference.max(),flush=True)
    print(d.filter(regex='error|gap|different').max().to_string(),flush=True)
    print(h[h.days>0].to_string(index=False),flush=True)
    assert not (d.filter(regex='error|gap|different')>1.e-8).any().any()
    assert x.max_difference.max()<1.e-10
    assert h.iloc[2:].days.sum()==0
if __name__=='__main__':main()
