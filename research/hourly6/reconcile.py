"""Rebuild positions and all three order-time funding balances from simulated fills."""
import pandas as pd
import numpy as np

def verify(m,stats,y,j,tape,vol0,px0,modes):
    prevcap,part,lag,mult=modes[stats['mode']]
    assert not stats['ruin'],'Inspect any stress stop manually'
    capital=stats['cap']
    a=j[j.kind==1].copy()
    assert a.budget.isin([1.,2.]).all() and (a.time-a.signal==pd.Timedelta(days=lag)).all()
    symbols={s:i for i,s in enumerate(m.symbol)}
    i=m.idx.get_indexer(a.time);k=a.symbol.map(symbols).to_numpy()
    hour=a.budget.to_numpy(dtype=int)
    u=2*(hour-1)
    if stats['mode']=='earliest':
        np.testing.assert_array_equal(np.where(hour==1,px0[i,k],tape[0,i,k]),a.price)
        available=np.where(hour==1,vol0[i,k],tape[1,i,k])
    else:
        np.testing.assert_array_equal(tape[u,i,k],a.price)
        available=tape[u+1,i,k]
    if prevcap:available=np.minimum(available,np.where(hour==1,vol0[i,k],tape[1,i,k]))
    assert (available>0).all()
    used=abs(a.units.to_numpy())/available
    assert used.max()<=part+1.e-10
    assert not a.duplicated(['time','symbol','budget']).any()
    assert ((a.position*a.units<=1e-10)==(a.budget==1)).all()
    assert ((a.units.abs()*a.price>=np.maximum(5.,m.rules[k,0])-1.e-7)|((hour==1)&(k>=m.s))).all()
    o=m.buf[0,i,k]
    vwap_bps=(a.units*(a.price-o)).sum()/(abs(a.units)*o).sum()*1e4
    syms=sorted(j.symbol.unique());ix=np.array([symbols[t] for t in syms])
    first=m.idx.get_loc(y.index[0]);last=first+len(y)
    def data(arr):return arr[first:last][:,ix]
    def px(x):return data(m.buf[x])
    def previous(x):return np.vstack([np.zeros((1,x.shape[1])),x[:-1]])
    def panel(x):
        return x.groupby([j.time,j.symbol]).sum().unstack().reindex(index=y.index,columns=syms).fillna(0.).values
    def totals(x):return x.groupby(j.time).sum().reindex(y.index,fill_value=0.).to_numpy()
    def clean(q):
        q[abs(q)<m.rules[ix,1][None,:]*.0001]=0.
        return q
    def debit(select):return totals((j.units*j.price+j.cost).where(select,0.))
    forced=j.kind==2;reduce=(j.kind==1)&(j.budget==1)
    end=clean(panel(j.units).cumsum(axis=0))
    early=previous(end)*(px(0)>0)
    middle=clean(early+panel(j.units.where(reduce,0.)))
    assert np.all(abs(middle)<=abs(early)+1.e-6)
    assert np.all(abs(middle)<=abs(end)+1.e-6)
    factor=.5 if stats['mode']=='halfFund' else 1.
    def hourfee(h):
        v=np.zeros(early.shape)
        v[:,ix>=m.s]=m.hourly[h-1][first:last][:,ix[ix>=m.s]-m.s]
        return v
    h1=hourfee(1);h2=hourfee(2)
    if stats['mode']=='earliest':
        h1,h2=0.,h1
    firstpay=-early*(px(5)+h1)*factor
    midpay=-middle*h2*factor
    tailpay=-end*(px(6)-h1-h2)*factor
    funding=firstpay+midpay+tailpay
    np.testing.assert_allclose(funding.sum(1),y.funding,atol=1.e-6,rtol=1.e-10)
    flow=totals(j.price*j.units+j.cost)
    cash=capital+np.cumsum(funding.sum(1)-flow)
    earlycash=np.r_[capital,cash[:-1]]-debit(forced)+firstpay.sum(1)
    midcash=earlycash-debit(reduce)+midpay.sum(1)
    nav=cash+(end*px(1)).sum(axis=1)
    np.testing.assert_allclose(nav,y.nav,atol=1.e-6,rtol=1.e-10)
    def slack(q,balance):
        bad=q*np.where(q>0,px(3),px(4))
        v=bad[:,ix>=m.s]
        return balance+(v-.05*abs(v)).sum(axis=1)
    prior=np.r_[capital,y.nav.values[:-1]]
    s0=slack(early,earlycash)/prior
    s1=slack(middle,midcash)/prior
    s2=slack(end,cash)/prior
    edge=np.minimum(np.minimum(s0,s1),s2)
    # Numerical comparison only, not a financial attribution on the unmodified path.
    reassign=(funding+(early*px(5)+end*px(6))*factor).sum(axis=1)
    z=dict(error=abs(nav-y.nav).max(),weighted_bps=vwap_bps,peak_part=used.max(),peak_util=used.max()/part,
        moved_fund=reassign.sum(),move_days=(abs(reassign)>1.e-8).sum(),min_slack=edge.min(),breach_days=(edge<=0).sum(),
        over_1x_days=((y.spot+y.perp_long+y.perp_short)>y.nav).sum(),spot_fills=(k<m.s).sum(),perp_fills=(k>=m.s).sum(),
        worst_slack_day=y.index[edge.argmin()].date(),pre_margin=s0.min(),mid_margin=s1.min(),end_margin=s2.min())
    return z
def reconcile(m,tab,outputs,tape,vol0,px0,modes,here):
    rows=[];curves=[];selected=[]
    for stats,y,j in outputs:
        keys={k:stats[k] for k in ['name','mode','cap']}
        z=verify(m,stats,y,j,tape,vol0,px0,modes)
        rows.append(dict(**keys,**z))
        curves.append(y[['nav','fee','funding','adverse']].assign(**keys))
        if stats['cap']==100 and stats['mode']=='prior1':
            j.loc[j.kind!=1,'budget']=0
            selected.append(j.rename(columns={'budget':'hour_utc'}).assign(**keys))
    audit=pd.DataFrame(rows)
    audit.to_csv(here/'audit.csv',index=False)
    dest=here/'results';dest.mkdir(exist_ok=True)
    for name,obj in [('nav',curves),('examples',selected)]:
        pd.concat(obj).to_csv(dest/(name+'.csv.gz'),index=name=='nav',compression={'method':'gzip','mtime':0})
    print('cashflow verification',len(audit),'cases; worst discrepancy',audit.error.max(),
          'worst simultaneous daily slack',audit.min_slack.min(),'zero-volume attempts',tab.zero.sum(),flush=True)
