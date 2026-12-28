"""Did the manager pick the right strategy from *the same portfolio*?
One-week diagnostic forks only. Never join these outcomes into a new strategy.
"""
from suite import *
from scipy.stats import rankdata
def alternatives(r,a,actual):
    alloc=a.allocate('focus')
    reserve=alloc.cash.to_numpy()
    units=(1.-reserve[:,None])
    forks={'core':combine(r,units*mix(0.))}
    for k in (*OTHER,'cash'):
        forks[k]=combine(r,units*mix(.4,k))
    forks['no_reserve']=combine(r,alloc[list(SLEEVES)].values/units)
    width=max(q[0].shape[1] for q in [actual,*forks.values()])
    def pad(z):
        i,w=z
        d=((0,0),(0,width-i.shape[1]))
        return np.pad(i,d,constant_values=-1),np.pad(w,d)
    return alloc,pad(actual),{key:pad(z) for key,z in forks.items()}
def replay(m,r,a,p):
    alloc,untouched,forks=alternatives(r,a,p['focus'])
    work=tuple(q.copy() for q in untouched)
    rows=[]
    for period in SAMPLE:
        first,last=[m.idx.get_loc(t) for t in SPANS[period]]
        for cap in CAPS:
            path=simulate(m,p['focus'],period,cap,mode='array')
            assert np.min(path[:,0])>0.
            for d in range(first,last-5):
                if m.idx[d].dayofweek!=2:continue
                sig=d-2
                t=m.idx[sig]
                start=cap if d==first else path[d-first-1,0]
                held=alloc.loc[t,list(OTHER)]
                chosen=held.idxmax() if held.max()>0. else 'core'
                sel=[k for k in OTHER if a.avail.loc[t,k]]
                assert chosen=='core' or chosen in sel
                actual=path[d-first:d-first+7]
                for candidate in ['core',*sel,'cash','no_reserve']:
                    offset=slice(sig,sig+7)
                    for w,x in zip(work,forks[candidate]):w[offset]=x[offset]
                    # Recompute the entire history up to this fork. No fresh capital or liquidation on entry.
                    v=simulate(m,work,(first,d+6),cap,mode='array')
                    if d>first:assert np.array_equal(v[-8],path[d-first-1])
                    if candidate==chosen or (candidate=='no_reserve' and alloc.loc[t,'cash']==0.):
                        np.testing.assert_allclose(v[-7:],actual,rtol=1.e-10,atol=1.e-7)
                    for w,x in zip(work,untouched):w[offset]=x[offset]
                    q=v[-7:]
                    rows.append(dict(period=period,cap=cap,signal=t,first_trade=m.idx[d],start=start,choice=chosen,
                        market=r.indicators.market.loc[t],reserve=alloc.loc[t,'cash'],candidate=candidate,
                        score=round(a.scores.loc[t,candidate],12) if candidate in SLEEVES else np.nan,
                        finish=q[-1,0],ret=q[-1,0]/start-1.,fees=q[:,4].sum()/start,funding=q[:,5].sum()/start,
                        fills=q[:,6].sum(),skipped=q[:,7].sum(),short=(q[:,3]/start).mean(),
                        gross=(q[:,1:4].sum(axis=1)/start).mean(),ruin=int(q[:,11].sum())))
            print('forks',period,cap,flush=True)
    return pd.DataFrame(rows)
def rank_corr(x,y):
    if len(x)<3 or len(np.unique(x))<2 or len(np.unique(y))<2:return np.nan
    return np.corrcoef(rankdata(x),rankdata(y))[0,1]
def inspect(d):
    rows=[]
    for (period,cap,day),z in d.groupby(['period','cap','signal']):
        b=z.set_index('candidate')
        pick=b.choice.iloc[0];k=b.loc[pick]
        assert b.index.is_unique and b.start.nunique()==b.reserve.nunique()==b.choice.nunique()==1
        other=b.loc[b.index.isin(OTHER)]
        assert len(other)>=1
        core=b.loc['core'];cash=b.loc['cash'];uncapped=b.loc['no_reserve']
        comp=other.ret.mean()
        # The alternative average describes a uniform single choice. It is not a fractional portfolio.
        rows.append(dict(period=period,cap=cap,signal=day,choice=pick,market=k.market,reserve=k.reserve,n=len(other),
           observed=k.ret,stay=core.ret,cash40=cash.ret,one_at_random=comp,score_rank=rank_corr(other.score,other.ret),
           vs_stay=k.ret-core.ret,vs_cash=k.ret-cash.ret,vs_random=k.ret-comp,
           cash_effect=k.ret-uncapped.ret,fee_vs_stay=k.fees-core.fees,fund_vs_stay=k.funding-core.funding,
           short_vs_stay=k.short-core.short,gross_vs_stay=k.gross-core.gross))
    w=pd.DataFrame(rows)
    summary=[]
    for (period,cap),z in w.groupby(['period','cap']):
        active=z[z.choice!='core']
        for k,r in [('all',z),('used',active),('reserve',z[z.reserve>0])]+[(s,z[z.choice==s]) for s in SLEEVES]:
            if r.empty:continue
            summary.append(dict(period=period,cap=cap,choice=k,n=len(r),alternatives=r.n.mean(),
               win_stay=(r.vs_stay>1.e-10).sum(),tie_stay=(r.vs_stay.abs()<=1.e-10).sum(),
               win_cash=(r.vs_cash>1.e-10).sum(),win_random=(r.vs_random>1.e-10).sum(),
               median_stay=r.vs_stay.median(),**r.drop(columns=['period','cap','choice','n','market','signal']).mean().to_dict()))
    return w,pd.DataFrame(summary)
def blocks(w):
    # Keep weeks when no switch took place in the time axis, then condition on switching.
    result=[]
    for (period,cap),z in w.groupby(['period','cap']):
        t=pd.to_datetime(z.signal)
        assert t.is_monotonic_increasing and t.diff().dropna().eq(pd.Timedelta(days=7)).all()
        n=len(z)
        for size in (4,13):
            rnd=np.random.default_rng(770805+size)
            index=(rnd.integers(0,n,(4000,(n+size-1)//size,1))+np.arange(size))%n
            index=index.reshape(4000,-1)[:,:n]
            for key in ['vs_stay','vs_cash','vs_random','score_rank']:
                x=z[key].where(z.choice!='core').values
                y=x[index]
                counts=np.isfinite(y).sum(axis=1)
                vals=np.nansum(y,axis=1)[counts>0]/counts[counts>0]
                lo,hi=np.quantile(vals,[.025,.975])
                result.append(dict(period=period,cap=cap,metric=key,weeks=size,simulations=len(vals),
                    dates=n,used=int(np.isfinite(x).sum()),mean=np.nanmean(x),lo=lo,hi=hi))
    return pd.DataFrame(result)
def main():
    m,r,a,p=setup()
    d=replay(m,r,a,p)
    export('forks.csv.gz',d)
    weeks,t=inspect(d)
    export('fork_weeks.csv.gz',weeks)
    export('fork_decisions.csv',t)
    export('fork_blocks.csv',blocks(weeks))
if __name__=='__main__':main()
