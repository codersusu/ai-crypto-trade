"""Independent eligibility and point-in-time checks. No target access to future outcomes."""
from intraday11 import *
from math import fsum

def check(m,s,h):
    rng=np.random.default_rng(SEED)
    counts=0;events=0;covered=set()
    sym=set()
    a=list(zip(*np.nonzero(s.events['early'][m.start-2:])))
    tasks=[(d+m.start-2,j) for d,j in a]
    eligible=np.column_stack(np.nonzero(s.tiers['outside']))
    tasks.extend(eligible[rng.choice(len(eligible),4000,replace=False)].tolist())
    for d,j in tasks:
        if d<m.start-2:continue
        counts+=1
        assert np.isfinite(m.close[d-89:d+1,j]).all()
        assert m.paid[d-6:d+1,j].all()
        q=m.quote[d-29:d+1,j]
        level=np.median(q)
        assert level>=5.e6 and q[-1]>=1250000
        score=fsum((2*b-v)/v for b,v in zip(m.taker[d-13:d+1,j],q[-14:]))/14.
        assert abs(score-s.flow[d,j])<1.e-12
        if s.events['early'][d,j]:
            events+=1
            if d<m.t-2:covered.add((int(d),int(j)))
            universe=np.flatnonzero(s.tiers['outside'][d])
            signals=[]
            for k in universe:
                b=m.taker[d-13:d+1,k];v=m.quote[d-13:d+1,k]
                signals.append(fsum((2*b-v)/v)/14)
            leaders=universe[np.argsort(-np.array(signals),kind='stable')[:(len(universe)+9)//10]]
            assert j in leaders and score>0 and m.close[d,j]<=1.1*m.close[d-7,j]+1.e-14
            assert np.median(q[-3:])>=1.5*np.median(q[:-3])
            for i in range(d-6,d+1):
                assert j not in np.argsort(-np.nan_to_num(m.quote[i]),kind='stable')[:72]
            sym.add(j)
    # Compute old listing calendar and all-day joins entirely without K-line consumption beyond each hour.
    assert not (m.valid & ~np.isfinite(m.open)).any()
    assert (m.pay.rate.shape==m.pay.interval.shape)
    # Reconstruct the lagged daily participation limit from the underlying history.
    liquidity=lag(np.nan_to_num(np.minimum(history(m.quote,30,'median',15),m.quote)),1,0.)
    np.testing.assert_array_equal(liquidity[m.valid],m.adv[m.valid])
    x=m.pay
    times=x.day.astype('i8')*24+x.hour
    order=np.lexsort((times,x.asset))
    interval=np.clip(np.diff(times[order],prepend=0),1,8)
    interval[np.r_[True,np.diff(x.asset[order])!=0]]=1
    np.testing.assert_array_equal(interval,x.interval[order])
    assert np.unique(times*m.n+x.asset).size==len(times)
    # Count the actual envelope differences. No full-day repair can make a trade happen.
    a,b=h.lo[x.row,x.hour],h.hi[x.row,x.hour]
    observed=(times>=m.start*24)
    discrepancy=observed&((x.settle>1.001*b)|(x.settle<.999*a))
    n=0
    for root in set(m.roots):
        ids=np.flatnonzero(m.roots==root)
        n+=int(len(ids)>1)
        if len(ids)>1:assert (m.valid[:,ids].sum(1)<=1).all()
    assert len(covered)==int(s.events['early'][m.start-2:m.t-2].sum())
    return dict(prior_liquidity=int(m.valid.sum()),checked=int(counts),main=len(covered),all_checks=int(events),unique=len(sym),settlements=int(observed.sum()),
                estimates=int((observed&(x.estimate>0)).sum()),outside=int(discrepancy.sum()),
                mark_missing=int((observed&~np.isfinite(a)).sum()),aliases=n)
def main():
    m=Day();s=Signals(m);h=Hours(m)
    result=check(m,s,h)
    print(result)
    record('calendar_check.json',result)
    assert m.date[0]==pd.Timestamp('2019-01-01')
    active=m.valid
    ix=np.flatnonzero(active.any(0))
    catalog=pd.DataFrame(dict(id=ix,symbol=m.symbols[ix],root=m.roots[ix],
        first=m.date[active[:,ix].argmax(0)],last=m.date[m.t-1-active[::-1,ix].argmax(0)],
        rows=active[:,ix].sum(0),minimum=m.rule[ix,0],step=m.rule[ix,1],max_quantity=m.rule[ix,2],
        outside_days=s.tiers['outside'][m.start-2:m.t-2,ix].sum(0)))
    put('contracts.csv',catalog)
if __name__=='__main__':main()
