"""Equal-size expansion with persistent random priorities, never selecting on returns."""
from lab9 import *
from tape9 import hours
from lock9 import SEEDS,RANDOM
from accounts9 import MAIN_FUNDS


def shuffled(m,r,pools,draw):
    # The priority of a historical ticker is invariant to any later listings.
    def key(x):
        return int.from_bytes(hashlib.sha256(f'{RANDOM}.{draw}.{x}'.encode()).digest()[:8],'big')
    priority=np.array([key(x) for x in m.root_codes],dtype=np.uint64)
    outer=r.ilist
    use=pools['hot'][:,36:]>=0
    weight=np.where(outer>=0,priority[outer],np.iinfo(np.uint64).max)
    loc=np.argsort(weight,axis=1,kind='stable')[:,:6]
    loc=np.sort(np.where(use,loc,outer.shape[1]),axis=1)
    ids=np.column_stack([pools['core'],col(np.column_stack([outer,np.full(m.t,-1,dtype='i')]),loc)])
    assert np.array_equal(ids>=0,pools['hot']>=0)
    return ids


def main():
    m,r,pools,plans=load_locked()
    tape=hours(m)
    sims={}
    for i in range(SEEDS):
        ids=shuffled(m,r,pools,i)
        raw=r.plan('random',ids)
        sims[i]=protect(m,raw,r.neg,'guard')
        if i%50==0:
            print('placebo built',i,flush=True)
    stats=[]
    m.missing=np.zeros((m.t,m.n),dtype='u1')
    for fund in MAIN_FUNDS:
        with scenario(m,tape,fund):
            for i,plan in sims.items():
                for period in ('whole','late'):
                    u=replay(m,plan,period,CAP,gate=False,tape=tape)
                    keep='cagr dd trades miss ruin net_funding cost clipped gross'.split()
                    stats.append(dict(draw=i,period=period,fund=fund,**{k:u[k] for k in keep}))
    if m.missing.sum():
        from tape9 import listing
        listing(m,np.flatnonzero(m.missing)).to_csv(CACHE/'random_gaps.csv',index=False)
    assert not m.missing.any()
    z=pd.DataFrame(stats)
    write('random.csv.gz',z)
    ref=csv(OUT/'accounts.csv.gz').query('test=="ordinary" and path=="hourly" and name==@PRIMARY')
    output=[]
    for (period,fund),g in z.groupby(['period','fund']):
        actual=ref.loc[(ref.period==period)&(ref.fund==fund)].iloc[0]
        output.append(dict(period=period,fund=fund,n=len(g),hot=actual.cagr,dd=actual.dd,
             median=g.cagr.median(),low=g.cagr.quantile(.025),high=g.cagr.quantile(.975),
             fraction_lower=(g.cagr<actual.cagr).mean(),fraction_safer=(g.dd<actual.dd).mean(),
             better_both=((g.cagr>actual.cagr)&(g.dd<actual.dd)).sum(),missing=g.miss.sum(),ruins=g.ruin.sum()))
    write('random_summary.csv',output)
    print('random',len(stats),'cases',flush=True)


if __name__=='__main__':
    main()
