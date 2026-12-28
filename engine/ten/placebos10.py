"""Prespecified negative controls. These cannot win or be sent to a simulation."""
from trials10 import *
from controlpool10 import shuffle,describe


def quick(v):
    nav=np.r_[CAP,v[:,0]]
    assert (nav>0).all() and v[:,23].sum()==v[:,11].sum()==0
    return dict(cagr=(nav[-1]/CAP)**(365./len(v))-1.,dd=(1.-nav/np.maximum.accumulate(nav)).max(),
                gross=((v[:,2]+v[:,3])/v[:,0]).mean(),turn=365.*(v[:,12]/nav[:-1]).mean(),
                fees=365.*(v[:,4]/nav[:-1]).mean(),income=365.*(v[:,5]/nav[:-1]).mean(),
                fills=int(v[:,6].sum()))


def schedule(l,offset):
    start=l.m.idx.get_loc('2023-01-01')
    l.calendar[start:]=l.tiers[(np.arange(l.m.t-start)+offset)%len(l.tiers)]


def main():
    l=lab10()
    setup(l)
    m=l.m
    # Assign all shifts without observing any post-2022 return.
    offsets=np.random.default_rng(20261228).choice(np.arange(len(l.tiers)),SEEDS,replace=False)
    profiles=[];rows=[]
    plans=[]
    for seed in range(SEEDS):
        ids=shuffle(m,l.r,l.g,seed)
        profiles.append(dict(seed=seed,**describe(m,l.r,l.g,ids)))
        plans.append(l.r.plan('noise',ids))
        if seed%40==0:print('prepared',seed)
    l.corr['noise',2]=np.zeros(m.t)
    for fund in FUNDS:
        with scenario(m,l.tape,fund):
            for seed,(plan,offset) in enumerate(zip(plans,offsets)):
                l.raw['noise']=plan
                schedule(l,offset)
                for case,periods in [('noise_limit',STARTS),('replace_calendar',PAIR)]:
                    for period in periods:
                        v=l.run(case,period,mode='array')
                        rows.append(dict(case=case,fund=fund,period=period,seed=seed,offset=offset,**quick(v)))
        print('placebo',fund,len(rows))
    assert not l.missing.any()
    put('placebo_pools.csv',profiles)
    put('placebos.csv.gz',rows)
    trials=csv(OUT/'accounts.csv.gz')
    data=[]
    for (case,fund,period),x in pd.DataFrame(rows).groupby(['case','fund','period']):
        anchor='replace_limit' if case=='noise_limit' else 'replace_switch'
        ref=trials[(trials.name==anchor)&(trials.period==period)&(trials.fund==fund)&(trials.test=='ordinary')].iloc[0]
        wins=x.cagr<ref.cagr
        data.append(dict(case=case,fund=fund,period=period,n=len(x),anchor=anchor,actual=ref.cagr,
             dd=ref.dd,gross=ref.mean_used,median=x.cagr.median(),p05=x.cagr.quantile(.05),p95=x.cagr.quantile(.95),
             best=x.cagr.max(),median_dd=x.dd.median(),median_gross=x.gross.median(),fewer_dd=(x.dd<ref.dd).sum(),
             beat_count=wins.sum(),beats_both=((x.cagr>ref.cagr)&(x.dd<ref.dd)).sum(),
             fraction_plus_one=(1+(~wins).sum())/(1+len(x)),
             median_turn=x.turn.median(),actual_turn=ref.turn_year))
    put('placebo_summary.csv',data)


if __name__=='__main__':
    main()
