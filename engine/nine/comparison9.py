"""Differences on the same UTC days, including the shared volatility of all pools."""
from lab9 import *
from inference8 import BLOCKS,means,interval
from itertools import product


def contrasts():
    primary=[(f'hot_{rule}',f'{pool}_{rule}') for pool,rule in product(('core','matched'),PROTECT)]
    controls=[(f'{k}_{rule}',f'core_{rule}') for k,rule in product(POOL[1:],PROTECT)]
    mechanisms=[(f'{k}_{a}',f'{k}_{b}') for k in POOL for a,b in
               [('guard','open'),('guard','limit'),('guard','veto'),('limit','open'),('veto','open')]]
    bridges=[(f'{a}_{mode}',f'{b}_{mode}') for mode in ('open','guard') for a,b in [
              ('restored','r8'),('all_size','restored'),('core','all_size'),('no_size','r8'),
              ('restored_no_size','no_size'),('core','restored_no_size'),('core','r8'),('core','no_peg')]]
    return list(dict.fromkeys(primary+controls+mechanisms+bridges))


def main():
    v=csv(OUT/'nav.csv.gz')
    cases=[];single=[];family=[];steps=[]
    for (period,fund),frame in v.groupby(['period','fund']):
        assert frame.test.eq('ordinary').all() and frame.path.eq('hourly').all()
        w=frame.pivot(index='date',columns='name',values='nav').reindex(columns=list(ALL))
        assert w.notna().all().all() and w.index.is_monotonic_increasing and w.min().min()>0.
        assert w.index[0]==SPANS[period][0] and w.index[-1]==SPANS[period][1]
        assert len(w)==len(pd.date_range(*SPANS[period]))
        log=np.diff(np.log(np.vstack([np.full(len(w.columns),CAP),w.to_numpy()])),axis=0)
        observed=np.expm1(log.mean(axis=0)*365)
        for block in BLOCKS:
            tags=dict(period=period,fund=fund,block=block)
            resample=np.array([means(x,block) for x in log.T])*365.
            cagr=np.expm1(resample)
            for i,name in enumerate(ALL):
                single.append(dict(**tags,name=name,observed=observed[i],
                         frequency=(cagr[i]>=.5).mean(),**interval(cagr[i])))
            for a,b in contrasts():
                i,j=ALL.index(a),ALL.index(b)
                diff=cagr[i]-cagr[j]
                cases.append(dict(**tags,left=a,right=b,delta=observed[i]-observed[j],
                         log_delta=np.log1p(observed[i])-np.log1p(observed[j]),
                         share_positive=(diff>0.).mean(),**interval(diff)))
            # Simultaneous bands for the 12 pool changes versus their own core.
            # Same blocks within a period. Descriptive, not holdout inference.
            for rule in PROTECT:
                idx=[ALL.index(k+'_'+rule) for k in POOL]
                point=observed[idx[1:]]-observed[idx[0]]
                boot=cagr[idx[1:]]-cagr[idx[0]]
                radius=np.quantile(np.max(np.abs(boot-point[:,None]),axis=0),.95)
                for k,delta in zip(POOL[1:],point):
                    family.append(dict(**tags,protection=rule,pool=k,observed=delta,
                               family_lo=delta-radius,family_hi=delta+radius))
        print('paired',period,fund,len(cases),flush=True)
    write('contrasts.csv.gz',cases)
    write('intervals.csv.gz',single)
    write('multiple.csv.gz',family)
    # Differences between actual restarts, not slices of the continuous NAV.
    cohorts=csv(OUT/'restarts.csv.gz')
    for fund,group in cohorts.groupby('fund'):
        for freq,data in [('monthly',group[group.monthly]),('daily',group)]:
            wide=data.pivot(index='start',columns='name',values='cagr')
            dd=data.pivot(index='start',columns='name',values='dd')
            for a,b in contrasts():
                delta=wide[a]-wide[b]
                better=dd[a]<dd[b]
                steps.append(dict(fund=fund,freq=freq,left=a,right=b,count=len(delta),
                           wins=(delta>0).sum(),safer=better.sum(),better_both=(better&(delta>0)).sum(),
                           median_delta=delta.median(),low=delta.min(),high=delta.max(),
                           median_dd_gap=(dd[a]-dd[b]).median()))
    write('start_contrasts.csv.gz',steps)


if __name__=='__main__':
    main()
