"""Paired calendar block intervals, prespecified family bands and restart counts."""
from trials10 import *
from inference8 import BLOCKS,means,interval,DRAWS


def pairs():
    comparisons=[]
    for rule in BASIC:
        for x,y in [('replace','core'),('replace','paired'),('elastic','depth'),('persistent','once'),
                    ('persistent','fresh'),('sticky','weekly'),('sticky','core'),('elastic','core')]:
            comparisons.append((x+'_'+rule,y+'_'+rule))
        for x in POOLS[2:]:
            comparisons.append((x+'_'+rule,'replace_'+rule))
    for k in POOLS:
        for q,j in [('switch','open'),('switch','limit'),('limit','open')]:
            comparisons.append((k+'_'+q,k+'_'+j))
    for rule in OTHER:
        for other in ['limit','switch']:
            comparisons.append(('replace_'+rule,'replace_'+other))
    comparisons.extend([('replace_limit','duration_limit'),('duration_limit','paired_limit'),
        ('replace_switch','replace_flat'),('replace_flat','replace_limit'),('replace_flat','replace_open')])
    return list(dict.fromkeys(comparisons))


def main():
    v=csv(OUT/'nav.csv.gz',float_precision='round_trip')
    details=[];single=[];family=[];restarts=[];summary=[]
    for (period,fund),frame in v.groupby(['period','fund']):
        assert frame.test.eq('ordinary').all()
        w=frame.pivot(index='date',columns='name',values='nav')
        assert w.notna().all().all() and w.min().min()>0.
        assert w.index.tolist()==list(pd.date_range(*SPANS[period]).strftime('%Y-%m-%d'))
        log=np.diff(np.log(np.vstack([np.full(len(w.columns),CAP),w.to_numpy()])),axis=0)
        observed=np.expm1(log.mean(axis=0)*365)
        for block in BLOCKS:
            tag=dict(period=period,fund=fund,block=block,draws=DRAWS)
            sample=365.*np.array([means(x,block) for x in log.T])
            cagr=np.expm1(sample)
            for i,name in enumerate(w):
                single.append(dict(**tag,name=name,observed=observed[i],
                         frequency=(cagr[i]>=.5).mean(),**interval(cagr[i])))
            for a,b in pairs():
                if a not in w or b not in w:continue
                i,j=w.columns.get_loc(a),w.columns.get_loc(b)
                diff=cagr[i]-cagr[j]
                details.append(dict(**tag,left=a,right=b,delta=observed[i]-observed[j],
                         log_delta=np.log1p(observed[i])-np.log1p(observed[j]),
                         share_positive=(diff>0.).mean(),**interval(diff)))
            if period not in STARTS:continue
            for style in BASIC:
                idx=w.columns.get_indexer([k+'_'+style for k in ('replace',)+CHALLENGE])
                assert (idx>=0).all()
                point=observed[idx[1:]]-observed[idx[0]]
                boot=cagr[idx[1:]]-cagr[idx[0]]
                # Share a max-deviation band over the five named alternatives.
                radius=np.quantile(np.max(np.abs(boot-point[:,None]),axis=0),.95)
                for k,delta in zip(CHALLENGE,point):
                    family.append(dict(**tag,style=style,pool=k,observed=delta,
                               family_lo=delta-radius,family_hi=delta+radius))
    put('contrasts.csv.gz',details)
    put('intervals.csv.gz',single)
    put('multiple.csv.gz',family)
    cohorts=csv(OUT/'restarts.csv.gz')
    for fund,group in cohorts.groupby('fund'):
        for freq,data in [('monthly',group[group.monthly]),('daily',group)]:
            wide=data.pivot(index='start',columns='name',values='cagr')
            dd=data.pivot(index='start',columns='name',values='dd')
            assert wide.notna().all().all() and len(wide)==(49 if freq=='monthly' else 1467)
            for name in NAMES:
                x=wide[name]
                summary.append(dict(name=name,freq=freq,fund=fund,n=len(x),median=x.median(),
                    minimum=x.min(),worst=x.idxmin(),maximum=x.max(),best=x.idxmax(),p10=x.quantile(.1),
                    p90=x.quantile(.9),profitable=(x>0).sum(),hits=(x>=.5).sum(),
                    median_dd=dd[name].median(),worst_dd=dd[name].max(),over35=(dd[name]>.35).sum()))
            for a,b in pairs():
                if a not in wide or b not in wide:continue
                delta=wide[a]-wide[b]
                better=dd[a]<dd[b]
                restarts.append(dict(fund=fund,freq=freq,left=a,right=b,count=len(delta),
                           wins=(delta>0).sum(),safer=better.sum(),better_both=(better&(delta>0)).sum(),
                           median_delta=delta.median(),low=delta.min(),high=delta.max(),
                           median_dd_gap=(dd[a]-dd[b]).median()))
    put('start_contrasts.csv.gz',restarts)
    put('start_summary.csv',summary)
    print('paired intervals',len(details),'family bands',len(family),'start comparisons',len(restarts))


if __name__=='__main__':main()
