"""Descriptive decomposition only. Reconcile price, credits, charges and timing without apportioning net fills to sleeves."""
from verify import *
def contributions():
    data=read('attribution.csv.gz',parse_dates=['date'])
    signals=read('signals.csv.gz',parse_dates=['date']).set_index('date').shift(2)
    cols=['focus_'+k for k in LEGS[1:-1]]
    signals['choice']=np.where(signals[cols].max(axis=1)>0.,signals[cols].fillna(0.).idxmax(axis=1).str[6:],'core')
    signals.loc[signals[cols].isna().any(axis=1),'choice']='unavailable'
    items=['spot','long','short','credit','debit','fee']
    output=[];time=[]
    for period,frame in data.groupby('period'):
        comparisons={}
        for name,x in frame.groupby('name'):
            x=x.sort_values('date').set_index('date')
            start=x.cap.iloc[0];assert start==100
            prior=x.nav.shift().fillna(start)
            ret=x.nav/prior-1
            r=x[items].copy();r[['debit','fee']]*=-1
            match(r.sum(axis=1),x.nav-prior)
            factor=np.divide(np.log1p(ret),ret,out=np.ones(len(ret)),where=ret!=0.)
            # Use the same day-specific log-return conversion for all components.
            logs=r.mul(factor/prior,axis=0)
            match(logs.sum(axis=1),np.log1p(ret))
            match(logs.sum().sum(),np.log(x.nav.iloc[-1]/start))
            output.append(dict(name=name,period=period,cap=start,annual_log=np.log1p(ret).mean()*365.,
                    **{'usd_'+k:v for k,v in r.sum().items()},**{'log_'+k:v for k,v in (logs.mean()*365.).items()}))
            comparisons[name]=np.log1p(ret)
        daily=pd.DataFrame(comparisons)
        for group in ['choice','market']:
            labels=signals[group].reindex(daily.index)
            assert labels.notna().all()
            for value,block in daily.groupby(labels):
                # Assignment days include retained holdings. Do not equate this with the isolated profit of a sleeve.
                annual=block.sum()*365./len(daily)
                time.append(dict(period=period,dimension=group,label=value,n=len(block),all_days=len(daily),
                    daily_focus=block.focus.mean(),daily_core=block.core.mean(),daily_fixed=block.fixed.mean(),
                    log_vs_fixed=annual.focus-annual.fixed,log_vs_core=annual.focus-annual.core,
                    log_vs_broad=annual.focus-annual.core_broad,**{'log_'+k:v for k,v in annual.items()}))
    pd.DataFrame(output).to_csv(DIR/'return_parts.csv',index=False)
    t=pd.DataFrame(time)
    for period,g in t.groupby('period'):
        a=g.groupby('dimension').sum(numeric_only=True)
        for k in ['n','log_vs_fixed','log_vs_core','log_vs_broad']:match(a[k].iloc[0],a[k].iloc[1])
    t.to_csv(DIR/'timing_parts.csv',index=False)
def reliability():
    s=read('strategies')
    d=read('weekdays.csv.gz')
    w=read('order_limits.csv.gz')
    cols=['cagr','dd','gross','short_avg']
    rows=[]
    for t,dim in [(d,'weekday'),(w,'condition')]:
        for (cap,p,case),g in t.groupby(['cap','period',dim]):
            q=g.set_index('name')
            val={k+'_'+metric:q.loc[k,metric] for k in ['focus','fixed'] for metric in cols if metric in q.columns}
            rows.append(dict(source=dim,case=case,cap=cap,period=p,excess=val['focus_cagr']-val['fixed_cagr'],
                             dd_delta=val['focus_dd']-val['fixed_dd'],**val))
    q=pd.DataFrame(rows)
    q.to_csv(DIR/'comparison_controls.csv',index=False)
    base=s[s.period.isin(['post','late','whole'])].set_index(['cap','period','name'])
    a=read('pairs')
    out=[]
    for (cap,period),x in a.groupby(['cap','period']):
        for k in LEGS[1:-1]:
            metrics={}
            for item in ['core30_'+k,'remove_'+k+'_to_cash','remove_'+k+'_to_core']:
                r=x[x.name==item].iloc[0]
                cond='mix30' if item.startswith('core30_') else 'to_'+item.rsplit('_',1)[1]
                ref='core' if cond=='mix30' else 'focus'
                for metric in ['cagr','dd']:
                    metrics[cond+'_'+metric]=r[metric]
                    metrics[cond+'_delta_'+metric]=r[metric]-base.loc[(cap,period,ref),metric]
            out.append(dict(cap=cap,period=period,sleeve=k,**metrics))
    pd.DataFrame(out).to_csv(DIR/'ablation.csv',index=False)
def suitability():
    # Keep the actual initial portfolio. Taking money out of the core and putting it
    # to work elsewhere are two different decisions with distinct trading costs.
    f=read('forks.csv.gz')
    group=['period','cap','signal']
    reference=f.pivot(index=group,columns='candidate',values='ret')[['core','cash']]
    v=f[f.candidate.isin(LEGS[1:-1])].join(reference,on=group,validate='many_to_one')
    v['over_core']=v.ret-v.core
    v['withdraw']=v.cash-v.core
    v['invest']=v.ret-v.cash
    match(v.over_core,v.withdraw+v.invest)
    rows=[]
    for (period,cap,k),q in v.groupby(['period','cap','candidate']):
        for key,sel in [('available',q.score.notna()),('high',q.score>=.60),('low',q.score<.50),
                   ('chosen',q.choice==k),('not_chosen',q.choice!=k)]+[('market_'+t,q.market==t) for t in sorted(v.market.unique())]:
            z=q[sel]
            def rank(col):
                if z.score.nunique()<2 or z[col].nunique()<2 or len(z)<3:return np.nan
                return z.score.rank().corr(z[col].rank())
            rows.append(dict(period=period,cap=cap,name=k,group=key,n=len(z),
                  score=z.score.mean(),selected=int((z.choice==k).sum()),rank_core=rank('over_core'),rank_invest=rank('invest'),
                  weekly=z.ret.mean(),vs_core=z.over_core.mean(),withdraw=z.withdraw.mean(),vs_cash=z.invest.mean(),
                  win_core=int((z.over_core>1.e-10).sum()),win_cash=int((z.invest>1.e-10).sum()),
                  tie_cash=int((z.invest.abs()<=1.e-10).sum()),fee=z.fees.mean(),fund=z.funding.mean()))
    t=pd.DataFrame(rows)
    t.to_csv(DIR/'suitability.csv',index=False)
    base=f[f.candidate==f.choice].join(reference,on=group,validate='many_to_one')
    base=base[base.choice!='core']
    summaries=[]
    for (period,cap),z in base.groupby(['period','cap']):
        part=t[(t.period==period)&(t.cap==cap)&(t.group=='chosen')]
        assert part.n.sum()==len(z)
        match((part.n*part.vs_cash).sum(),(z.ret-z.cash).sum())
        match((part.n*part.vs_core).sum(),(z.ret-z.core).sum())
        summaries.append(dict(period=period,cap=cap,n=len(z),stay=z.core.mean(),to_cash=z.cash.mean(),
                       choice=z.ret.mean(),vs_core=(z.ret-z.core).mean(),withdraw=(z.cash-z.core).mean(),
                       vs_cash=(z.ret-z.cash).mean(),cash_better=int((z.cash>z.core+1.e-10).sum()),
                       invest_better=int((z.ret>z.cash+1.e-10).sum()),tie_cash=int(((z.ret-z.cash).abs()<=1.e-10).sum())))
    pd.DataFrame(summaries).to_csv(DIR/'switch_parts.csv',index=False)
def matched_starts():
    # These are overlapping dates, not independent samples. Keep each day tied
    # to the same candidate and comparator and evaluate dominance within a pair.
    d=read('pool_daily_paths.csv.gz',parse_dates=['start'])
    rows=[]
    for pool,a in d.groupby('pool'):
        for key,sel in [('all',a),('monthly',a[a.start.dt.day==1]),('r6_dates',a[a.start<='2025-01-01'])]:
            gain=sel.pivot(index='start',columns='name',values='cagr')
            dd=sel.pivot(index='start',columns='name',values='dd')
            assert len(gain)==dict(all=1467,monthly=49,r6_dates=1462)[key]
            assert not gain.isna().any().any() and not dd.isna().any().any()
            for k,ref in [('focus','fixed'),('focus','core'),('focus','core_broad'),('core_broad','core'),
                      ('core','flow'),('core_broad','flow_broad'),('focus_flow','fixed_flow'),('focus_flow','flow')]:
                change=gain[k]-gain[ref];risk=dd[k]-dd[ref]
                rows.append(dict(pool=pool,starts=key,cap=100,name=k,reference=ref,n=len(gain),
                     median=gain[k].median(),reference_median=gain[ref].median(),median_difference=change.median(),
                     q05=change.quantile(.05),q95=change.quantile(.95),median_dd_delta=risk.median(),
                     higher=(change>0).sum(),lower_dd=(risk<0).sum(),both=((change>0)&(risk<0)).sum(),
                     dominated=((change<0)&(risk>0)).sum(),within_dd_limit=((change>0)&(risk<=.05)).sum()))
    pd.DataFrame(rows).to_csv(DIR/'paired_restarts.csv',index=False)
if __name__=='__main__':contributions();reliability();suitability();matched_starts()
