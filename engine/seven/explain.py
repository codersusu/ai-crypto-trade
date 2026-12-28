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
if __name__=='__main__':contributions();reliability()
