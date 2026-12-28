"""What hedges what, and could the allocator tell in time? Asset decisions remain unchanged."""
from suite import *
from itertools import combinations
def corr(x,y):
    if min(np.std(x),np.std(y))<=1.e-12:return np.nan
    return np.corrcoef(x,y)[0,1]
def periods(m,p):
    return {period:pd.date_range(*SPANS[period]) for period in SAMPLE}
def cumulative(g):return np.prod(1.+np.asarray(g))-1.
def worst_span(ret):
    nav=np.r_[1.,np.cumprod(1.+ret)]
    end=int((1.-nav/np.maximum.accumulate(nav)).argmax())
    begin=int(nav[:end+1].argmax())
    return slice(begin,end)
def diagnostics(ret,cap,period,dates,a):
    # All columns are standalone accounts. Splitting capital is tested below in the shared book.
    pairs=[];regimes=[];scores=[];weekly=[]
    month=dates.to_period('M')
    for k in SLEEVES:
        x=ret[k].values
        q=x<0
        peaks=worst_span(x)
        active=abs(x)>1.e-12
        if peaks.stop==peaks.start:continue
        # Exact worst 10% selection with stable chronological tie breaks; excludes idle dates.
        t=np.flatnonzero(active)
        n=max(1,int(np.ceil(len(t)*.10)))
        tail=t[np.argsort(x[t],kind='stable')[:n]]
        stressed=month==((1+ret[k]).groupby(month).prod()-1).idxmin()
        for other in ret.columns:
            y=ret[other].values
            pairs.append(dict(cap=cap,period=period,anchor=k,name=other,
                corr=corr(x,y),corr_down=corr(x[q],y[q]) if q.sum()>1 else np.nan,
                down_n=int(q.sum()),profit_on_losses=np.mean(y[q]>0),both_negative=np.mean((x<0)&(y<0)),
                tail_n=len(tail),tail_return=y[tail].mean(),tail_profit=np.mean(y[tail]>0),tail_flat=np.mean(abs(y[tail])<1.e-12),
                loss_recovered=y[tail].sum()/max(1.e-9,-x[tail].sum()),
                peak_after=dates[peaks.start].date(),trough=dates[peaks.stop-1].date(),during_dd=cumulative(y[peaks]),
                worst_month=str(month[stressed][0]),in_month=cumulative(y[stressed]),
                active_days=int((abs(y)>1.e-12).sum())))
    # The regime for an execution date uses its signal close two days earlier.
    state=a.r.indicators.market.shift(2).reindex(dates)
    w=a.allocate().shift(2).reindex(dates)
    for label,idx in state.groupby(state).groups.items():
        w0=w.loc[idx].mean().to_dict()
        for k in ret.columns:
            z=ret.loc[idx,k]
            regimes.append(dict(cap=cap,period=period,state=label,name=k,count=len(z),active=int((z.abs()>1.e-12).sum()),
              mean_daily=z.mean(),sum_log=np.log1p(z).sum() if min(z)>-1 else np.nan,top=max(z),worst=min(z),
              positive=int((z>0).sum()),weight=w0.get(k,np.nan),reserved=w0['cash']))
    # Weekly forecast diagnostics are conditional on *ability at decision time*, never subsequent fills.
    sel=np.flatnonzero((dates.dayofweek==2)&(np.arange(len(dates))+6<len(dates)))
    sig=dates[sel]-pd.Timedelta(days=2)
    gains=pd.DataFrame({k:np.prod(1+ret[k].values[sel[:,None]+np.arange(7)],axis=1)-1 for k in ret.columns},index=sig)
    full=a.scores.loc[sig].round(12);weights=a.allocate().loc[sig]
    for k in SLEEVES:
        ok=a.avail.loc[sig,k]
        x=full.loc[ok,k];y=gains.loc[ok,k]
        chosen=(weights.loc[ok,k]>0) if k!='core' else (weights.loc[ok,list(OTHER)].sum(axis=1)<=1.e-10)
        rel=y-gains.loc[ok,'core']
        hi=x>=.60;lo=x<.50
        scores.append(dict(name=k,cap=cap,period=period,n=len(y),n_high=int(hi.sum()),n_low=int(lo.sum()),n_chosen=int(chosen.sum()),
          rank_corr=corr(x.rank(),y.rank()),mean=y.mean(),high=y[hi].mean(),low=y[lo].mean(),chosen=y[chosen].mean(),
          not_chosen=y[~chosen].mean(),chosen_vs_core=rel[chosen].mean(),not_chosen_vs_core=rel[~chosen].mean(),
          selected_positive=(y[chosen]>0.).mean(),selected_better=(rel[chosen]>0.).mean()))
    for t in sig:
        alt=weights.loc[t,list(OTHER)]
        chosen=alt.idxmax() if alt.max()>0. else 'core'
        weekly.append(dict(cap=cap,period=period,signal=t,chosen=chosen,score=full.loc[t,chosen],cash=weights.loc[t,'cash'],
          core=gains.loc[t,'core'],alternative=gains.loc[t,chosen],focus=gains.loc[t,'focus'],fixed=gains.loc[t,'fixed']))
    return pairs,regimes,scores,weekly
def actual_pairs(m,r,a):
    plans={'cash30':combine(r,mix(.3))}
    for k in OTHER:
        plans['core30_'+k]=combine(r,mix(.3,k))
    for k,l in combinations(SLEEVES,2):
        plans[k+'+'+l]=combine(r,np.array([.50 if j in (k,l) else 0. for j in SLEEVES]))
    base=a.allocate()
    for k in SLEEVES:
        for alt in (['cash'] if k=='core' else ['core','cash']):
            t=base.copy()
            t[alt]+=t[k];t[k]=0.
            plans[f'remove_{k}_to_{alt}']=combine(r,t)
    # Force the same withdrawal of cash as in focus, using fixed risky proportions.
    f=fixed_table()['focus']
    fixed_risk=f[:-1]/f[:-1].sum()
    plans['fixed_risk_dynamic_cash']=combine(r,(1.-base.cash.values[:,None])*fixed_risk)
    plans['dynamic_risk_fixed_cash']=combine(r,base[list(SLEEVES)].values/(1.-base.cash.values[:,None])*(1.-f[-1]))
    return scenarios(m,plans,plans.keys())
def main():
    m,r,a,p=setup()
    ex=[];states=[];scores=[];weeks=[]
    for cap in CAPS:
        for period,idx in periods(m,p).items():
            names=list(dict.fromkeys(SLEEVES+('focus','fixed','spread','positioning','switch','core_broad','flow','flow_broad','cash_only')))
            frame=pd.DataFrame({k:growth(simulate(m,p[k],period,cap,mode='array')[:,0],cap) for k in names},index=idx)
            outputs=diagnostics(frame,cap,period,idx,a)
            for x,y in zip([ex,states,scores,weeks],outputs):x.extend(y)
    export('coincidence.csv.gz',ex)
    export('by_state.csv',states)
    export('forecast.csv',scores)
    export('choices.csv.gz',weeks)
    export('pairs.csv',actual_pairs(m,r,a))
if __name__=='__main__':main()
