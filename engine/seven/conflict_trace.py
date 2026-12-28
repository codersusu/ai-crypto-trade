"""Post-lock attribution of the already reported unresolved-signal sensitivity.
Do not choose among data sources using these returns. No new portfolio is proposed here.
"""
from suite import *
from limits import execution_floor
from seven.robustness import mask_conflicts

def trace():
    m,base,a,p=setup()
    orig=m.st,m.taker
    try:
        for side,field in mask_conflicts(m,'unresolved'):
            if side=='perp':m.taker=field
            else:m.st=field
        masked=Research(m)
    finally:m.st,m.taker=orig
    b=Allocator(masked)
    w0,w1=a.allocate(),b.allocate()
    plans={'standard':p['focus'],'allocations_only':combine(base,w1),
           'sleeves_only':combine(masked,w0),'unresolved':combine(masked,w1)}
    checks=csv(OUT7/'data_stress.csv').query("name=='focus'").set_index(['period','cap','case'])
    def deviation(z,other):
        i,w=net((np.column_stack([z[0],other[0]]),np.column_stack([z[1],-other[1]])),1,m.n)
        return abs(w).sum(axis=1)
    daily=deviation(plans['standard'],plans['unresolved'])
    alloc=abs(w1-w0).sum(axis=1).to_numpy()
    scores=abs(b.scores-a.scores).max(axis=1).to_numpy()
    result=[];path=[]
    for period in SAMPLE:
        dt=pd.date_range(*SPANS[period])
        signal=dt-pd.Timedelta(days=2)
        ix=m.idx.get_indexer(signal)
        changed=daily[ix]>1.e-9
        if changed.any():
            first=int(np.flatnonzero(changed)[0]);last=int(np.flatnonzero(changed)[-1])
        else:first=len(dt);last=None
        for cap in CAPS:
            for setting in ['base','frictional_fractional']:
                with execution_floor(m,setting) as kw:
                    all_paths={k:simulate(m,pl,period,cap,mode='array',**kw) for k,pl in plans.items()}
                x=all_paths['standard'];y=all_paths['unresolved']
                np.testing.assert_allclose(x[:first],y[:first],rtol=1.e-10,atol=1.e-7)
                goals={k:(path[-1,0]/cap)**(365./len(dt))-1. for k,path in all_paths.items()}
                if setting=='base':
                    for k in ('standard','unresolved'):
                        np.testing.assert_allclose(goals[k],checks.loc[period,cap,k].cagr,atol=1.e-10)
                gap=np.log(y[:,0]/x[:,0])
                # Difference in log wealth splits exactly at the final disagreement date.
                boundary=gap[last] if last is not None else 0.
                result.append(dict(period=period,cap=cap,orders=setting,**goals,
                     different_target_days=int(changed.sum()),different_allocation_days=int((alloc[ix]>1.e-10).sum()),
                     first_trade=dt[first].date() if first<len(dt) else None,
                     last_trade=dt[last].date() if last is not None else None,
                     weeks_changed=int(((alloc[ix]>1.e-10)&(signal.dayofweek==0)).sum()),
                     log_gap_to_last=boundary,log_gap_after=gap[-1]-boundary,
                     nav_difference_at_last=y[last,0]-x[last,0] if last is not None else 0.,
                     nav_difference_at_end=y[-1,0]-x[-1,0]))
                if period=='late' and cap==100:
                    detail=pd.DataFrame(dict(orders=setting,date=dt,signal=signal,target_l1=daily[ix],allocation_l1=alloc[ix],
                            max_score_change=scores[ix],standard=x[:,0],unresolved=y[:,0],log_gap=gap,
                            standard_funding=x[:,5],unresolved_funding=y[:,5],standard_fills=x[:,6],unresolved_fills=y[:,6],
                            standard_short=x[:,3]/x[:,0],unresolved_short=y[:,3]/y[:,0]))
                    path.append(detail)
    export('conflict_trace.csv',result)
    export('conflict_paths.csv.gz',pd.concat(path,ignore_index=True))
    print('Disputed data effects verified on',len(result),'account pairs')
if __name__=='__main__':trace()
