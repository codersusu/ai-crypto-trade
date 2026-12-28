"""Run independent books, actual one-account portfolios, stresses, restarts and decision gates."""
from freeze import *
from simulate import simulate
BASIC=('core','core_broad','flow','flow_broad','focus','fixed')
CROSS=('core','core_broad','flow','flow_broad','focus','fixed','spread','switch','positioning','focus_flow')
DECISIONS=CROSS+('timing_only','cash_only','fixed60','core_14broad','flow_14broad','fixed_spread','fixed_switch','fixed_positioning','equal','fixed_flow')
SAMPLE=('whole','post','late')
TESTS={'double':dict(mult=2.),'delay':dict(lag=3),'joint':dict(lag=3,mult=2.),'min10':dict(minorder=10.),
       'thin':dict(part=.00002),'guard':dict(guard=True)}
FUND_CASES=('none','half','debit','stress','direct','minus4','cap','old')
def setup():
    m=Book()
    r=Research(m)
    a=Allocator(r,use_oi=True)
    p={**r.plans,**a.plans()}
    confirm(r,a,p)
    return m,r,a,p
def scenarios(m,p,names,caps=CAPS,periods=SAMPLE,**kwargs):
    rows=[]
    for k in names:
        for period in periods:
            for cap in caps:
                rows.append(dict(name=k,cap=cap,period=period,**simulate(m,p[k],period,cap,**kwargs)))
    return pd.DataFrame(rows)
def growth(x,cap):
    a=np.r_[cap,x]
    return np.divide(a[1:]-a[:-1],a[:-1],out=np.zeros(len(x)),where=a[:-1]>0.)
def remetrics(v,cap):
    g=growth(v[:,0],cap)
    nav=np.r_[cap,v[:,0]]
    underwater=nav<np.maximum.accumulate(nav)
    duration=int(np.max(np.diff(np.r_[np.flatnonzero(~underwater),len(nav)])-1))
    ratio=v[:,1:4].sum(axis=1)/np.maximum(v[:,0],1.e-9)
    prev=np.maximum(nav[:-1],1.e-7)
    return {**measure(v,cap),**risk_simple(v,cap),'duration':duration,'days_active':int((ratio>1.e-6).sum()),
            'median':np.median(g),'best':max(g),'short_avg':(v[:,3]/prev).mean(),'long_avg':(v[:,2]/prev).mean(),
            'spot_avg':(v[:,1]/prev).mean(),'target_avg':v[:,16].mean(),'days':len(v),
            'fee_year':(v[:,4]/prev).mean()*365,'fund_year':(v[:,5]/prev).mean()*365,
            'price_year':(g+(v[:,4]-v[:,5])/prev).mean()*365,'turn_year':(v[:,12]/prev).mean()*365,
            'es05':g[g<=np.quantile(g,.05)].mean()}
from simulate import risk as risk_simple
def save_signals(r,a):
    x=r.indicators.copy()
    x=x.join(a.oi).join(a.scores.add_prefix('score_')).join(a.avail.add_prefix('possible_'))
    for k in DYNAMIC:x=x.join(a.allocate(k).add_prefix(k+'_'))
    export('signals.csv.gz',x.loc['2020-12-01':].rename_axis('date').reset_index())
    budgets=[]
    for rule in DYNAMIC:
        t=a.allocate(rule).shift(2)
        for period in ['dev','val','post','late','whole']:
            z=t.loc[slice(*SPANS[period])]
            budgets.append(dict(rule=rule,period=period,dates=len(z),changes=int(((z.diff().abs().sum(axis=1))>1.e-10).sum()),**z.mean().to_dict()))
    export('realized_budgets.csv',budgets)
def compare(m,p):
    small=[];daily=[];annual=[]
    for k,plan in p.items():
        for period in ['whole','dev','val','post','late','skip21','pair1','pair2']:
            for cap in CAPS:
                v=simulate(m,plan,period,cap,mode='array')
                tag=dict(name=k,period=period,cap=cap)
                small.append(dict(**tag,**remetrics(v,cap)))
                if period not in SAMPLE:continue
                idx=pd.date_range(*SPANS[period])
                ret=growth(v[:,0],cap)
                if cap==100 or k in CROSS:
                    z=pd.DataFrame(dict(**tag,date=idx,nav=v[:,0],ret=ret,fee=v[:,4],funding=v[:,5],fills=v[:,6].astype('i'),
                        skip=v[:,7].astype('i'),gross=v[:,1:4].sum(axis=1),net=v[:,1]+v[:,2]-v[:,3],target=v[:,16],margin=v[:,20]))
                    daily.append(z)
                if period=='whole':
                    for year in sorted(set(idx.year)):
                        mask=idx.year==year;q=v[mask]
                        start=cap if mask[0] else v[np.flatnonzero(mask)[0]-1,0]
                        if start>0:
                            annual.append(dict(**tag,year=year,start=start,days=len(q),total_return=q[-1,0]/start-1.,**measure(q,start)))
    summary=pd.DataFrame(small)
    export('strategies.csv',summary)
    export('years.csv',annual)
    # Keep compact public paths for comparisons and independent recomputation of NAV metrics.
    full=pd.concat(daily,ignore_index=True)
    for cap,frame in full.groupby('cap'):
        export(f'daily_{cap}.csv.gz',frame)
    return summary
def stresses(m,p):
    cases=[]
    names=list(p)
    for case,kwargs in TESTS.items():
        t=scenarios(m,p,names,**kwargs)
        cases.append(t.assign(scenario=case))
    for case in FUND_CASES:
        with m.changes(fund=case):
            t=scenarios(m,p,names)
            cases.append(t.assign(scenario=case))
    with m.changes(spotcap=True):
        cases.append(scenarios(m,p,names).assign(scenario='new_spot_limits'))
    with m.changes(fund='stress'):
        cases.append(scenarios(m,p,names,lag=3,mult=2.).assign(scenario='joint_funding'))
    result=pd.concat(cases,ignore_index=True)
    export('stress.csv.gz',result)
    return result
def windows(m,p,daily=False):
    mode='days' if daily else 'months'
    names=tuple(p)
    dates=pd.date_range('2021-01-01','2025-01-01' if not daily else pd.Timestamp(CUTOFF)-pd.Timedelta(days=719),freq='D' if daily else 'MS')
    starts=m.idx.get_indexer(dates)
    rows=[]
    for k in names:
        for cap in (CAPS if not daily or k in BASIC else (100,)):
            for day,i in zip(dates,starts):
                v=simulate(m,p[k],(i,i+719),cap,mode='array')
                ret=(v[-1,0]/cap)**(365./720)-1.
                peak=np.maximum.accumulate(np.r_[cap,v[:,0]])[1:]
                rows.append(dict(name=k,cap=cap,start=day,cagr=ret,dd=(1.-v[:,0]/peak).max(),ruin=int(v[:,11].sum()),hit=int(((1.05*v[:,17]*5>=v[:,19])&(v[:,17]>0)).sum())))
        if daily:print('daily restart',k,flush=True)
    x=pd.DataFrame(rows)
    export(f'windows_{mode}.csv.gz',x)
    a=x.groupby(['name','cap']).agg(n=('start','size'),minimum=('cagr','min'),q1=('cagr',lambda v:v.quantile(.25)),median=('cagr','median'),
           q3=('cagr',lambda v:v.quantile(.75)),maximum=('cagr','max'),worst_dd=('dd','max'),loss=('cagr',lambda v:int(sum(v<=0))),
           pass50=('cagr',lambda v:int(sum(v>=.5))),ruin=('ruin','sum'),hit=('hit',lambda v:int(sum(v>0)))).reset_index()
    export(f'starts_{mode}.csv',a)
    return a
def decision(z,s,w):
    columns=['name','cap']
    table=w.set_index(columns).add_prefix('rolling_')
    for period in ['whole','late','post']:
        subset=z[z.period==period].set_index(columns)
        table=table.join(subset[['final','cagr','dd','stress','ruin','hit500','hit1131','hit2x500','hitall200','fund','cost','gross']].add_prefix(period+'_'))
        for scenario in ['joint','half','debit','min10','guard','joint_funding']:
            u=s[(s.scenario==scenario)&(s.period==period)].set_index(columns)
            table=table.join(u[['cagr','ruin','hit500']].add_prefix(scenario+'_'+period+'_'))
    a=table
    a['return_test']=(a.whole_cagr>=.5)&(a.late_cagr>=.5)&(a.rolling_median>=.5)
    a['survival_test']=(a.whole_dd<=.35)&(a.whole_ruin+a.late_ruin+a.rolling_ruin==0)&(a.whole_hit500+a.late_hit500+a.rolling_hit==0)
    a['friction_test']=(a.joint_whole_cagr>0)&(a.joint_late_cagr>0)
    a['screen']=a.return_test&a.survival_test&a.friction_test
    a['manager_primary']=a.index.get_level_values('name')=='focus'
    export('decision.csv',a.reset_index())
    print('preliminary screen:',list(a.index[a.screen]),flush=True)
def main():
    m,r,a,p=setup()
    save_signals(r,a)
    print('simulation',len(p),'portfolios',flush=True)
    results=compare(m,p)
    stress=stresses(m,p)
    monthly=windows(m,p)
    decision(results,stress,monthly)
    windows(m,p,daily=True)
if __name__=='__main__':main()
