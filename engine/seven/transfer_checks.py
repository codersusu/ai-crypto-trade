"""Secondary portability diagnostic for locked strategies, not a search over samples.
Every one of the same pools gets the same 49 starts, account size and stress scenarios.
"""
from suite import *
NAMES=BASIC+('focus_flow','fixed_flow')
def check_pool(m,plans,pool):
    assert set(NAMES)<=set(plans) and m.phase=='base'
    rows=[];gates=[]
    dates=pd.date_range('2021-01-01','2025-01-01',freq='MS')
    starts=m.idx.get_indexer(dates)
    assert len(starts)==49 and starts.min()>3
    for name in NAMES:
        outcomes=[]
        for date,d in zip(dates,starts):
            # One independent 720-day account path. No inherited positions.
            v=simulate(m,plans[name],(d,d+719),100,mode='array')
            nav=np.r_[100.,v[:,0]]
            r=dict(name=name,pool=pool,start=date,cagr=(nav[-1]/100.)**(365./720)-1.,
                   dd=1.-(nav/np.maximum.accumulate(nav)).min(),ruin=int(v[:,11].sum()),
                   hit=int(((v[:,17]>1.e-9)&(5.25*v[:,17]>=v[:,19])).sum()))
            outcomes.append(r)
        rows.extend(outcomes)
        x=pd.DataFrame(outcomes)
        gates.append(dict(name=name,pool=pool,cap=100,rolling_median=x.cagr.median(),rolling_min=x.cagr.min(),
              rolling_pass50=int((x.cagr>=.5).sum()),rolling_loss=int((x.cagr<=0).sum()),
              rolling_dd=x.dd.max(),rolling_ruin=x.ruin.sum(),rolling_hit=int((x.hit>0).sum())))
    for case in ('base','joint','half','debit','minus4'):
        with m.changes(fund=case if case not in ('base','joint') else 'base'):
            kw=dict(lag=3,mult=2.) if case=='joint' else {}
            for row in gates:
                for period in ('whole','late'):
                    z=simulate(m,plans[row['name']],period,100,**kw)
                    prefix=('' if case=='base' else case+'_')+period+'_'
                    keys=['cagr','dd','ruin','hit500','hit2x500'] if case=='base' else ['cagr']
                    row.update({prefix+k:z[k] for k in keys})
    assert m.phase=='base'
    a=pd.DataFrame(gates)
    a['return_test']=(a.whole_cagr>=.5)&(a.late_cagr>=.5)&(a.rolling_median>=.5)
    a['survival_test']=(a.whole_dd<=.35)&(a.whole_ruin+a.late_ruin+a.rolling_ruin==0)&(a.whole_hit500+a.late_hit500+a.rolling_hit==0)
    a['friction_test']=(a.joint_whole_cagr>0)&(a.joint_late_cagr>0)
    a['screen']=a.return_test&a.survival_test&a.friction_test
    # Descriptive stresses outside the screen. Do not mix them into the predeclared rule.
    a['half_both']=(a.half_whole_cagr>=.5)&(a.half_late_cagr>=.5)
    a['minus4_both']=(a.minus4_whole_cagr>=.5)&(a.minus4_late_cagr>=.5)
    return a,pd.DataFrame(rows)
def output(items,label):
    a=pd.concat([item[0] for item in items],ignore_index=True)
    b=pd.concat([item[1] for item in items],ignore_index=True)
    export(label+'_screens.csv',a)
    export(label+'_restarts.csv.gz',b)
    if label!='subset':return
    rows=[]
    for name,x in a.groupby('name'):
        assert len(x)==100
        rows.append(dict(name=name,pools=len(x),median_whole=x.whole_cagr.median(),median_late=x.late_cagr.median(),
             median_monthly=x.rolling_median.median(),median_half_whole=x.half_whole_cagr.median(),
             median_half_late=x.half_late_cagr.median(),median_no_credit_late=x.debit_late_cagr.median(),
             median_minus4_late=x.minus4_late_cagr.median(),both=((x.whole_cagr>=.5)&(x.late_cagr>=.5)).sum(),
             all_returns=x.return_test.sum(),survived=x.survival_test.sum(),friction=x.friction_test.sum(),
             screen=x.screen.sum(),also_half=(x.screen&x.half_both).sum(),also_minus4=(x.screen&x.minus4_both).sum(),
             joint_shock=((x.late_hit2x500>0)|(x.whole_hit2x500>0)).sum()))
    export('subset_gates.csv',rows)
