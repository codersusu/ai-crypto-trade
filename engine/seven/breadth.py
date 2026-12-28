"""Paired deletions of the existing breadth policy, for attribution only.
No dates, parameter values or decisions are selected with portfolio returns.
"""
from suite import *
def controls(r):
    # Hold the original gate and the same long-side and short-side rankings fixed.
    # Dropping the spot buys leaves the original short limits untouched.
    g=r.gate.astype(float)
    allocation=.4*g
    mean=pd.Series(allocation,index=r.idx).shift(2).loc[slice(*SPANS['dev'])].mean()
    out={}
    for k in ['core','flow']:
        def entry(label,p):out[k+'__'+label]=p
        entry('base',r.plans[k])
        entry('four_spot',r.plans[k+'_broad'])
        i,w=r.plans[k+'_broad']
        entry('four_cash',entry_cap(r.m,(i,np.where(i<r.m.s,0.,w))))
        for test,sp in [('six_spot','lowvol'),('six_cash','cash')]:
            budget=np.outer(1.-allocation,mix(0.))+np.outer(allocation,mix(1.,sp))
            entry(test,combine(r,budget,k))
        entry('six_constant',combine(r,mix(mean,'lowvol'),k))
    return out,mean
def main():
    m,r,a,p=setup()
    plans,frac=controls(r)
    rows=[]
    for label,q in plans.items():
        name,case=label.split('__')
        for period in SAMPLE:
            for cap in CAPS:
                v=simulate(m,q,period,cap,mode='array')
                tag=dict(name=name,period=period,cap=cap,case=case,dev_spot=frac)
                z=remetrics(v,cap)
                rows.append(dict(**tag,**z))
    export('breadth_attribution.csv',rows)
    # Give all the diagnostic deletions the same adverse conditions, including date dependence.
    tests=[]
    for case,kwargs in [('reference',{}),('half',{}),('joint',dict(lag=3,mult=2.))]:
        with m.changes(fund='half' if case=='half' else 'base'):
            tests.append(scenarios(m,plans,plans.keys(),caps=[100],**kwargs).assign(test=case))
    changed,_=controls(Research(m,pool='exclude4'))
    tests.append(scenarios(m,changed,changed.keys(),caps=[100]).assign(test='exclude4'))
    export('breadth_stress.csv',pd.concat(tests,ignore_index=True))
    idx=m.idx.get_loc('2021-01-01')
    paths=[]
    for k,q in plans.items():
        for i in range(idx,m.t-719):
            v=simulate(m,q,(i,i+719),100,mode='array')
            dd=(1.-v[:,0]/np.maximum.accumulate(np.r_[100.,v[:,0]])[1:]).max()
            paths.append(dict(name=k,date=m.idx[i],cagr=(v[-1,0]/100.)**(365./720)-1.,dd=dd,
                 ruin=int(v[:,11].sum()),hit=int(((1.05*v[:,17]*5>=v[:,19])&(v[:,17]>0)).sum())))
    export('breadth_starts.csv.gz',paths)
if __name__=='__main__':main()
