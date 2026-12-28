"""One-at-a-time accounting checks against the pre-correction execution.
No target or ranking changes here. The old fractional approximation is never a primary result.
"""
from hourly import hourly_data, execution
from limits import execution_floor
from suite import *
def main():
    m,r,a,p=setup()
    results=[]
    def record(row,kind,old):
        z=dict(name=row.name,cap=row.cap,period=row.period,test=kind)
        for k in ['final','cagr','dd','trades','skip','ruin','hit500']:
            z['old_'+k]=old[k]
            z[k]=getattr(row,k)
        z['difference']=z['final']-z['old_final']
        z['delta_cagr']=z['cagr']-z['old_cagr']
        results.append(z)
    def prior(row,**opts):
        return simulate(m,p[row.name],row.period,row.cap,legacy_close=True,**opts)
    for row in csv(OUT7/'strategies.csv').itertuples():
        record(row,'daily',prior(row))
    t=csv(OUT7/'order_limits.csv.gz')
    for setting in ['no_lot','frictional_fractional']:
        with execution_floor(m,setting) as kw:
            m.rules[:,1]=np.minimum(m.rules[:,1],1.e-8)
            for row in t[t.condition==setting].itertuples():
                record(row,setting,prior(row,minorder=kw['minorder']))
    tape=hourly_data(m)
    with execution(m,tape):
        for row in csv(OUT7/'hour_scenarios.csv').itertuples():
            opt={'base':{},'thin':dict(participation=.00001),'joint':dict(lag=3,mult=2.)}[row.test]
            record(row,'hour_'+row.test,prior(row,tape=tape,**opt))
    q=pd.DataFrame(results)
    assert not q.duplicated(['name','cap','period','test']).any()
    export('close_precision.csv',q)
    print(q.assign(change=q.difference.abs()>1.e-6,absolute=q.delta_cagr.abs()).groupby('test').agg(
          accounts=('name','size'),changed=('change','sum'),largest_cagr_gap=('absolute','max')).to_string())
if __name__=='__main__':main()
