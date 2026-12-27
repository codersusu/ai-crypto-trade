"""All 720-day cohorts in the same range as the monthly test; descriptive only."""
from units6 import *
def study():
    m=Exchange('union')
    sp,market=spot_model(m)
    d=common(m); adj,_=aliases(m,d)
    dates=pd.date_range('2021-01-01','2025-01-01',freq='D')
    ix=m.idx.get_indexer(dates)
    rows=[]
    for phase,data,names in [('raw',d,REFERENCES+MAIN+('flow_fast','mix_fast')),
                              ('units',adj,('mix10_ref','mix_ref','mix_spread','mix_cap','mix_fast'))]:
        plans=target_plans(m,data,sp,market)
        compare=pd.read_csv(R6/(('units_' if phase=='units' else '')+'windows.csv.gz')).query('cap==100').set_index(['name','start']).sort_index()
        for name in names:
            pl=plans[name]
            for i,day in zip(ix,dates):
                z=m.run(pl,1,(i,i+719),cap=100)
                if day.day==1:
                    np.testing.assert_allclose(z['cagr'],compare.loc[(name,str(day.date())),'cagr'],atol=1.e-7)
                rows.append(dict(panel=phase,name=name,date=day.date(),cagr=z['cagr'],dd=z['dd'],ruin=z['ruin']))
            print(phase,name,flush=True)
    t=pd.DataFrame(rows)
    t.to_csv(R6/'daily_starts.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    t['pass50']=t.cagr>=.5
    t.groupby(['panel','name']).agg(n=('cagr','size'),minimum=('cagr','min'),p10=('cagr',lambda v:v.quantile(.1)),
        median=('cagr','median'),p90=('cagr',lambda v:v.quantile(.9)),pass50=('pass50','mean'),worstdd=('dd','max'),dead=('ruin','sum')).to_csv(R6/'daily_summary.csv')
if __name__=='__main__':study()
