"""Diagnostic after viewing venue results. Place alongside replay.py. Not for strategy selection.
Remove LAB alone or the previously flagged group (BTW, EVAA, LAB, SIREN)
from initial perpetual eligibility on both exchanges. Keep spot baskets and manager
logic unchanged. Case 'both' adds one day to the delay and doubles friction.
"""
from pathlib import Path
import sys
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
if not (HERE/'replay.py').exists():sys.path.insert(0,str(HERE.parent))
from replay import Bybit,Exchange,PERIOD,CAPITAL,make,select,np,pd
NAMES=['flow_ls','flow_ref','flow_fast','flow_spread']
VENUES=['pair_bn_240','pair_by_240','pair_bn_492','pair_by_492','local_492']
def run():
    b=Exchange('union');x=Bybit(b.idx)
    records=[]
    for group,names in [('base',[]),('exLAB',['LAB']),('exFour',['BTW','EVAA','LAB','SIREN'])]:
        def remove(m,liq,allowed,cv,st,spot_liq,tag,diagnostics):
            l=liq.copy()
            l.loc[:,l.columns.isin(names)]=np.nan
            q=make(m,l,allowed,cv,st,spot_liq,tag,diagnostics)
            return {k:q[k] for k in NAMES}
        modules,_=select(b,x,builder=remove)
        for venue in VENUES:
            m,plans=modules[venue]
            for rule,pl in plans.items():
                for cap in CAPITAL:
                    for case,extra in [('normal',{}),('both',dict(mult=2.,lag=3))]:
                        stats=m.run(pl,1,PERIOD,cap=cap,**extra)
                        records.append(dict(group=group,venue=venue,rule=rule,cap=cap,case=case,**stats))
        print(group,flush=True)
    t=pd.DataFrame(records)
    assert len(t)==360
    source=HERE if (HERE/'results.csv').exists() else HERE.parent
    prior=pd.read_csv(source/'results.csv')
    keys=['venue','rule','cap','case']
    base=t[t.group=='base'].set_index(keys)
    match=prior.set_index(keys).reindex(base.index)
    np.testing.assert_allclose(base.cagr,match.cagr,atol=1.e-9)
    t['delta']=t.cagr-base.cagr.reindex(t.set_index(keys).index).values
    t.to_csv(HERE/'pair_tail.csv',index=False)
    print(t.query('cap==100').pivot(index=['venue','rule'],columns=['group','case'],values='cagr').round(4).to_string())
if __name__=='__main__':run()
