"""Freeze allocation formulas, budgets and past targets without invoking an account simulation."""
from allocator import *
import gc,json
FILES=['engine/core.py','engine/factors.py','engine/sim.cpp','engine/round6.py']+['engine/seven/'+q+'.py' for q in ['book','strategies','allocator','simulate','freeze']]
def sources():
    return {f:hashlib.sha256((ROOT7/f).read_bytes()).hexdigest() for f in FILES}
def frozen(r,a,plans,n,styles):
    out={k:pin(v,n) for k,v in plans.items()}
    for k,v in [('scores',a.scores),('signals',r.indicators.drop(columns='market'))]+[('budget_'+k,a.allocate(k)) for k in styles]:
        out[k]=digest(v.values[:n].astype(float))
    return out
def main(draft=False):
    styles=tuple(k for k in DYNAMIC if not draft or k!='positioning')
    dest=CACHE if draft else OUT7
    facts={};table=None
    for date in ['2023-12-31','2024-12-31',CUTOFF]:
        r=Research(Book(through=date))
        m=r.m
        a=Allocator(r,use_oi=not draft)
        fixed={k:dev_mean(a.allocate(k)) for k in styles}
        if table is None:
            table=pd.DataFrame.from_dict(fixed,orient='index',columns=KEYS).rename_axis('rule').reset_index()
            export('budgets.csv',table,dest)
            # Round-trip through disk so all later uses have the same float precision.
            table=csv(dest/'budgets.csv').set_index('rule')
        for k in styles:np.testing.assert_allclose(fixed[k],table.loc[k],atol=1.e-12,rtol=0.)
        plans={**r.plans,**a.plans({k:table.loc[k].values for k in styles},styles)}
        for earlier,(n,hashes) in facts.items():
            obj=frozen(r,a,plans,n,styles)
            diff=[k for k in obj if obj[k]!=hashes[k]]
            assert not diff,(date,earlier,diff)
        facts[date]=(m.t,frozen(r,a,plans,m.t,styles))
        print(date,'through',len(facts[date][1]),'checked',flush=True)
        del m,r,a,plans;gc.collect()
    (dest/'lock.json').write_text(json.dumps(dict(programs=sources(),plans=facts),indent=2)+'\n')
def confirm(r,a,plans):
    facts=json.loads((OUT7/'lock.json').read_text())
    assert sources()==facts['programs']
    for n,hashes in facts['plans'].values():
        assert frozen(r,a,plans,n,DYNAMIC)==hashes
if __name__=='__main__':main('--draft' in sys.argv)
