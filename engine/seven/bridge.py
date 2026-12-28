"""Reproduce the previous unit-corrected comparator, then change one layer at a time."""
from suite import *
from factors import index_frame
from units6 import corrected as old_system
def differences(m,a,b):
    # Compare net exposure by ticker even if sparse row order changed.
    i,w=net((np.column_stack([a[0],b[0]]),np.column_stack([a[1],-b[1]])),1,m.n)
    l1=np.abs(w).sum(axis=1)
    return dict(changed_days=int((l1[m.idx>='2020-12-30']>1.e-9).sum()),max_target_l1=float(l1.max()))
def tie_changes(m,original,corrected):
    rows=[];paths=[]
    dates=pd.date_range('2021-01-01',pd.Timestamp(CUTOFF)-pd.Timedelta(days=719))
    starts=m.idx.get_indexer(dates)
    for k in BASIC+('funding','funding_relative'):
        info=differences(m,original[k],corrected[k])
        def replay(plan):
            return np.array([(simulate(m,plan,(i,i+719),100,mode='array')[-1,0]/100)**(365./720)-1 for i in starts])
        x=replay(original[k]);y=replay(corrected[k])
        diff=y-x
        rows.append(dict(name=k,cap=100,**info,starts=len(dates),old_median=np.median(x),new_median=np.median(y),
            affected=int((abs(diff)>1.e-9).sum()),old_pass=int((x>=.50).sum()),new_pass=int((y>=.50).sum()),
            smallest=diff.min(),largest=diff.max(),delta_median=np.median(diff)))
        paths.append(pd.DataFrame(dict(name=k,date=dates,old_cagr=x,new_cagr=y)))
    export('tie_changes.csv',rows)
    export('tie_starts.csv.gz',pd.concat(paths,ignore_index=True))
def main():
    old=Exchange('union')
    truth=csv(ROOT7/'results/round6/units_scenarios.csv').query("scenario=='base'").set_index(['name','cap','period'])
    original=old_system(old)
    compare={'core_broad':'mix_fast','flow_broad':'flow_fast','core_14broad':'mix_ref','flow_14broad':'flow_ref'}
    old.taker,=index_frame('flow.csv.gz',['taker'],old.idx,old.fc.columns)
    old.st,=index_frame('spot/agg.csv.gz',['taker'],old.idx,old.sc.columns)
    before=Research(old,check_basis=False,stable_ties=False)
    for k,j in compare.items():
        stats=differences(old,before.plans[k],original[j])
        print(k,'prior R6 targets',stats,flush=True)
        assert not stats['changed_days']
    keep=['core','flow','focus','fixed','funding','funding_relative',*compare]
    def old_plans(obj):
        a=Allocator(obj)
        return {k:v for k,v in {**obj.plans,'focus':combine(obj,a.allocate()),'fixed':combine(obj,fixed_table()['focus'])}.items() if k in keep}
    prior=old_plans(before)
    del original,before;gc.collect()
    m=Book()
    assert m.symbol==old.symbol and np.allclose(m.rules,old.rules)
    comp=[];base={}
    def calc(stage,plans,legacy=False):
        for k,pl in plans.items():
            ticks=differences(m,prior[k],pl)
            for period in SAMPLE:
                for cap in CAPS:
                    if legacy:
                        z=old.run(pl,1,SPANS[period],cap=cap)
                        base[k,period,cap]=z
                        if k in compare and (compare[k],cap,period) in truth.index:
                            target=truth.loc[compare[k],cap,period]
                            for metric in ['final','cagr','dd','stress','cost','fund','trades','skip','ruin']:
                                np.testing.assert_allclose(z[metric],target[metric],rtol=1.e-10,atol=1.e-7,err_msg=k+' '+metric)
                    else:z=simulate(m,pl,period,cap)
                    comp.append(dict(stage=stage,name=k,period=period,cap=cap,**ticks,
                              delta_cagr=z['cagr']-base[k,period,cap]['cagr'],**z))
        print('checked',stage,flush=True)
    calc('previous_inputs',prior,True)
    with m.changes(fund='old'):
        calc('reconciled_fills_prior_targets',prior)
        updated=old_plans(Research(m,check_basis=False,stable_ties=False))
        calc('reconciled_targets',updated)
    calc('hour_proxy',updated)
    original_r7=old_plans(Research(m,stable_ties=False))
    calc('basis_check',original_r7)
    current=old_plans(Research(m))
    calc('stable_ties',current)
    calc('luna2_optional',old_plans(Research(m,aliases='luna')))
    calc('drop_aliases',old_plans(Research(m,aliases=False)))
    export('data_bridge.csv',comp)
    tie_changes(m,original_r7,current)
if __name__=='__main__':main()
