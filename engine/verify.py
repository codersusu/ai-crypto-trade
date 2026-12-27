"""Offline cross-checks for the round 5 release. Does not connect to any exchange."""
from pathlib import Path
import numpy as np
import pandas as pd

root=Path(__file__).resolve().parents[1]
def read(name):return pd.read_csv(root/'results'/name)
def check():
    screen=read('screen.csv')
    grid=read('grid.csv.gz')
    managers=read('managers.csv')
    assert len(screen)==screen.id.nunique()==1370
    assert len(grid)==len(screen)*6 and set(grid.id)==set(screen.id)
    assert len(managers)==6*len(read('allocation_screen.csv'))==492
    z=read('scenarios.csv').query("case=='normal'").set_index(['name','cap','period'])
    a=read('audit.csv')
    assert len(a)==180 and a.ruin.sum()==0 and a.max_error.max()<1e-6
    yearly=read('annual.csv')
    np.testing.assert_allclose(yearly.finish-yearly.start,yearly.spot+yearly.long+yearly.short-yearly.allfees,atol=1.e-6)
    parts=yearly.groupby(['name','cap','period']).finish.last()
    np.testing.assert_allclose(z.final.reindex(parts.index),parts,atol=1e-6)
    pools=read('subsets.csv.gz')
    old=read('pure4.csv')
    # The source snapshot is local. The Git distribution carries just the benchmark.
    prior=root/'inputs'/'oldsummary.csv'
    if prior.exists():
        original=pd.read_csv(prior).query("name=='pure'").reset_index(drop=True)
        pd.testing.assert_frame_equal(original[list(old)],old,check_exact=False,atol=1.e-12,rtol=1.e-12)
    joined=pools.query("cap==100 and name=='baseline'").merge(old,on=['pool','period'],validate='one_to_one')
    assert len(joined)==208
    np.testing.assert_allclose(joined.cagr,joined.annual,atol=1.e-8)
    q=read('matched_subsets.csv.gz')
    assert len(q)==105*12*6
    for new,orig in [('of14','baseline'),('mix10','winner'),('of14_broadOnly','baseline_dynamic'),('mix10_broadOnly','winner_dynamic')]:
        x=q[(q.name==new)&(q.pool=='union')].set_index(['cap','period'])
        np.testing.assert_allclose(x.cagr,z.xs(orig,level="name").reindex(x.index).cagr,atol=1.e-8)
    rolling=read('rolling.csv.gz')
    assert rolling.groupby(['name','cap']).size().eq(49).all()
    assert len(read('matched_pairs.csv'))==78
    assert len(pd.read_csv(root/'research/options/summary.csv'))==294
    print('Passed: 1370 signals, 82 mandates, 180 trade reconciliations, 208 prior pool checks, rolling windows and paired pools')
if __name__=='__main__':check()
