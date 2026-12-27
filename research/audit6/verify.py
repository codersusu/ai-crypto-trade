"""Cross-check frozen tables and, when available, the main round-six results."""
from pathlib import Path
import sys
import pandas as pd,numpy as np
HERE=Path(__file__).resolve().parent
BASE=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else HERE.parents[1]
def read(n):return pd.read_csv(HERE/n)
keys=['name','period','cap']
def match(a,b):np.testing.assert_allclose(a,b,rtol=1.e-10,atol=1.e-7)
a=read('margins.csv').set_index(keys)
t=read('funding_cases.csv')
v=read('universes.csv')
f=read('spot_fees.csv').set_index(keys)
d=read('unit_pools.csv.gz')
assert len(a)==102 and a.index.is_unique and len(f)==len(a)
assert len(t)==len(a)*11 and not t.duplicated(keys+['case']).any()
assert len(v)==408 and not v.duplicated(keys+['case']).any()
match(a.net_funding,a.credits+a.debits)
match(a.long_credit+a.short_credit,a.credits)
match(a.cagr,t.query("case=='intact'").set_index(keys).cagr.reindex(a.index))
match(a.net_funding,t.query("case=='intact'").set_index(keys).fund.reindex(a.index))
match(a.cagr,f.base.reindex(a.index))
p=read('income.csv.gz').groupby(keys).agg(net=('net','sum'),p=('credit','sum'))
match(p.net,a.net_funding.reindex(p.index))
match(p.p,a.credits.reindex(p.index))
assert (a.credits>=0).all() and (a.debits<=0).all()
assert (a.tight_margin<=a.worst_margin+1.e-8).all()
assert (a.above50<=a.above10+1.e-8).all() and (a.above10<=a.credits+1.e-8).all()
old=v.query("case=='standard'").set_index(keys)
match(old.cagr,a.cagr.reindex(old.index))
fix=v.query("case=='unit_map'").copy()
fix['name']=fix.name.replace({'mix10_broadOnly':'mix10_ref','mix14_broadOnly':'mix_ref'})
fix=fix[fix.name.isin(['mix10_ref','mix_ref','mix_cap','mix_spread','mix_fast'])]
fix['name']+='_unit'
fix=fix.set_index(keys)
match(fix.cagr,a.cagr.reindex(fix.index))
assert len(d)==7200 and not d.duplicated(keys+['pool','case']).any()
match(d.query("case=='standard' and name=='flow_fast'").cagr,d.query("case=='unit_map' and name=='flow_fast'").cagr)
r=BASE/'results'/'round6'
if (r/'scenarios.csv').exists():
    s=pd.read_csv(r/'scenarios.csv').query("scenario=='base' and period in ['whole','late']").set_index(keys)
    subset=a.reset_index()
    subset['name']=subset.name.replace({'of14_broadOnly':'flow_ref','mix10_broadOnly':'mix10_ref','mix14_broadOnly':'mix_ref'})
    original=subset[subset.name.isin(['flow_ref','mix_ref','mix10_ref','mix_cap','mix_spread','mix_fast','flow_cap','flow_spread','flow_fast'])].set_index(keys)
    match(original.cagr,s.cagr.reindex(original.index))
if (r/'units_scenarios.csv').exists():
    s=pd.read_csv(r/'units_scenarios.csv').query("scenario=='base' and period in ['whole','late']").set_index(keys)
    subset=a.reset_index()
    subset=subset[subset.name.str.endswith('_unit')].copy()
    subset['name']=subset.name.str.removesuffix('_unit')
    original=subset.set_index(keys)
    match(original.cagr,s.cagr.reindex(original.index))
if (r/'subsets.csv.gz').exists():
    sub=pd.read_csv(r/'subsets.csv.gz').set_index(keys+['pool'])
    comp=d.query("case=='standard' and name not in ['mix_fast','flow_fast']").set_index(keys+['pool'])
    match(comp.cagr,sub.cagr.reindex(comp.index))
print('Passed',len(a),'accounts,',len(t),'funding paths,',len(v),'universe scenarios and',len(d),'paired subpool paths')
