"""Exploratory paired 30-day circular blocks on the historical hourly-execution paths.
Fixed comparisons only. No correction for reused observations or regime changes.
"""
from pathlib import Path
import pandas as pd,numpy as np
here=Path(__file__).resolve().parent
pairs=[
 ('baseline_dynamic','baseline'),('winner_dynamic','baseline_dynamic'),
 ('wide_dynamic','baseline_dynamic'),('flow_spread','flow_cap'),('mix_spread','mix_cap'),
 ('flow_fast','flow_spread'),('mix_fast','mix_spread'),('units_mix10_ref','winner_dynamic'),
 ('units_mix_ref','wide_dynamic'),('units_mix_cap','mix_cap'),('units_mix_spread','mix_spread'),
 ('units_mix_fast','mix_fast')]
nav=pd.read_csv(here/'results'/'nav.csv.gz',usecols=['mode','name','cap','date','nav'])
summary=pd.read_csv(here/'summary.csv').set_index(['mode','name','cap'])
out=[]
for cap in (100,1000,10000):
    mode='prior1'
    y=nav[(nav.cap==cap)&(nav['mode']==mode)].pivot(index='date',columns='name',values='nav').sort_index()
    n=len(y);assert n==725 and (y>0).all().all()
    r=np.diff(np.log(y.values),axis=0,prepend=np.log(np.full((1,len(y.columns)),cap)))
    g=pd.Series(np.expm1(r.mean(0)*365),index=y.columns)
    rng=np.random.default_rng(610)
    b=30;starts=rng.integers(0,n,(2500,(n+b-1)//b,1))
    ix=(starts+np.arange(b)).reshape(2500,-1)[:,:n]%n
    vectors=pd.DataFrame({k:np.expm1(r[:,i][ix].mean(1)*365) for i,k in enumerate(y.columns)})
    for a,c in pairs:
        assert abs(float(summary.loc[mode,a,cap].cagr)-g[a])<1.e-10
        v=vectors[a]-vectors[c]
        excess=pd.Series(r[:,y.columns.get_loc(a)]-r[:,y.columns.get_loc(c)],index=y.index)
        out.append(dict(mode=mode,cap=cap,name=a,against=c,delta=g[a]-g[c],lo=v.quantile(.025),hi=v.quantile(.975),
            positive=(v>0).mean(),log_total=excess.sum(),top5_log=excess.nlargest(5).sum(),
            log_without_top5=excess.sum()-excess.nlargest(5).sum(),strongest_day=excess.idxmax()))
pd.DataFrame(out).to_csv(here/'paired.csv',index=False)
