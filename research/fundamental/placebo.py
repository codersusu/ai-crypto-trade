"""Exploratory label-shuffle diagnostic. Not a significance or independence test."""
import sys
sys.dont_write_bytecode=True
from diagnose import panel
from study import HERE,BASE,CAP,PERIODS,Exchange
import numpy as np
import pandas as pd
import json

def main():
    m=Exchange('union')
    build=panel(m)(json.loads((BASE/'inputs/members.json').read_text())['union'])
    original=pd.read_csv(HERE/'results.csv').query("case=='standard' and lag==7 and name=='rank_stable'").set_index(['period','capital']).cagr
    rng=np.random.default_rng(20261227)
    records=[]
    for rep in range(101):
        perm=rng.permutation(m.n-m.s) if rep else np.arange(m.n-m.s)
        plan=build(.25,perm=perm)
        for period,dates in PERIODS.items():
            for capital in CAP:
                s=m.run(plan,1,dates,cap=capital)
                real=original.loc[period,capital]
                if not rep:assert abs(s['cagr']-real)<1.e-8
                else:records.append(dict(rep=rep,period=period,capital=capital,true_cagr=real,**s))
    out=pd.DataFrame(records)
    out.to_csv(HERE/'placebo.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    print(out.assign(higher=out.cagr>=out.true_cagr).groupby(['period','capital']).agg(median=('cagr','median'),real=('true_cagr','first'),higher=('higher','sum'),p90=('cagr',lambda q:q.quantile(.9))).round(4))
if __name__=='__main__':main()
