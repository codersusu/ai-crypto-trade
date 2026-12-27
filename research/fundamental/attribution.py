"""Exploratory funding, delay and concentration checks after inspecting the union result.
Attributed log growth exactly adds up across symbols. Exclusion re-runs are in diagnose.py.
"""
import sys
sys.dont_write_bytecode=True
from diagnose import panel
from study import HERE,BASE,CAP,PERIODS,Exchange
import numpy as np
import pandas as pd
import json

def decompose(m,y,j,capital):
    symbols=j.symbol.unique().tolist()
    ids=[m.symbol.index(t) for t in symbols]
    data=m.buf[:,m.idx.get_indexer(y.index)][:,:,ids]
    def pivot(d,col):
        return d.pivot(index='time',columns='symbol',values=col).reindex(index=y.index,columns=symbols)
    q=pivot(j.drop_duplicates(['time','symbol'],keep='last'),'position').ffill().fillna(0.).values
    prev=np.vstack([np.zeros((1,q.shape[1])),q[:-1]])
    value=data[1]*q
    fills=j.assign(payment=-j.units*j.price).groupby(['time','symbol'],as_index=False)[['payment','cost']].sum()
    price=np.diff(value,axis=0,prepend=0)+pivot(fills,'payment').fillna(0.).values
    fees=pivot(fills,'cost').fillna(0.).values
    funding=-np.where(data[0]>0,prev*data[5],0.)-q*data[6]
    np.testing.assert_allclose(funding.sum(1),y.funding,atol=1.e-7)
    inc=price-fees+funding
    np.testing.assert_allclose(inc.sum(1),np.diff(y.nav,prepend=capital),atol=1.e-7)
    lag=np.r_[capital,y.nav.values[:-1]]
    ret=y.nav.values/lag-1.
    scale=np.divide(np.log1p(ret),ret,out=np.ones(len(ret)),where=ret!=0)/lag
    contribution=inc.T@scale
    assert abs(contribution.sum()-np.log(y.nav.iloc[-1]/capital))<1.e-7
    a=pd.DataFrame(dict(symbol=symbols,price=price.sum(0),fees=fees.sum(0),funding=funding.sum(0),net=inc.sum(0),growth_log=contribution,funding_log=funding.T@scale))
    b=pd.DataFrame(dict(returns=ret,funding=y.funding,fees=y.fee,equity=y.nav)).groupby(y.index.year).agg({'returns':lambda x:(1.+x).prod()-1.,'funding':'sum','fees':'sum','equity':'last'})
    return a.sort_values('growth_log',ascending=False),b.rename_axis('year').reset_index()

def main():
    m=Exchange('union')
    build=panel(m)(json.loads((BASE/'inputs/members.json').read_text())['union'])
    original=m.buf[5:].copy()
    symbols=[];years=[];tests=[]
    for name,lam in [('flow',0.),('rank_stable',.25)]:
        plan=build(lam)
        for period,dates in PERIODS.items():
            for capital in CAP:
                info=dict(name=name,period=period,capital=capital)
                for case,rate,cost,lag in [('baseline',1.,1.,2),('half_funding',.5,1.,2),('zero_funding',0.,1.,2),('zero_double',0.,2.,2),('extra_delay',1.,1.,3)]:
                    m.buf[5:]=original*rate
                    s,y,j=m.run(plan,1,dates,lag=lag,cap=capital,mult=cost,detail=True)
                    tests.append(dict(**info,case=case,**s))
                    if case=='baseline':
                        a,b=decompose(m,y,j,capital)
                        symbols.append(a.assign(**info))
                        years.append(b.assign(**info))
    pd.concat(symbols).to_csv(HERE/'contributors.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    pd.concat(years).to_csv(HERE/'years.csv',index=False)
    r=pd.DataFrame(tests)
    r.to_csv(HERE/'funding.csv',index=False)
    print(r.query("capital==100 and period=='combined'")[['name','case','cagr','dd','fund','ruin']].round(4))
if __name__=='__main__':main()
