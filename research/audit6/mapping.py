"""Diagnostic perturbations of the eligible list and missing spot pair mappings.
Replays order targets from scratch using the original daily contract size limits.
'survivors' deliberately uses future contract status to diagnose selection bias.
No strategy is selected on these comparisons.
"""
from pathlib import Path
import sys
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
if __name__=='__main__':
    BASE=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else HERE.parents[1]
    sys.path.insert(0,str(BASE/'engine'))
from round6 import target_plans,MAIN
from evaluate import CAPS,TEST,WINDOWS,Exchange,common,Universe,spot_model,signals,alloc,specs,replace,combine,flow,index_frame,IN
import pandas as pd,numpy as np
ALIASES=('1000SHIB','1000XEC','1000LUNC','1000PEPE','1000BONK','1000FLOKI')
def aliases(m,d):
    """Return (updated_common_factors, diagnostics). Preserve all original input objects."""
    gates,allow,raw=d
    new=dict(raw)
    for k in ('basis','spot'):new[k]=raw[k].copy()
    symbols=[x[4:] for x in ALIASES]
    sq,st=index_frame('spot/agg.csv.gz',['quote','taker'],m.idx,symbols)
    f=flow(st.where((st<=sq+1.e-6)&(st>=0)),sq,14)
    idx=m.fc.columns.get_indexer(ALIASES)
    assert (idx>=0).all() and (m.sc.columns.get_indexer(symbols)>=0).all()
    assert not np.isfinite(raw['basis'][:,idx]).any()
    assert not np.isfinite(raw['spot'][:,idx]).any()
    basis=m.fc.values[:,idx]/(m.sc[symbols].values*1000)-1
    # Retain exact ticker neutral handling before spot history exists.
    new['basis'][:,idx]=basis
    new['spot'][:,idx]=f.values
    coverage=[]
    sample=Universe(m,d,'top36')
    selected=np.zeros_like(allow)
    np.put_along_axis(selected,sample.ids,sample.ok,axis=1)
    for k,(j,sym) in enumerate(zip(idx,ALIASES)):
        b=basis[:,k]
        v=selected[:,j]&np.isfinite(b)&(m.idx>='2021-01-01')
        coverage.append(dict(contract=sym,spot=symbols[k],unit=1000,matched_close=np.isfinite(b).sum(),
             eligible=v.sum(),usable=(v&np.isfinite(f.values[:,k])).sum(),median_basis=np.nanmedian(b[v]) if v.any() else np.nan,
             max_abs_basis=np.nanmax(abs(b[v])) if v.any() else np.nan))
    return (gates,allow,new),coverage
def test():
    m=Exchange('union')
    sp,market=spot_model(m)
    d=common(m)
    d2,coverage=aliases(m,d)
    pd.DataFrame(coverage).to_csv(HERE/'aliases.csv',index=False)
    print(pd.DataFrame(coverage).to_string(index=False),flush=True)
    records=pd.concat([pd.read_csv(IN/s/'contracts.csv',na_filter=False).query('sample') for s in ('data','extra','third','fourth','fresh')])
    status=records.drop_duplicates('symbol').set_index('symbol').status.reindex(m.fc.columns)
    assert status.notna().all()
    live=(status=='TRADING').to_numpy()
    print('status',status.value_counts().to_dict(),flush=True)
    # Currency pairs differ from quantity restrictions. The execution engine is unmodified in every case.
    scenarios=[('standard',d,12,None),('unit_map',d2,12,None),
               ('scaled_threshold',d,120,None),('scaled_threshold',d,1200,None),('no_screen',d,None,None),
               ('survivors',d,12,live),('no_1000',d,12,~m.fc.columns.isin(ALIASES))]
    s=specs();ps={'of14':s['baseline'],'mix10':s['winner'],'mix14':replace(s['winner'],limit=.14)}
    rows=[];diag=[]
    for tag,data,lim,mask in scenarios:
        gates,allow,raw=data
        if lim!=12:allow=np.ones_like(allow) if lim is None else ((m.rules[m.s:,0]<=lim)&(m.fc.values*m.rules[m.s:,1]<=lim))
        u=Universe(m,(gates,allow,raw),'top36',mask)
        a,_=alloc(signals(m,u,market))
        plans={}
        for name,p in ps.items():
            leg=plans[name]=u.plan(p)
            plans[name+'_broadOnly']=combine(m,[leg]+sp,a['broadOnly'])
        new=target_plans(m,(gates,allow,raw),sp,market,subset=mask,extended=True)
        plans.update({k:new[k] for k in (*MAIN,'flow_fast','mix_fast')})
        for name,pl in plans.items():
            for period in TEST:
                for cap in CAPS:
                    if tag=='scaled_threshold' and cap*.12!=lim:continue
                    z,y,j=m.run(pl,1,WINDOWS[period],cap=cap,detail=True)
                    rows.append(dict(name=name,period=period,cap=cap,case=tag,**z))
                    if tag=='standard':
                        stop=j[j.kind==2].copy()
                        sf=stop.loc[stop.symbol.str.startswith('s.'),'symbol'].str[2:]
                        pf=stop.loc[stop.symbol.str.startswith('p.'),'symbol'].str[2:]
                        traded=j[j.symbol.str.startswith('p.')].symbol.str[2:].unique()
                        diag.append(dict(name=name,period=period,cap=cap,ntraded=len(traded),inactive=int((status.reindex(traded)!='TRADING').sum()),
                            forced_spot_count=len(sf),forced_perp_count=len(pf),forced_spot='|'.join(sf),forced_perp='|'.join(pf)))
    v=pd.DataFrame(rows)
    q=v[v.case=='standard'].set_index(['name','period','cap'])
    v['lift']=v.cagr-q.cagr.reindex(v.set_index(['name','period','cap']).index).values
    v.to_csv(HERE/'universes.csv',index=False)
    pd.DataFrame(diag).to_csv(HERE/'exits.csv',index=False)
    print(v.query("cap==100 or cap==1000").pivot(index=['name','period','cap'],columns='case',values='cagr').round(3).to_string())
if __name__=='__main__':test()
