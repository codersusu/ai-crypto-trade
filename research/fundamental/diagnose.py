"""Follow-up checks, added AFTER inspecting the initial overlay results.
Requires the same simulation engine, frozen members.json and oldsummary.csv.
Random subpools overlap extensively. They measure sensitivity, not significance.
"""
import sys
sys.dont_write_bytecode=True
from study import HERE,BASE,CAP,PERIODS,Exchange,prep,raw_weights,relative_rank,orderflow,smooth
import json
import pandas as pd
import numpy as np

def panel(m):
    cv,prior,feas,vol=orderflow(m,components=True)
    byvol=np.argsort(-prior,axis=1,kind='stable')
    data=pd.read_csv(HERE/'ordinal.csv.gz',parse_dates=['date'])
    changes=data.pivot(index='date',columns='symbol',values='stable7').reindex_like(m.fc)
    ns=m.n-m.s
    valid=np.isfinite(np.take_along_axis(prior,byvol,axis=1))
    def select(members):
        use=valid&m.fc.columns.isin(members)[byvol]
        subset=np.where(use&(use.cumsum(axis=1)<=36),byvol,ns)
        ids=np.sort(subset,axis=1)[:,:36]
        good=ids<ns
        def sub(a):return np.take_along_axis(a,np.minimum(ns-1,ids),axis=1)
        tradable=good&sub(feas)&np.isfinite(sub(cv))
        rank=lambda a:relative_rank(pd.DataFrame(np.where(tradable,sub(a),np.nan)))
        flow=rank(cv); covered=rank(changes.values)
        stable=covered.fillna(0.)
        volatility=pd.DataFrame(sub(vol))
        def build(lam,side='both',shortcap=.14,perm=None):
            signal=stable
            if perm is not None:
                # A fixed random order over symbols induces a permutation on each
                # day's covered contracts. Preserve availability and exact ranks.
                marked=covered.notna().values
                source=np.argsort(np.where(marked,ids,ns),axis=1,kind='stable')
                dest=np.argsort(np.where(marked,sub(np.broadcast_to(perm,(m.t,ns))),ns),axis=1,kind='stable')
                signal=np.zeros_like(stable.values)
                np.put_along_axis(signal,dest,np.take_along_axis(stable.values,source,axis=1),axis=1)
                assert np.all(signal[~marked]==0)
                assert np.array_equal(np.sort(signal,axis=1),np.sort(stable.values,axis=1))
            w=raw_weights(flow+lam*signal,volatility)
            if side!='both':
                ref=raw_weights(flow,volatility)
                w=(np.maximum(w,0)+np.minimum(ref,0)) if side=='long' else (np.maximum(ref,0)+np.minimum(w,0))
            w=w.clip(min=-shortcap)
            u=np.zeros((m.t,ns+1))
            np.put_along_axis(u,ids,w,axis=1)
            ids2,v=prep(smooth(u[:,:ns]))
            ids2[ids2>=0]+=m.s
            return ids2,v
        return build
    return select

def tail(m,y,j):
    q=j.drop_duplicates(['time','symbol'],keep='last').pivot(index='time',columns='symbol',values='position').reindex(y.index).ffill().fillna(0.)
    mark=m.buf[1,m.idx.get_indexer(y.index)][:,[m.symbol.index(t) for t in q.columns]]
    values=q.values*mark
    np.testing.assert_allclose(-np.minimum(0.,values).sum(1),y.perp_short,atol=1.e-6)
    maxshort=-np.minimum(values,0.).min(axis=1)
    margin=y.nav.values-.05*(y.perp_long+y.perp_short).values
    threshold=margin/np.maximum(maxshort*1.05,1.e-12)
    return dict(max_short_frac=(maxshort/y.nav.values).max(),min_jump=threshold.min(),jump_coin=q.columns[values[threshold.argmin()].argmin()],jump_day=y.index[threshold.argmin()].date(),hit300=(threshold<=3.).sum(),hit500=(threshold<=5.).sum(),hit1000=(threshold<=10.).sum())

def main():
    m=Exchange('union')
    select=panel(m)
    pools=json.loads((BASE/'inputs/members.json').read_text())
    old=pd.read_csv(BASE/'inputs/oldsummary.csv').query("name=='pure' and period=='late'").set_index('pool').annual
    union=pd.read_csv(HERE/'results.csv').query("case=='standard' and lag==7").set_index(['name','period','capital']).cagr
    logs=[];diag=[]
    for pool,members in pools.items():
        build=select(members)
        for name,lam in [('flow',0.),('rank_stable',.25)]:
            plan=build(lam)
            for period,dates in PERIODS.items():
                for capital in CAP:
                    stats=m.run(plan,1,dates,cap=capital)
                    if pool=='union': assert abs(union.loc[name,period,capital]-stats['cagr'])<1.e-8
                    if period=='late' and name=='flow' and capital==100:
                        assert abs(old[pool]-stats['cagr'])<1.e-8,(pool,old[pool],stats)
                    logs.append(dict(pool=pool,name=name,period=period,capital=capital,**stats))
        if pool.endswith('9'):print('done',pool,flush=True)
    chk=pd.DataFrame(logs)
    q=chk.query("name=='flow'").set_index(['pool','period','capital']).cagr
    chk['lift']=chk.cagr-chk.set_index(['pool','period','capital']).index.map(q).to_numpy()
    chk.to_csv(HERE/'draws.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    r=chk[chk.pool.str.startswith('draw')].copy()
    a=r.assign(win=r.lift>0.,hit50=r.cagr>=.5).groupby(['name','period','capital']).agg(median=('cagr','median'),p10=('cagr',lambda v:v.quantile(.1)),lift=('lift','median'),win=('win','sum'),hit50=('hit50','sum'),dd=('dd','median'),maxdd=('dd','max'),ruin=('ruin','sum'))
    a.to_csv(HERE/'draw_summary.csv')
    print(a.round(3))
    variants=[('flow',0.,'both',.14),('stable',.25,'both',.14),('half',.125,'both',.14),('twice',.5,'both',.14),('reverse',-.25,'both',.14),('long',.25,'long',.14),('short',.25,'short',.14),('cap10',.25,'both',.10),('cap06',.25,'both',.06)]
    for label,remove in [('union',[]),('exSIREN',['SIREN']),('exBNB',['BNB']),('exSOL',['SOL']),('exTRX',['TRX']),('exETH',['ETH'])]:
        build=select([x for x in pools['union'] if x not in remove])
        for name,lam,side,cap in (variants if not remove else variants[:2]):
            plan=build(lam,side,cap)
            for period,dates in PERIODS.items():
                for capital in CAP:
                    s,y,j=m.run(plan,1,dates,cap=capital,detail=True)
                    diag.append(dict(pool=label,name=name,period=period,capital=capital,**s,**tail(m,y,j)))
    pd.DataFrame(diag).to_csv(HERE/'tail.csv',index=False)
if __name__=='__main__':main()
