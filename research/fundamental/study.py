"""Descriptive supplementary tests with public DeFiLlama snapshots.
Run python3 study.py [path-to-research-root] from anywhere after input extraction.
The root contains engine/core.py, engine/sim.cpp and inputs/. No download or account.
"""
from pathlib import Path
import os,sys
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[key]='1'
sys.dont_write_bytecode=True
import numpy as np,pandas as pd
from global_signal import HERE,compute,supplied
BASE=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else HERE.parents[1]
sys.path.insert(0,str(BASE/'engine'))
from core import Exchange,prep
PERIODS={'early':('2023-01-01','2024-12-31'),'late':('2025-01-01','2026-12-26'),'combined':('2023-01-01','2026-12-26')}
CAP=(100,1000,10000)

def relative_rank(x):
    """Mean-centered midrank in [-1,1], neutral for unavailable or fewer than three coins."""
    n=x.notna().sum(axis=1)
    return ((x.rank(axis=1)-.5).div(n.where(n>=3),axis=0)*2-1)

def fundamental(metric,eligible,prices,lag,exprice=False):
    a=metric.reindex(index=prices.index,columns=prices.columns)
    ma=a.shift(lag).rolling(7).mean()
    changes=(ma/ma.shift(30)).where((ma>=1e7)&(ma.shift(30)>=1e7))
    if exprice:
        rolling=prices.shift(lag).rolling(7).mean()
        changes=changes/(rolling/rolling.shift(30))
    changes=changes.where(eligible)
    return relative_rank(changes).where(pd.Series(prices.index>='2023-01-01',index=prices.index),axis=0)

def orderflow(ex,components=False):
    mask=pd.read_csv(BASE/'inputs'/'flow.csv.gz',na_filter=False)
    mask['date']=pd.to_datetime(mask.time//86400000,unit='D')
    volume=ex.fq
    taker=mask.pivot(index='date',columns='symbol',values='taker').reindex_like(volume)
    taker=taker.where((taker>=0)&(taker<=volume+1.e-6))
    cv=(2*taker-volume).rolling(14).sum()/volume.rolling(14).sum()
    prior=volume.rolling(30).median()
    ok=(ex.fc.rolling(90).count()==90)&(prior>=5e6)&(volume>=1.25e6)&(ex.fr.rolling(7).count()==7)
    elig=prior.where(ok).rank(axis=1,ascending=False,method='first')<=36
    feasible=(ex.rules[ex.s:,0]<=12.)&(ex.fc.values*ex.rules[ex.s:,1]<=12.)
    rank=relative_rank(cv.where(elig&feasible))
    vol=ex.fc.pct_change(fill_method=None).rolling(21).std().clip(lower=.015)
    if components:return cv.values,prior.where(ok).values,feasible,vol.values
    return rank,vol

def raw_weights(scores,vol):
    x=scores.to_numpy()
    ok=np.isfinite(x).sum(axis=1)>=10
    longs=np.argsort(np.where(np.isfinite(x),x,-np.inf),axis=1,kind='stable')[:,-3:]
    shorts=np.argsort(np.where(np.isfinite(x),x,np.inf),axis=1,kind='stable')[:,:3]
    assert not ((longs[:,:,None]==shorts[:,None,:])&ok[:,None,None]).any()
    w=np.zeros_like(x)
    for ids,sign,cap in [(longs,1.,.22),(shorts,-1.,.14)]:
        inv=1/np.take_along_axis(vol.values,ids,axis=1)
        inv[~ok,:]=1.
        weights=sign*np.minimum(cap,.4*inv/inv.sum(axis=1,keepdims=True))*ok[:,None]
        np.put_along_axis(w,ids,weights,axis=1)
    assert np.isfinite(w).all() and (abs(w).sum(axis=1)<=.800001).all()
    return w

def smooth(a):
    return pd.DataFrame(a).rolling(7,min_periods=1).mean().values

def signals(ex,lag,chain,cv,vol,coverage):
    fp='score.csv' if lag==7 else 'score30.csv'
    signal=pd.read_csv(HERE/fp,index_col='date',parse_dates=['date']).score
    assert signal.index.equals(ex.idx) and signal.isin([-1,0,1]).all()
    if (HERE/'supply.csv.gz').exists():
        pd.testing.assert_series_equal(compute(supplied(),lag),signal,check_freq=False)
    raw=None
    if (HERE/'chains.csv.gz').exists():
        raw=pd.read_csv(HERE/'chains.csv.gz',parse_dates=['date'])
    ok=cv.notna()
    names=['stable','tvl','tvl_over_price']
    parts={}
    for name in names:
        v=chain.pivot(index='date',columns='symbol',values=name+str(lag)).reindex_like(ex.fc)
        u=relative_rank(v.where(ok))
        if raw is not None:
            orig='tvl' if name=='tvl_over_price' else name
            direct=raw.pivot(index='date',columns='symbol',values=orig)
            expected=fundamental(direct,ok,ex.fc,lag,name=='tvl_over_price')
            pd.testing.assert_frame_equal(u,expected)
        for period,(a,b) in PERIODS.items():
            n=u.loc[a:b].notna();m=ok.loc[a:b].values.sum()
            coverage.append(dict(lag=lag,metric=name,period=period,eligible=m,covered=n.values.sum(),symbols=n.any().sum(),avg_daily=n.sum(axis=1).mean(),days_under3=(n.sum(axis=1)<3).sum()))
        parts[name]=u.fillna(0.)
    parts['combo']=(parts['stable']+parts['tvl'])/2
    parts['negative']=-parts['combo']
    w=raw_weights(cv,vol)
    avg=smooth(w)
    yield 'flow','flow',avg
    # Coin-level overlays are applied before rolling. No re-allocation after trimming.
    for key,v in parts.items():
        yield 'rank_'+key,'flow',smooth(raw_weights(cv+.25*v,vol))
    adj=parts['combo'].values
    for label,mask in [('long',(w>0)&(adj<0)),('short',(w<0)&(adj>0)),('both',(w*adj<0))]:
        yield 'trim_'+label,'flow',smooth(w*np.where(mask,.5,1.))
    # Global supply overlays are contemporaneous portfolio decisions after smoothing.
    g=signal.values[:,None]
    yield 'tilt','flow',avg*np.where(g*avg<0,.5,1.)
    yield 'tilt_inverse','flow',avg*np.where(g*avg>0,.5,1.)
    yield 'half_on_contraction','flow',avg*np.where(g<0,.5,1.)
    # BTC overnight cash control, with daily target reset and real dust accounting.
    up=(ex.sc.BTC>ex.sc.BTC.shift(30)).values
    y=signal.values
    for name,hold in [('btc_trend',up),('btc_supply_only',y>0),('btc_filter',up&(y>=0)),('btc_confirm',up&(y>0))]:
        yield name,'btc_trend',hold.astype(float)[:,None]

def main():
    m=Exchange('union')
    cv,vol=orderflow(m)
    chain=pd.read_csv(HERE/'ordinal.csv.gz',parse_dates=['date'])
    records=[];coverage=[];change=[];trajectories=[]
    for lag in (7,30):
        reference={}
        for name,anchor,w in signals(m,lag,chain,cv,vol,coverage):
            if name==anchor:reference[anchor]=w.copy()
            diff=np.abs(w-reference[anchor]).sum(axis=1)
            ids,weights=prep(w)
            if anchor=='flow': ids[ids>=0]+=m.s
            else: ids[ids>=0]+=m.sc.columns.get_loc('BTC')
            plan=ids,weights
            for period,dates in PERIODS.items():
                lo,hi=m.idx.get_indexer(dates)-2
                d=diff[lo:hi+1]
                change.append(dict(name=name,period=period,lag=lag,effective_days=(d>1.e-8).sum(),mean_abs_change=d.mean()))
                for capital in CAP:
                    for case,cost in [('standard',1.),('double',2.)]:
                        if lag==30 and case=='double':continue
                        if lag==7 and case=='standard' and capital==100:
                            stats,y,j=m.run(plan,1,dates,cap=capital,mult=cost,detail=True)
                            trajectories.append(y[['nav','fee','funding','adverse','liquidated']].assign(period=period,name=name))
                            assert (j.loc[j.signal.notna(),'time']-j.loc[j.signal.notna(),'signal']==pd.Timedelta(days=2)).all()
                            if name=='flow' and period=='late':
                                assert abs(stats['final']-252.94161722575336)<1.e-6
                        else:stats=m.run(plan,1,dates,cap=capital,mult=cost)
                        records.append(dict(name=name,anchor=anchor,lag=lag,period=period,capital=capital,case=case,**stats))
        print('completed',lag,flush=True)
    t=pd.DataFrame(records)
    idx=['lag','period','capital','case','anchor']
    a=t[t.name==t.anchor][idx+['cagr','dd','stress','gross','ruin']].copy()
    f=t.merge(a,how='left',on=idx,suffixes=('','_ref'),validate='many_to_one')
    f['lift']=f.cagr-f.cagr_ref
    f['drawdown_saved']=f.dd_ref-f.dd
    f['stress_saved']=f.stress_ref-f.stress
    assert len(f)==432 and f.lift.notna().all()
    f.to_csv(HERE/'results.csv',index=False)
    pd.DataFrame(coverage).to_csv(HERE/'coverage.csv',index=False)
    pd.DataFrame(change).to_csv(HERE/'targets.csv',index=False)
    pd.concat(trajectories).to_csv(HERE/'paths.csv.gz',compression={'method':'gzip','mtime':0})
    print(f.query("capital==100 and lag==7 and case=='standard' and period=='late'")[['name','cagr','lift','dd','drawdown_saved','stress','gross','ruin']].round(4).to_string(index=False),flush=True)
if __name__=='__main__':main()
