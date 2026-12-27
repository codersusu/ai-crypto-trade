"""Reconcile net liquidation value and funding from trades. Run closing-mark counterfactuals."""
from evaluate import *

def replay(m,cap,y,j):
    assert (j.loc[j.kind==1,'time']-j.loc[j.kind==1,'signal']).eq(pd.Timedelta(days=2)).all()
    def series(v):return v.groupby(j.time).sum().reindex(y.index,fill_value=0.).to_numpy()
    symbols=sorted(j.symbol.unique());ix=np.array([m.symbol.index(t) for t in symbols])
    row=m.idx.get_loc(y.index[0])
    def px(k):return m.buf[k,row:row+len(y)][:,ix]
    def panel(x):return x.groupby([j.time,j.symbol]).sum().unstack().reindex(index=y.index,columns=symbols).fillna(0.).values
    units=panel(j.units).cumsum(axis=0)
    units[np.abs(units)<m.rules[ix,1][None,:]*.0001]=0.
    prev=np.vstack([np.zeros((1,len(ix))),units[:-1]])
    mark=px(1);pos=units*mark
    f0=-prev*px(5)*(px(0)>0)
    f1=-units*px(6)
    f=f0+f1
    debits=series(j.units*j.price+j.cost)
    nav=cap+np.cumsum(f.sum(1)-debits)+pos.sum(1)
    np.testing.assert_allclose(nav,y.nav,atol=1.e-6,rtol=1.e-10)
    np.testing.assert_allclose(f.sum(1),y.funding,atol=1.e-6)
    np.testing.assert_allclose(series(j.cost.where(j.kind!=2,0)),y.fee,atol=1.e-6)
    np.testing.assert_allclose(np.maximum(-pos,0).sum(1),y.perp_short,atol=1.e-6)
    np.testing.assert_allclose(pos[:,ix<m.s].sum(1),y.spot,atol=1.e-6)
    pnl=np.diff(pos,axis=0,prepend=0)+f-panel(j.units*j.price+j.cost)
    np.testing.assert_allclose(pnl.sum(1),np.diff(nav,prepend=cap),atol=1.e-6)
    prior_mark=np.vstack([np.zeros((1,len(ix))),mark[:-1]])
    o=px(0);o=np.where(o>0,o,prior_mark*(ix>=m.s))
    atopen=prev*(o-prior_mark)+f0
    intraday=units*(mark-o)+f1
    long=np.where(prev>0,atopen,0)+np.where(units>0,intraday,0)
    short=np.where(prev<0,atopen,0)+np.where(units<0,intraday,0)
    h=pd.DataFrame(dict(spot=long[:,ix<m.s].sum(1),long=long[:,ix>=m.s].sum(1),short=short.sum(1),
        allfees=series(j.cost),funding=f.sum(1)),index=y.index)
    np.testing.assert_allclose(h.spot+h.long+h.short-h.allfees,np.diff(nav,prepend=cap),atol=1.e-6)
    bycoin=pd.DataFrame(dict(symbol=symbols,total=pnl.sum(0),funding=f.sum(0),long=long.sum(0),short=short.sum(0)))
    short1=np.maximum(-pos,0).max(1)
    margin=nav-y.spot.values-.05*(y.perp_long+y.perp_short).values
    shock=np.where(short1>0,margin/np.maximum(short1*1.05,1.e-12),np.inf)
    ix0=shock.argmin()
    info=dict(max_error=abs(nav-y.nav).max(),min_jump=shock.min(),date=y.index[ix0].date(),coin=symbols[pos[ix0].argmin()],
        hit300=(shock<=3).sum(),hit500=(shock<=5).sum(),hit1131=(shock<=11.31).sum(),days=len(y),
        max_short=(short1/nav).max(),top_total=bycoin.total.max(),top_symbol=bycoin.loc[bycoin.total.idxmax(),'symbol'],
        top_funding=bycoin.funding.max(),funding_symbol=bycoin.loc[bycoin.funding.idxmax(),'symbol'],**h.sum().to_dict())
    return info,bycoin,h

def paired(x,y):
    # Circular block bootstrap, fixed rules only. No correction for model search or non-stationarity.
    l=np.log(x).diff().dropna().to_numpy();v=np.log(y).diff().dropna().to_numpy()
    n=len(l);rng=np.random.default_rng(515);b=30
    def ann(r):return np.expm1(r.mean(axis=-1)*365)
    idx=(rng.integers(0,n,(2500,(n+b-1)//b,1))+np.arange(b)).reshape(2500,-1)[:,:n]%n
    diff=ann(l[idx])-ann(v[idx])
    return dict(delta=ann(l)-ann(v),lo=np.quantile(diff,.025),hi=np.quantile(diff,.975),portion=np.mean(diff>0))

def main():
    m=Exchange('union');d=common(m);sp,market=spot_model(m)
    plans=portfolios(m,d,sp,market,full=True)
    names=['baseline','winner','split','flow','spotMix_long','spotMix_short','ten','shortGuard']
    for k in ['baseline','winner']:
        names+=[k+'_'+v for v in ['dynamic','fixed','avg','rotate','lean','stable','s6','s8','mix','brake','linear']]
    risk=[];curves=[];parts=[];paired_rows=[];annual=[];transactions=[]
    for cap in CAPS:
        for period in TEST:
            paths={}
            for name in names:
                fields=dict(name=name,period=period,cap=cap)
                z,y,j=m.run(plans[name],1,WINDOWS[period],cap=cap,detail=True)
                if z['ruin']:
                    risk.append(dict(**fields,ruin=1));continue
                info,coins,legs=replay(m,cap,y,j)
                risk.append(dict(**fields,ruin=0,**info));parts.append(coins.assign(**fields))
                paths[name]=pd.Series(np.r_[cap,y.nav.values])
                curves.append(y.assign(**fields))
                if name in ['baseline','winner','winner_fixed','winner_dynamic','spotMix_long','winner_rotate']:
                    transactions.append(j.assign(**fields))
                prior=cap
                for year,g in y.groupby(y.index.year):
                    values=np.r_[prior,g.nav.to_numpy()]
                    annual.append(dict(**fields,year=year,start=prior,finish=values[-1],ret=values[-1]/prior-1,
                        dd=(1-values/np.maximum.accumulate(values)).max(),**legs.loc[g.index].sum().to_dict()))
                    prior=values[-1]
            pairs=[('winner','baseline'),('split','baseline'),('spotMix_long','baseline')]
            for k in ['baseline','winner']:
                pairs.extend([(k+'_dynamic',k+'_fixed'),(k+'_dynamic',k),(k+'_rotate',k+'_fixed'),(k+'_lean',k+'_mix')])
                if period=='late':pairs.append((k+'_dynamic',k+'_avg'))
            for a,b in pairs:
                if a in paths and b in paths:
                    paired_rows.append(dict(name=a,against=b,period=period,cap=cap,**paired(paths[a],paths[b])))
            print('replay',cap,period,flush=True)
    for k,c in dict(audit=risk,annual=annual,paired=paired_rows).items():pd.DataFrame(c).to_csv(OUT/(k+'.csv'),index=False)
    for k,c in dict(coins=parts,nav=curves,fills=transactions).items():
        pd.concat(c).to_csv(OUT/(k+'.csv.gz'),index=k=='nav',compression={'method':'gzip','compresslevel':3,'mtime':0})
if __name__=='__main__':main()
