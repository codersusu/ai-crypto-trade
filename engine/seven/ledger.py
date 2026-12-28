"""Audit fills without reading simulator funding planes. Signed lots are rebuilt from zero.
Price changes of retained, reduced and enlarged lots are counted exactly once.
"""
from suite import *
def event_slice(m,y,ix,pre,reduced,post,hourly):
    n=len(ix);start=m.idx.get_loc(y.index[0])
    mapping=np.full(m.n,-1,dtype='i')
    mapping[ix]=np.arange(n)
    j=mapping[m.s+m.contracts];ts=m.dates-start
    keep=(ts>=0)&(ts<len(y))&(j>=0)
    z=np.flatnonzero(keep);asset=j[z];t=ts[z];hours=m.hours[z]
    unit=post[t,asset]
    if hourly:
        unit[hours<=1]=pre[t[hours<=1],asset[hours<=1]]
        unit[hours==2]=reduced[t[hours==2],asset[hours==2]]
    else:unit[hours==0]=pre[t[hours==0],asset[hours==0]]
    keep=np.flatnonzero(unit!=0)
    src=z[keep];t=t[keep];asset=asset[keep];unit=unit[keep]
    a=m.fee[src];p=m.settle[src]
    val=-unit*p*a
    return pd.DataFrame(dict(index=t,asset=asset,hour=m.hours[src],quantity=unit,rate=a,estimate=m.est[src],price=p,amount=val))
def compare(x,y,msg,tol=2.e-6):
    u=np.asarray(x);v=np.asarray(y)
    np.testing.assert_allclose(u,v,atol=tol,rtol=1.e-10,err_msg=msg)
    return float(np.max(np.abs(u-v),initial=0.))
def check_orders(m,orders,tape=None,mult=1.):
    """Cross-check capacity from the 30 prior observations, not the precomputed trade plane."""
    reg=orders[orders.kind!=2]
    stamp=m.idx.get_indexer(reg.time)
    col=reg.id.to_numpy(dtype=int)
    assert stamp.min()>=30 and np.min(col)>=0
    spot=col<m.s
    amount=np.abs(reg.units.to_numpy())
    base=m.buf[0,stamp,col]
    history=np.empty((len(reg),30))
    low=np.empty(len(reg));high=np.empty(len(reg))
    for is_spot,df in [(True,m.sq),(False,m.fq)]:
        ix=spot==is_spot
        t=stamp[ix];assets=col[ix]-(0 if is_spot else m.s)
        history[ix,:]=df.to_numpy()[t[:,None]-np.arange(1,31),assets[:,None]]
        if is_spot:
            low[ix]=m.buf[3,t,assets]
            high[ix]=m.buf[4,t,assets]
        else:
            low[ix]=m.l.to_numpy()[t,assets]
            high[ix]=m.h.to_numpy()[t,assets]
    assert (np.isfinite(history).sum(axis=1)>=15).all()
    liquidity=np.minimum(history[:,0],np.nanmedian(history,axis=1))
    assert (liquidity>0.).all()
    compare(liquidity,m.buf[2,stamp,col],'prior-day liquidity')
    # Sum gross orders (including reversals). The cap is consumed at the open
    # reference price even when the fill itself is at a different hourly VWAP.
    _,groups=np.unique(stamp*m.n+col,return_inverse=True)
    spent=np.bincount(groups,weights=amount)[groups]
    participation=spent*base/liquidity
    assert (participation<=.0002+1.e-10).all()
    assert (spent<=m.rules[col,2]+m.rules[col,1]*.0001).all()
    prices=reg.price.to_numpy()
    outside=(prices>high*(1.+1.e-6))|(prices<low*(1.-1.e-6))
    assert np.isfinite(low+high).all() and (high>=low).all() and (low>0.).all()
    intraday=np.nan
    if tape is None:compare(prices,base,'daily open')
    else:
        row=(reg.session.to_numpy(dtype=int)-1)*2
        assert np.isin(row,[0,2]).all()
        compare(prices,tape[row,stamp,col],'VWAP')
        lim=tape[row+1,stamp,col]
        assert (lim>0).all() and (prices>0).all()
        intraday=float(np.max(amount/lim))
        assert intraday<=.0001+1.e-10
    rate=reg.cost.to_numpy()/(amount*prices)
    floor=mult*np.where(spot,.0018,.0012)
    assert ((rate>=floor-1.e-10)&(rate<=2.*floor+1.e-10)).all()
    return dict(max_participation=float(participation.max()),max_hour_ratio=intraday,
                outside_trade_bar=int(outside.sum()),max_fee_rate=float(rate.max()))
def close_estimate(nav,positions,spot,minimum,cap,mult):
    """Mark each day separately. This diagnostic cannot change the path or any order."""
    inventory=positions[:,spot]
    dust=np.where(inventory+1.e-8<minimum[None,spot],inventory,0.).sum(axis=1)
    salable=inventory.sum(axis=1)-dust
    contracts=abs(positions[:,~spot]).sum(axis=1)
    cost=mult*(.0036*salable+.0024*contracts)
    marked=nav-dust-cost
    assert (dust>=0.).all() and (cost>=-1.e-10).all() and (marked>0.).all()
    return dict(dust_days=int((dust>1.e-8).sum()),peak_dust_share=max(dust/nav),last_dust=dust[-1],
            last_exit_cost=cost[-1],exit_value=marked[-1],exit_cagr=(marked[-1]/cap)**(365./len(nav))-1.,
            exit_dd=max(1.-marked/np.maximum.accumulate(np.r_[cap,marked])[1:]))
def reconcile(m,plan,period,cap,y,j,hourly=False,lag=2,tape=None,mult=1.):
    assert y.nav.min()>0 and m.phase=='base', 'after a default the fill reconciliation ends'
    start=m.idx.get_loc(y.index[0])
    a,b=plan
    rows=len(y)
    sig=m.idx.get_indexer(y.index)-lag
    keep=y.decision.values>0
    use=a[sig][(b[sig]!=0)&keep[:,None]]
    ix=np.unique(np.r_[j.id.to_numpy(dtype='i'),use]).astype('i')
    n=len(ix)
    assert n>0
    tx=m.idx.get_indexer(j.time)-start
    asset=np.searchsorted(ix,j.id.to_numpy())
    signed=j.units.to_numpy()
    costs=j.cost.to_numpy()
    paid=signed*j.price.to_numpy()
    prior=(j.session<2).to_numpy()
    forced=(j.kind==2).to_numpy()
    regular=~forced
    assert (j.loc[regular,'time']-j.loc[regular,'signal']==pd.Timedelta(days=lag)).all()
    step=m.rules[ix,1]
    units_on_step=np.abs(signed/step[asset]-np.rint(signed/step[asset]))
    assert units_on_step.max(initial=0.)<.001
    required=np.maximum(5.,m.rules[ix[asset],0])
    exception=prior&(ix[asset]>=m.s)
    assert np.all((np.abs(paid)+1.e-7>=required)|exception|forced)
    assert hourly==(tape is not None)
    execution_audit=check_orders(m,j,tape,mult)
    def panel(t,ii,x):
        return np.bincount(t*n+ii,weights=x,minlength=rows*n).reshape(rows,n)
    def by_order(x):return panel(tx,asset,x)
    def panel_sum(t,v):return np.bincount(t,weights=v,minlength=rows)
    def snap(x):
        x[np.abs(x)<step[None,:]*.0001]=0.
        return x
    def lagged(x):return np.vstack([np.zeros((1,x.shape[1])),x[:-1]])
    spot=ix<m.s
    q=snap(by_order(signed).cumsum(axis=0))
    before=lagged(q)
    after_cut=snap(before+by_order(signed*prior))
    assert np.all(q[:,spot]>=0.)
    assert (np.abs(after_cut)<=np.abs(before)+step[None,:]*.0001).all()
    assert (after_cut*before>=0.).all()
    expected=np.where(prior,after_cut[tx,asset],q[tx,asset])
    error_units=float((np.abs(expected-j.position.values)/step[asset]).max(initial=0.))
    assert error_units<.001
    # Funding is rebuilt from the original schedule, contract by contract.
    events=event_slice(m,y,ix,before,after_cut,q,hourly)
    ti=events['index'].to_numpy();aj=events.asset.to_numpy()
    v=events.amount.to_numpy();long=events.quantity.to_numpy()>0
    f=panel(ti,aj,v)
    early=panel_sum(ti,v*(events.hour.to_numpy()==0))
    at1=panel_sum(ti,v*(events.hour.to_numpy()==1))
    at2=panel_sum(ti,v*(events.hour.to_numpy()==2))
    cf=panel_sum(tx,-paid-costs)
    cash=cap+(cf+f.sum(axis=1)).cumsum()
    opening_cash=np.r_[cap,cash[:-1]]+early
    # Forced removals are interleaved with settlements in the C++ loop.
    # Check post-settlement cash after every regular fill, including ones on those dates.
    running=np.cumsum(-paid-costs)-np.r_[0.,np.cumsum(cf)[:-1]][tx]+opening_cash[tx]
    if hourly:running+=at1[tx]+at2[tx]*(~prior)
    cash_error=compare(running[regular],j.cash.values[regular],'cash at fill',1.e-5)
    def market(i):return m.buf[i,start:start+rows][:,ix]
    mark=market(1);prev=lagged(mark)
    positions=q*mark
    nav=cash+positions.sum(axis=1)
    nav_error=compare(nav,y.nav,'portfolio net asset value')
    fund_error=compare(f.sum(axis=1),y.funding,'settlements')
    compare(panel_sum(tx,costs*regular),y.fee,'fees')
    compare(panel_sum(tx,np.abs(paid)*regular),y.turnover,'turnover')
    compare(positions[:,spot].sum(axis=1),y.spot,'spot positions')
    compare(np.minimum(positions,0.).sum(axis=1),-y.perp_short,'short')
    compare(np.maximum(positions[:,~spot],0.).sum(axis=1),y.perp_long,'long')
    price=positions-lagged(positions)-by_order(paid)
    cost=by_order(costs)
    pnl=price+f-cost
    compare(pnl.sum(axis=1),np.diff(nav,prepend=cap),'daily P&L')
    smaller=by_order((signed*prev[tx,asset]-paid)*prior)
    larger=by_order((signed*mark[tx,asset]-paid)*(~prior))
    retained=after_cut*(mark-prev)
    compare(smaller+retained+larger,price,'price decomposition')
    long_price=np.where(before>0,smaller+retained,0.)+np.where(q>0,larger,0.)
    short_price=price-long_price
    # The conservative daily envelope uses day-end quantities, excluding spot collateral.
    extreme=q*np.where(q>0,market(3),market(4))
    compare(cash+extreme.sum(axis=1),y.adverse,'intraday stress')
    compare(cash+extreme[:,~spot].sum(axis=1)-.05*np.abs(extreme[:,~spot]).sum(axis=1),y.slack,'margin slack')
    # Rebuild targets and compare to filled signed notionals before price drift.
    valid=(b[sig]!=0)&keep[:,None]
    target=panel(np.nonzero(valid)[0],np.searchsorted(ix,a[sig][valid]),b[sig][valid])
    compare(np.abs(target).sum(axis=1),y.target,'target budget')
    op=market(0)
    forced_cost=panel_sum(tx,costs*forced)
    open_mark=np.where((op<=0)&~spot,prev,op)
    eq=np.r_[cap,nav[:-1]]+(before*(open_mark-prev)).sum(axis=1)+early-forced_cost
    assert eq.min()>0.
    weights=q*op/eq[:,None]
    mismatch=np.abs(target-weights)
    missed=(target*q<=0.)&(np.abs(target)>1.e-10)
    desired=np.abs(target)*eq[:,None]
    minimum=np.maximum(5.,m.rules[ix,0])
    odd=(desired<minimum)&(desired>1.e-8)
    tiny=(desired+1.e-8<minimum)&(target<0.)
    exit_stats=close_estimate(nav,positions,spot,minimum,cap,mult)
    longs=panel(ti,aj,v*long)
    shorts=f-longs
    gross=panel(ti,aj,np.maximum(v,0))
    paid_funding=panel(ti,aj,np.maximum(-v,0))
    compare(gross-paid_funding,f,'credits less debits')
    credit=gross.sum()
    debit=paid_funding.sum()
    yearly_factor=365./len(y)
    prior_nav=np.r_[cap,nav[:-1]]
    coins=pd.DataFrame(dict(symbol=np.asarray(m.symbol)[ix],net=pnl.sum(axis=0),price=price.sum(axis=0),fee=cost.sum(axis=0),
             long_price=long_price.sum(axis=0),short_price=short_price.sum(axis=0),
             credit=gross.sum(axis=0),debit=paid_funding.sum(axis=0),long_fee=longs.sum(axis=0),short_fee=shorts.sum(axis=0),
             active=(q!=0).sum(axis=0),annual_contribution=(pnl/prior_nav[:,None]).sum(axis=0)*yearly_factor))
    coins=coins[(coins.active>0)|(coins.credit>0)|(coins.debit>0)|(coins.fee>0)]
    true_cost=cost.sum()
    long_in=v[(v>0)&long].sum();short_in=v[(v>0)&~long].sum()
    effective=events.estimate.to_numpy()
    top4=np.take(np.array([t[2:].rstrip('@') in ('LAB','BTW','EVAA','SIREN') for t in m.symbol])[ix],aj)
    _,counts=np.unique(np.asarray(m.symbol)[ix[aj[(v>0)]]],return_counts=True)
    fixed=np.where(q<0,-positions,0.).max(axis=1)
    room=nav-y.spot.values-.05*(y.perp_long.values+y.perp_short.values)
    jump=room/(1.05*np.maximum(fixed,1.e-12))
    h=jump.argmin()
    info=dict(final=nav[-1],error_nav=nav_error,error_cash=cash_error,error_fund=fund_error,error_lots=error_units,**execution_audit,
      trades=len(j),exit_count=int(forced.sum()),terminal_cost=forced_cost.sum(),cost_all=true_cost,**exit_stats,
      fills=int(regular.sum()),price_sum=price.sum(),spot_price=price[:,spot].sum(),
      long_price=long_price[:,~spot].sum(),short_price=short_price.sum(),recv=credit,pay=debit,net_fund=credit-debit,
      long_in=long_in,short_in=short_in,long_out=-v[(v<0)&long].sum(),short_out=-v[(v<0)&~long].sum(),
      receipts_4=v[(v>0)&top4].sum(),credit_top2=coins.credit.nlargest(2).sum(),credit_top5=coins.credit.nlargest(5).sum(),
      events=len(events),n_receipts=int((v>0).sum()),n_debits=int((v<0).sum()),receiving_names=len(counts),
      hour_proxies=int((effective==1).sum()),day_proxies=int((effective==2).sum()),fee_on_proxies=v[effective>0].sum(),
      large_negative_income=v[(v>0)&(events.rate.to_numpy()<=-.001)].sum(),
      best=v.max(initial=0.),worst=v.min(initial=0.),min_jump=jump[h] if fixed.max()>0. else np.nan,
      sensitive_date=y.index[h].date() if fixed.max()>0. else None,vulnerable=np.array(m.symbol)[ix[positions[h].argmin()]] if fixed.max()>0. else None,
      max_short=(fixed/nav).max(),excess=int((np.abs(weights).sum(axis=1)>1+1.e-6).sum()),
      target_gross=np.abs(target).sum(axis=1).mean(),actual_gross=np.abs(weights).sum(axis=1).mean(),
      target_long=np.where((target>0)&~spot,target,0.).sum(axis=1).mean(),actual_long=np.where((weights>0)&~spot,weights,0.).sum(axis=1).mean(),
      target_short=-np.minimum(target,0).sum(axis=1).mean(),actual_short=-np.minimum(weights,0).sum(axis=1).mean(),
      short_subminimum=np.where(tiny,-target,0.).sum(axis=1).mean(),
      short_empty_small=np.where(tiny&(q>=0.),-target,0.).sum(axis=1).mean(),
      short_empty=np.where((target<0.)&(q>=0.),-target,0.).sum(axis=1).mean(),
      no_short_days=int(((target<0.).any(axis=1)&(q>=0.).all(axis=1)).sum()),
      target_spot=target[:,spot].sum(axis=1).mean(),actual_spot=weights[:,spot].sum(axis=1).mean(),
      zero_or_opposite=np.where(missed,np.abs(target),0.).sum(axis=1).mean(),
      small_targets=np.where(odd,np.abs(target),0.).sum(axis=1).mean(),tracking=mismatch.sum(axis=1).mean(),
      holdings=np.count_nonzero(q,axis=1).mean(),desired_names=np.count_nonzero(target,axis=1).mean())
    compare(info['price_sum']+credit-debit-true_cost,nav[-1]-cap,'final components')
    events['symbol']=np.array(m.symbol)[ix[aj]]
    events['date']=y.index[ti]
    events['pct']=v/prior_nav[ti]
    events=events.drop(columns=['index','asset'])
    days=pd.DataFrame(dict(date=y.index,nav=nav,amount=price.sum(axis=1),long=long_price[:,~spot].sum(axis=1),short=short_price.sum(axis=1),
                    spot=price[:,spot].sum(axis=1),fee=cost.sum(axis=1),credit=gross.sum(axis=1),debit=paid_funding.sum(axis=1),
                    actual=np.abs(weights).sum(axis=1),target=np.abs(target).sum(axis=1),tracking=mismatch.sum(axis=1)))
    return info,coins,events,days
def main():
    m,r,a,p=setup()
    summaries=[];coin=[];extremes=[];paths=[];fees=[];skipped=[]
    keys=list(dict.fromkeys(SLEEVES+CROSS+('timing_only','cash_only','fixed60','core_14broad','fixed_positioning','fixed_spread')))
    for k in keys:
        for period in SAMPLE:
            for cap in (CAPS if k in BASIC else (100,)):
                tag=dict(name=k,cap=cap,period=period)
                s,y,j=simulate(m,p[k],period,cap,mode='full')
                if s['ruin'] or not len(j):
                    skipped.append(dict(**tag,dead=s['ruin'],orders=len(j)))
                    continue
                q,c,e,d=reconcile(m,p[k],period,cap,y,j)
                summaries.append(dict(**tag,**q))
                coin.append(c.assign(**tag))
                for field in ['amount','pct']:
                    extremes.append(pd.concat([e.nlargest(10,field),e.nsmallest(10,field)]).assign(field=field,**tag))
                if cap==100 and k in BASIC:
                    paths.append(d.assign(**tag))
                    if period in ('whole','late'):
                        fees.append(e.assign(**tag))
        print('cash checked',k,flush=True)
    export('accounting.csv',summaries)
    export('accounting_skipped.csv',pd.DataFrame(skipped,columns=['name','cap','period','dead','orders']))
    export('by_asset.csv.gz',pd.concat(coin,ignore_index=True))
    export('funding_tails.csv.gz',pd.concat(extremes,ignore_index=True))
    export('attribution.csv.gz',pd.concat(paths,ignore_index=True))
    # Do not publish a tick-level trade diary. Compact settlement summaries are derived here.
    books=pd.concat(fees,ignore_index=True)
    books['received']=books.amount.clip(lower=0)
    books['paid']=(-books.amount).clip(lower=0)
    books['long']=books.quantity>0
    books['size']=pd.cut(books.rate.abs(),[-1,.0001,.001,.005,.01,.05],labels=['0..1bp','1..10bp','10..50bp','50..100bp','>100bp'])
    agg=books.groupby(['name','cap','period','long','size','estimate'],observed=True).agg(n=('amount','size'),credit=('received','sum'),debit=('paid','sum'),net=('amount','sum')).reset_index()
    export('funding_sizes.csv',agg)
if __name__=='__main__':main()
