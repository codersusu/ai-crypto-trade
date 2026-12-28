"""Two sequential execution hours with elapsed settlements, signal lag and explicit missing capacity."""
from ledger import *
HOURLY=list(dict.fromkeys(SLEEVES+BASIC+('positioning','switch','spread','cash_only','core_14','core_14broad','fixed60','timing_only','fixed_positioning')))
CHECK=('core','core_broad','focus','fixed','positioning','flow_broad','cash_only')
def hourly_data(m):
    tape=np.zeros((6,m.t,m.n),dtype='d')
    for k in (0,2):tape[k]=-1.
    for s,col in [('spot',m.sc.columns),('perp',m.fc.columns)]:
        keys=['symbol','time','slots','v0','v1','v2','px1','px2']
        src=[csv(DATA/('hours_'+s+'.csv.gz'),usecols=keys)]
        if s=='perp':src.append(csv(DATA/'edge_hours.csv.gz',usecols=keys))
        if (DATA/('add_hours_'+s+'.csv.gz')).exists():src.append(csv(DATA/('add_hours_'+s+'.csv.gz'),usecols=keys))
        if (CACHE/('session_'+s+'.csv')).exists():src.insert(0,csv(CACHE/('session_'+s+'.csv'),usecols=keys))
        if (CACHE/('tape_'+s+'.csv')).exists():src.insert(0,csv(CACHE/('tape_'+s+'.csv'),usecols=keys))
        frame=pd.concat([v for v in src if len(v)],ignore_index=True).drop_duplicates(['symbol','time'])
        frame=frame[frame.symbol.isin(col)]
        t=(frame.time.to_numpy()//DAY-m.idx[0].value//10**6//DAY).astype('i')
        j=col.get_indexer(frame.symbol)+(m.s if s=='perp' else 0)
        assert j.min()>=0 and t.min()>=0 and t.max()<m.t
        mask=frame.slots.to_numpy(dtype='i')
        for h in (1,2):
            valid=(mask&(3<<(h-1)))==(3<<(h-1))
            p=frame['px'+str(h)].to_numpy()
            vol=np.minimum(frame['v'+str(h-1)].to_numpy(),frame['v'+str(h)].to_numpy())
            tape[2*h-2,t,j]=np.where(valid,p,-1.)
            tape[2*h-1,t,j]=np.where(valid,vol,0.)
    assert np.isfinite(tape).all()
    return tape
@contextlib.contextmanager
def execution(m,tape):
    assert m.phase=='base'
    orig=m.buf[[6,8]].copy()
    try:
        # Only **symmetric** base settlements. 00:00 and 01:00 on old positions, 02:00 between the two fills.
        for h in (1,2):
            v=m.sum_event(np.where(m.hours==h,m.fee*m.settle,0.))
            tape[3+h,:,m.s:]=v
            for k in (6,8):m.buf[k,:,m.s:]-=v
        yield
    finally:
        m.buf[[6,8]]=orig
def raw_positions(m,j,y):
    # Rebuild from executions, including missing-contract exits.
    n=len(y);ix=np.unique(j.id.values);size=len(ix);first=m.idx.get_loc(y.index[0])
    d=m.idx.get_indexer(j.time)-first
    col=np.searchsorted(ix,j.id.to_numpy())
    signed=j.units.to_numpy()
    step=m.rules[ix,1]
    def group(sel):return np.bincount(d*size+col,weights=signed*sel,minlength=n*size).reshape(n,size)
    def clean(x):
        x[np.abs(x)<step[None,:]*.0001]=0.
        return x
    end=clean(np.cumsum(group(1.),axis=0))
    old=clean(np.vstack([np.zeros((1,size)),end[:-1]])+group(j.kind.to_numpy()==2))
    reduced=clean(old+group(j.session.to_numpy()==1))
    return ix,d,old,reduced,end
def gaps(m,plan,y,j,tape,lag):
    # Over-inclusive missing-data check. Rejections due to minimum notional do not necessarily call the tape.
    sig=m.idx.get_indexer(y.index)-lag
    i,w=plan
    intents=(w[sig]!=0)&y.decision.values.astype(bool)[:,None]
    t=sig[np.nonzero(intents)[0]]+lag;u=i[sig][intents]
    ix,d,pre,red,pos=raw_positions(m,j,y)
    a,b=np.nonzero(pre)
    t=np.r_[t,sig[a]+lag];u=np.r_[u,ix[b]]
    missing=((tape[0,t,u]<0)|(tape[2,t,u]<0))&(m.buf[0,t,u]>0)&(m.buf[2,t,u]>0)
    return set(zip(t[missing].tolist(),u[missing].tolist()))
def pack_risk(m,y,j):
    ix,d,pre,cut,pos=raw_positions(m,j,y)
    t,c=np.nonzero(((pre!=0)|(cut!=0)|(pos!=0))&(ix>=m.s))
    return set(zip((t+m.idx.get_loc(y.index[0])).tolist(),ix[c].tolist()))
def margin(m,cap,y,j,bounds,trace=None):
    # Examine both possible portfolios inside each fill hour. At the close of the hour the fill is complete.
    ix,d,pre,cut,pos=raw_positions(m,j,y)
    first=m.idx.get_loc(y.index[0]);days=len(y)
    t,c=np.nonzero(((pre!=0)|(pos!=0)|(cut!=0))&(ix>=m.s))
    global_j=ix[c];global_t=t+first
    uid=global_t*m.n+global_j
    keys,low,high=bounds
    a=np.searchsorted(keys,uid)
    assert a.max(initial=0)<len(keys) and (keys[a]==uid).all()
    lo=low[a];hi=high[a]
    missing=(lo<=0)|(hi<=0)
    lo=np.where(missing,m.buf[3,global_t,global_j,None],lo)
    hi=np.where(missing,m.buf[4,global_t,global_j,None],hi)
    assert (lo>0).all() and (hi>=lo).all()
    events=event_slice(m,y,ix,pre,cut,pos,True)
    ei=events['index'].to_numpy();eh=events.hour.to_numpy();ec=events.asset.to_numpy()
    # A directly observed settlement also constrains the risk envelope. No retroactive fill changes.
    p=events.price.to_numpy()
    ia=np.searchsorted(t*len(ix)+c,ei*len(ix)+ec)
    assert np.array_equal(ei,t[ia]) and np.array_equal(ec,c[ia])
    outside=(p>hi[ia,eh]*1.001)|(p<lo[ia,eh]*.999)
    hi[ia,eh]=np.maximum(p,hi[ia,eh])
    lo[ia,eh]=np.minimum(p,lo[ia,eh])
    income=np.bincount(ei*24+eh,weights=events.amount.to_numpy(),minlength=days*24).reshape(days,24)
    credit=np.bincount(ei*24+eh,weights=np.maximum(0.,events.amount.to_numpy()),minlength=days*24).reshape(days,24)
    flows=np.bincount(d*24+j.session.to_numpy(dtype='i'),weights=-(j.price*j.units+j.cost).values,minlength=days*24).reshape(days,24)
    cash=cap+(flows+income).cumsum().reshape(days,24)
    compare(cash[:,-1]+(pos*m.buf[1,first:first+days][:,ix]).sum(axis=1),y.nav,'hourly cash at close')
    def values(q,hr):
        z=q[t,c]
        return z*np.where(z>0,.95*lo[:,hr],1.05*hi[:,hr])
    def total(v):return np.bincount(t,weights=v,minlength=days)
    def top_two(v):
        # Per instrument, take the larger adverse short before or after a fill.
        # Remove one occurrence of the maximum, so a tie remains as a second position.
        largest=np.zeros(days)
        np.maximum.at(largest,t,v)
        which=np.full(days,len(t),dtype=int)
        ties=np.flatnonzero((largest[t]==v)&(v>0))
        np.minimum.at(which,t[ties],ties)
        rest=v.copy()
        rest[which[which<len(t)]]=0.
        second=np.zeros(days)
        np.maximum.at(second,t,rest)
        return largest,largest+second,np.r_[global_j,-1][which]
    slack=np.empty_like(cash)
    partial=np.empty_like(cash)
    top=np.empty_like(cash)
    pair=np.empty_like(cash)
    all_short=np.empty_like(cash)
    maximum=np.empty(cash.shape,dtype=int)
    extra_margin=np.empty_like(cash)
    active=np.empty_like(cash,dtype=bool)
    # Each reducing or opening session has at most one fill per asset. The independent
    # worst trade subset is a lower bound, even if orders cannot be filled in that sequence.
    x=np.searchsorted(ix,j.id.to_numpy())
    assert not j.duplicated(['time','session','id']).any()
    for h in range(24):
        now=pre if h==0 else cut if h==1 else pos
        v=values(now,h)
        slack[:,h]=cash[:,h]+total(v)
        partial[:,h]=slack[:,h]-credit[:,h]
        worst_sell=np.maximum(-v,0.)
        notional=np.where(v>0,v/.95,-v/1.05)
        active[:,h]=total(v!=0)>0
        if h in (1,2):
            previous=pre if h==1 else cut
            u=values(previous,h)
            before=cash[:,h]-flows[:,h]+total(u)
            slack[:,h]=np.minimum(slack[:,h],before)
            worst_sell=np.maximum(worst_sell,-u)
            notional=np.maximum(notional,np.where(u>0,u/.95,-u/1.05))
            active[:,h]|=total(u!=0)>0
            select=j.session.to_numpy()==h
            delta=np.zeros_like(pos)
            delta[d[select],x[select]]=-(j.price*j.units+j.cost).values[select]
            delta[t,c]+=v-u
            compare(before+delta.sum(axis=1),cash[:,h]+total(v),'partial fill bound')
            partial[:,h]=before+np.minimum(delta,0.).sum(axis=1)-credit[:,h]
        top[:,h],pair[:,h],maximum[:,h]=top_two(worst_sell)
        all_short[:,h]=total(worst_sell)
        extra_margin[:,h]=.05*total(notional)
    assert (top<=pair).all() and (pair<=all_short+1.e-7).all()
    # No derivatives means that zero residual collateral by itself does not imply a liquidation.
    assert (partial<=slack+1.e-6).all()
    slack[~active]=np.nan
    partial[~active]=np.nan
    rel=slack/np.r_[cap,y.nav.values[:-1]][:,None]
    lower=partial/np.r_[cap,y.nav.values[:-1]][:,None]
    if not active.any():return dict(bound_cells=0,uncovered=0,breach_hours=0,partial_breach=0,shock500=0)
    day,hour=np.unravel_index(np.nanargmin(rel),rel.shape)
    tight,clock=np.unravel_index(np.nanargmin(lower),lower.shape)
    critical=np.where(top>1.e-10,partial/np.maximum(top,1.e-10),np.inf)
    pair_risk=(pair>1.e-10)&(partial<=5.*pair)
    common_risk=(all_short>1.e-10)&(partial<=2.*all_short)
    margin10=partial<=extra_margin
    # top already includes 105% of the adverse short notional. Extra shock is relative to the hourly high.
    at=np.unravel_index(np.argmin(critical),critical.shape)
    if trace is not None:
        # Return, risk and exposure refer to this independently traded hourly portfolio.
        open_nav=np.r_[cap,y.nav.values[:-1]]
        mn=np.where(active,lower,np.inf).min(axis=1)
        ratio=np.where(active,critical,np.inf).min(axis=1)
        trace.append(pd.DataFrame(dict(date=y.index,nav=y.nav.values,day_ret=y.nav.values/open_nav-1.,
             long=y.perp_long.values/y.nav.values,short=y.perp_short.values/y.nav.values,spot=y.spot.values/y.nav.values,
             cost=y.fee.values,net_rate=y.funding.values,active_hours=active.sum(axis=1),
             min_room=np.where(np.isfinite(mn),mn,np.nan),jump_limit=np.where(np.isfinite(ratio),ratio,np.nan),
             breach=(partial<=0.).sum(axis=1),shock500=(critical<=5.).sum(axis=1),
             shock1131=(critical<=11.31).sum(axis=1),shock_pair=pair_risk.sum(axis=1),
             shock_all=common_risk.sum(axis=1),breach10=margin10.sum(axis=1))))
    return dict(bound_cells=missing.size,uncovered=int(missing.sum()),breach_hours=int((rel<=0.).sum()),
           outside=int(outside.sum()),active_hours=int(active.sum()),min_partial=float(lower[tight,clock]),
           partial_date=y.index[tight].date(),partial_hour=int(clock),partial_breach=int((partial<=0.).sum()),
           shock500=int((critical<=5.).sum()),shock_days500=int((critical<=5.).any(axis=1).sum()),
           shock_days1131=int((critical<=11.31).any(axis=1).sum()),shock_pair_days=int(pair_risk.any(axis=1).sum()),
           shock_all_days=int(common_risk.any(axis=1).sum()),breach10=int(margin10.sum()),
           most_exposed=m.symbol[maximum[at]] if maximum[at]>=0 else '',
           jump_limit=float(critical[at]) if np.isfinite(critical[at]) else np.nan,
           jump_date=y.index[at[0]].date() if np.isfinite(critical[at]) else None,jump_hour=int(at[1]) if np.isfinite(critical[at]) else None,
           min_slack=float(rel[day,hour]),date=y.index[day].date(),hour=int(hour),breach_days=int((rel<=0.).any(axis=1).sum()))
def recover_bounds(m,bounds):
    keys,lo,hi=bounds
    r=csv(CACHE/'session_marks.csv')
    names=pd.Index(m.symbol).get_indexer('p.'+r.symbol)
    day=m.idx.get_indexer(pd.to_datetime(r.time,unit='ms'))
    assert names.min()>=m.s and day.min()>=0 and not r.duplicated(['symbol','time','hour']).any()
    ids=day*m.n+names
    candidate=np.searchsorted(keys,ids).clip(max=len(keys)-1)
    hour=r.hour.values
    good=(keys[candidate]==ids)&(lo[candidate,hour]==0)
    i,h=candidate[good],hour[good]
    lo[i,h]=r.l.values[good];hi[i,h]=r.h.values[good]
    print('added missing marks',len(i),'remaining',int((lo==0).sum()),flush=True)
def simulate_all(probe=False):
    m,r,a,p=setup()
    tape=hourly_data(m)
    stats=[];trace=[];lacking=set();needed=set();daily=[]
    if not probe:
        with np.load(DATA/'bounds.npz') as b:
            bounds=b['keys'],b['lo'],b['hi']
            assert b['symbols'].tolist()==m.symbol
        recover_bounds(m,bounds)
    with execution(m,tape):
        for k in HOURLY:
            for period in SAMPLE:
                for cap in (CAPS if k in CHECK else (100,)):
                    for test,opt in [('base',{}),('joint',dict(lag=3,mult=2.)),('thin',dict(participation=.00001))]:
                        if test=='thin' and k not in BASIC:continue
                        if test=='joint' and k not in CHECK+('core_14','core_14broad'):continue
                        tag=dict(name=k,cap=cap,period=period,test=test)
                        z,y,j=simulate(m,p[k],period,cap,tape=tape,mode='full',**opt)
                        stats.append(dict(**tag,**z))
                        if not len(j) or z['ruin']:continue
                        if z['miss']:lacking.update(gaps(m,p[k],y,j,tape,opt.get('lag',2)))
                        if k not in CHECK or test=='thin':continue
                        if probe:
                            needed.update(pack_risk(m,y,j))
                        else:
                            h,c,e,d=reconcile(m,p[k],period,cap,y,j,hourly=True,lag=opt.get('lag',2),tape=tape,mult=opt.get('mult',1.))
                            save=cap==100 and test=='base'
                            info=margin(m,cap,y,j,bounds,daily if save else None)
                            if save:daily[-1]=daily[-1].assign(**tag)
                            trace.append(dict(**tag,**info,**h))
            print('executed hours',k,flush=True)
    if probe:
        for key,items in [('missing_bars',lacking),('required_marks',needed)]:
            export(key+'.csv',[dict(symbol=m.symbol[j],date=m.idx[i].date(),code=i*m.n+j) for i,j in sorted(items)] if items else pd.DataFrame(columns=['symbol','date','code']),CACHE)
        (CACHE/'contract_index.json').write_text(json.dumps(m.symbol))
        export('hour_dry.csv',stats,CACHE)
    else:
        export('hour_scenarios.csv',stats)
        export('hour_ledger.csv',trace)
        export('hour_risk_days.csv.gz',pd.concat(daily,ignore_index=True))
        if lacking:export('uncovered.csv',[dict(symbol=m.symbol[j],date=m.idx[i].date()) for i,j in sorted(lacking)])
    print('potential gaps',len(lacking),'missing order attempts',sum(t['miss'] for t in stats),'required mark days',len(needed))
if __name__=='__main__':simulate_all('--probe' in sys.argv)
