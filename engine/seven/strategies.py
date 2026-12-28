"""Cross-section, directional, reversal, carry and spot sleeves. No performance inputs."""
from book import *
from round6 import weak_order,book
SLEEVES=('core','trend','momentum','reversal','funding','lowvol','bitcoin','bear')
OTHER=SLEEVES[1:]
UNITS=('1000SHIB','1000XEC','1000LUNC','1000PEPE','1000BONK','1000FLOKI')
def crosswalk(m,aliases=True):
    tickers=m.fc.columns.str.rstrip('@')
    scale=np.array([1000. if x in UNITS and aliases else 1. for x in tickers])
    spot=[x[4:] if a==1000 else x for x,a in zip(tickers,scale)]
    # Special LUNA2 mapping is tested only as a separate audit.
    if aliases=='luna':spot=['LUNA' if x=='LUNA2' else x for x in spot]
    ids=m.sc.columns.get_indexer(spot)
    return ids,scale
def map_spot(m,f,aliases=True):
    ix,units=crosswalk(m,aliases)
    data=f.to_numpy()[:,ix].copy()
    data[:,ix<0]=np.nan
    return pd.DataFrame(data,index=m.idx,columns=m.fc.columns)
def matches(m,aliases=True):
    ids,scale=crosswalk(m,aliases)
    spot=map_spot(m,m.sc,aliases)*scale
    return ids,scale,spot,(m.fc/spot-1.)
def top(m,kind='base'):
    p=m.fc;q=m.fq;med=q.rolling(30).median()
    age,threshold=(180,1e7) if kind=='mature' else (90,5e6)
    gate=(p.rolling(age).count()==age)&(med>=threshold)&(q>=1.25e6)&(m.fr.rolling(7).count()==7)
    size=(m.rules[m.s:,0]<=12.)&(m.fc*m.rules[m.s:,1]<=12.)
    return med.where(gate),size
def spot_liquid(m):
    q=m.sq;liq=q.rolling(30).median()
    return liq.where((m.sc.rolling(90).count()==90)&(liq>=2.e6)&(q>=5.e5))
def flows(m,taker=None):
    if taker is None:taker=m.taker
    return flow(taker.where((taker>=0)&(taker<=m.fq+1e-6)),m.fq,14)
def spot_flows(m,aliases=True):
    return map_spot(m,flow(m.st.where((m.st>=0)&(m.st<=m.sq+1e-6)),m.sq,14),aliases)
def on_panel(x,base):return x.reindex(index=base.index,columns=base.columns)
def align(x,m):
    return on_panel(x,m.fc)
def masked(values,ok):
    return np.where(ok,values,np.nan)
def mean_by_day(v):
    count=np.isfinite(v).sum(axis=1)
    return np.nansum(v,axis=1)/np.maximum(count,1)
def rank_cov(x,y):
    # Cross-sectional rank correlation over the current eligible set on two non-overlapping windows.
    ok=np.isfinite(x)&np.isfinite(y)
    a=rank(masked(x,ok));b=rank(masked(y,ok))
    num=np.nansum(a*b,axis=1)
    den=np.sqrt(np.nansum(a*a,axis=1)*np.nansum(b*b,axis=1))
    return np.where((ok.sum(axis=1)>=10)&(den>0),num/np.maximum(den,1.e-12),np.nan)
def qpair(frame,ok,ids,num,span,m,positive=False):
    """Fixed 6 + 6 equal-size targets. A matched count prevents an accidental directional mandate."""
    mask=ok&np.isfinite(frame)
    pos=np.argsort(np.where(mask,-frame,np.inf),axis=1,kind='stable')[:,:num]
    neg=np.argsort(np.where(mask,frame,np.inf),axis=1,kind='stable')[:,:num]
    lhs=col(frame,pos);rhs=col(frame,neg)
    good=(lhs>rhs)&(mask.sum(axis=1)>=2*num)[:,None]
    if positive:good&=(lhs>0)&(rhs<0)
    # A stronger-than-weakest tie boundary has to separate the two baskets unambiguously.
    if not positive:good&=(lhs[:,[-1]]>rhs[:,[-1]])
    ix=np.column_stack([col(ids,pos),col(ids,neg)])+m.s
    return net((ix,np.column_stack([.06*good,-.06*good])),span,m.n)
def seasonal(m,raw,count,values,span):
    use=np.argsort(np.where(values,-raw,np.inf),axis=1,kind='stable')[:,:count]
    return net((use,col(values,use)*.60/count),span,m.n)
def historical_rank(x):
    return x.rolling(180,min_periods=60).rank(pct=True).clip(0,1).fillna(.5)
def entry_cap(m,plan):
    i,w=plan
    assert (w[i<0]==0).all() and (w[(i>=0)&(i<m.s)]>=0).all()
    assert np.abs(w).sum(axis=1).max()<=1.0000001 and np.isfinite(w).all()
    return i,np.ascontiguousarray(w,dtype='d')
class Research:
    """One venue, one opportunity set. The manager only receives aggregate statistics."""
    def __init__(self,m,pool='base',members=None,partner=None,source=None,aliases=True,check_basis=True,cap_filter=True,stable_ties=True):
        self.m=m;self.pool=pool
        self.stable_ties=stable_ties
        idx=m.idx;self.idx=idx
        liq,allow=top(m,pool)
        if not cap_filter:allow.loc[:,:]=True
        spot=spot_liquid(m)
        # Shared eligibility uses same-day data with no future price matching.
        if partner is not None:
            l2,a2=top(partner)
            comparable=(m.fc/align(partner.fc,m)-1).abs()<=.10
            liq=liq.where(comparable&align(l2,m).notna()&(align(a2,m)==True))
            spot=spot.where(on_panel(spot_liquid(partner),spot).notna()&((m.sc/on_panel(partner.sc,spot)-1).abs()<=.10))
        if pool=='exclude4':liq.loc[:,liq.columns.str.rstrip('@').isin(['LAB','BTW','EVAA','SIREN'])]=np.nan
        if members is not None:liq.loc[:,~liq.columns.str.rstrip('@').isin(members)]=np.nan
        if pool=='matched_spot':
            _,_,sp,b=matches(m,aliases)
            liq=liq.where((sp.rolling(30).count()==30)&(b.abs()<=.10))
        # For local Bybit execution, the alpha leg is still Binance flow; never substitute a candle direction.
        if source is not None:
            comp=(m.fc/align(source.fc,m)-1).abs()<=.10
            liq=liq.where(comp)
            f=align(flows(source),m).where(comp)
            sf=align(spot_flows(source,aliases),m).where(comp)
        else:
            f=flows(m)
            sf=spot_flows(m,aliases)
        _,_,sp_spot,basis=matches(m,aliases)
        if check_basis:
            # Missing confirmation is neutral. It cannot itself generate a sell signal.
            close=basis.abs()<=.10
            basis=basis.where(close)
            if source is None:sf=sf.where(close)
            else:sf=sf.where(align(matches(source,aliases)[3],m).abs()<=.10)
        if aliases=='luna' and 'LUNA2' in m.fc.columns:
            sf.loc[idx<'2022-06-14','LUNA2']=np.nan
            basis.loc[idx<'2022-06-14','LUNA2']=np.nan
        self.liq,self.allow,self.spot=liq,allow,spot
        self.data=({'regular':liq.to_numpy()},allow.to_numpy(),dict(f14=f.to_numpy(),spot=sf.to_numpy(),
            basis=basis.to_numpy(),vol=m.fc.pct_change(fill_method=None).rolling(21).std().to_numpy()))
        self.u=Universe(m,self.data,'top36')
        self.plans={};self.indicators=pd.DataFrame(index=idx)
        self.make_market()
        self.make_books()
    def make_market(self):
        m=self.m;idx=self.idx;u=self.u
        p=m.fc;ids=u.ids
        def s(x):return col(x.to_numpy(),ids)
        btc=m.sc.BTC
        top40=self.spot.rank(axis=1,ascending=False,method='first')<=40
        self.top40=top40
        a=self.indicators
        a['spot_count']=top40.sum(axis=1)
        a['eligible']=u.ok.sum(axis=1)
        a['breadth']=((m.sc>m.sc.rolling(50).mean())&top40).sum(axis=1)/a.spot_count.clip(lower=1)
        a['btc100']=btc>btc.rolling(100).mean()
        a['btc30']=btc.pct_change(30,fill_method=None)
        a['btc3']=btc.pct_change(3,fill_method=None)
        a['btc_vol']=btc.pct_change(fill_method=None).rolling(21).std()
        self.gate=(a.btc100&(a.breadth>=.50)).to_numpy()
        # Norms use only cross-sections known at this close or available trailing ranks.
        r=p.pct_change(5,fill_method=None)
        a['persistence']=pd.Series(rank_cov(masked(s(r),u.ok),masked(s(r.shift(5)),u.ok)),index=idx).rolling(20,min_periods=10).mean()
        def gap(q):
            df=pd.DataFrame(masked(q,u.ok),index=idx)
            return (df.quantile(.85,axis=1)-df.quantile(.15,axis=1)).where(a.eligible>=10)
        a['dispersion']=gap(s(p.pct_change(20,fill_method=None)))
        a['flow_gap']=gap(u.d['f14'])
        carry=m.fr.rolling(7).sum()/7
        a['fee_gap']=gap(s(carry))
        a['fee_persist']=pd.Series(rank_cov(masked(s(carry),u.ok),masked(s(carry.shift(7)),u.ok)),index=idx).rolling(7,min_periods=3).mean()
        logp=np.log(p)
        efficiency=abs(logp.diff(30))/logp.diff().abs().rolling(30).sum()
        a['efficiency']=pd.DataFrame(masked(s(efficiency),u.ok),index=idx).median(axis=1)
        a['trend_fraction']=mean_by_day(masked(np.sign(s(logp.diff(30))),u.ok))
        a['volume_ratio']=pd.DataFrame(masked(s(m.fq.rolling(3).mean()/m.fq.rolling(30).median()),u.ok),index=idx).median(axis=1)
        a['eligible_fraction']=mean_by_day(u.ok.astype('d'))
        a['abs_vol']=pd.DataFrame(masked(u.d['vol'],u.ok),index=idx).median(axis=1)
        a['funding_balance']=pd.DataFrame(masked(s(carry),u.ok),index=idx).median(axis=1)
        for k in ('flow_gap','persistence','dispersion','efficiency','fee_gap','fee_persist','abs_vol','btc_vol','volume_ratio'):
            a['r_'+k]=historical_rank(a[k])
        a['bear']=(~a.btc100)&(a.breadth<.35)&(a.btc30<0)
        a['alert']=(a.btc_vol>.05)|(a.btc3<-.10)|(a.r_abs_vol>.95)
        # State labels only for inspection. No learned bull/bear assignment.
        a['market']=np.select([a.btc100&(a.breadth>=.65)&(a.btc30>0),self.gate,a.bear,a.btc30>0],
                              ['wide_up','up','weak','narrow_up'],default='mixed')
    def make_books(self):
        m=self.m;a=self.indicators;u=self.u;ids=u.ids
        lo=self.top40
        v=m.sc.pct_change(fill_method=None)
        sd=v.rolling(21).std().clip(lower=.009)
        ii=np.argsort(-(-sd).where(lo).values,axis=1,kind='stable')[:,:3]
        w=np.ones(ii.shape)/3
        w[~np.isfinite(col((-sd).where(lo).values,ii)).all(axis=1)]=0.
        i,w=net((ii,w),7,m.n)
        z=np.zeros((m.t,21))
        for j in range(21):
            z[j:,j]=(np.nan_to_num(col(v.values[:m.t-j],i[j:]))*w[j:]).sum(axis=1)
        w*=np.minimum(1.,.25/np.maximum(np.std(z,axis=1,ddof=1)*np.sqrt(365),.12))[:,None]
        self.plans['lowvol']=(i,np.ascontiguousarray(w))
        gate=self.gate
        off=(i,np.ascontiguousarray(w*gate[:,None]))
        self.plans['bitcoin']=(np.full((m.t,1),m.sc.columns.get_loc('BTC'),dtype='i'),
                  np.ascontiguousarray(.60*a.btc100.to_numpy(dtype='d')[:,None]))
        order=weak_order(m,u)
        if self.stable_ties:
            # Compare normalized rank sums at a common precision before the
            # existing stable sort. Never round a price, weight, quantity or payment.
            order=np.round(order,12)
            u.s['spotMix']=np.round(u.score('spotMix'),12)
        for style,settings in [('core',Plan(long='spotMix')),('flow',Plan())]:
            leg=u.plan(settings)
            self.plans[style+'_14']=leg
            self.plans[style]=book(m,u,order,leg,off,np.ones(m.t),np.zeros(m.t),buffer=False)
            self.plans[style+'_broad']=book(m,u,order,leg,off,np.where(gate,.60,1.),np.where(gate,.4,0.),buffer=False)
            self.plans[style+'_14broad']=net((np.column_stack([leg[0],i]),np.column_stack([leg[1]*np.where(gate,.60,1.)[:,None],off[1]*.4])),1,m.n)
        p=m.fc
        mom=col((p.shift(2)/p.shift(32)-1.).values,ids)
        rev=col((1.-p/p.shift(5)).values,ids)
        carry=col((-m.fr.rolling(7).mean()).values,ids)
        if self.stable_ties:carry=np.round(carry,12)
        self.plans['momentum']=qpair(mom,u.ok,ids,6,7,m)
        self.plans['reversal']=qpair(rev,u.ok,ids,6,3,m)
        self.plans['funding']=qpair(carry,u.ok,ids,6,3,m,positive=True)
        self.plans['funding_relative']=qpair(carry,u.ok,ids,6,3,m)
        # Time-series trend applies the same direction test to the ten most liquid eligible contracts.
        good=u.ok&np.isfinite(mom);ok=(good.sum(axis=1)>=10)
        most=np.argsort(~good,axis=1,kind='stable')[:,:10]
        direction=np.sign(col((p/p.shift(60)-1.).values,ids))
        qty=np.nan_to_num(col(direction,most))*ok[:,None]*.06
        self.plans['trend']=net((col(ids,most)+m.s,qty),7,m.n)
        weak=np.argsort(np.where(good,mom,np.inf),axis=1,kind='stable')[:,:6]
        qty=-.06*(col(mom,weak)<0)*ok[:,None]*a.bear.to_numpy()[:,None]
        self.plans['bear']=net((col(ids,weak)+m.s,qty),3,m.n)
        self.plans['cash']=(np.full((m.t,1),-1,dtype='i'),np.zeros((m.t,1)))
        for k,v in self.plans.items():self.plans[k]=entry_cap(m,v)
    def legs(self,base='core'):
        return [self.plans[base]]+[self.plans[k] for k in OTHER]
