"""Mechanism checks. No new eligibility decisions, strategy weights or selected time offsets."""
from study11 import *
from accounts11 import FAMILY
SPECIAL={'USDC','USTC','PAXG','XAUT'}
def metric(a):
    s=a.dropna()
    return s.mean() if len(s) else np.nan
def median(a):
    s=a.dropna()
    return s.median() if len(s) else np.nan

def explain_daily(m,s):
    frame=read(OUT/'events.csv.gz')
    a=frame[(frame.name=='early')&(frame['style']=='cooldown')].copy()
    a['year']=m.date[a.d+2].year
    a['entry_date']=m.date[a.d+2]
    special=a.symbol.str.rstrip('@').isin(SPECIAL)
    peer_special=a.control_symbol.fillna('').str.rstrip('@').isin(SPECIAL)
    a['special']=special
    a['special_twin']=peer_special
    obs=a[a.observed]
    used=a[a.traded]
    # Time of first completed high-volume day relative to the registered entry window.
    a['hours_after_entry']=a.lead-26
    a['hot_before_entry']=(a.hours_after_entry<=0)&(a.hot==1)
    first=[]
    for r in a.itertuples(index=False):
        if r.hot!=1:first.append('')
        else:
            d=r.d+int(r.lead//24)
            assert s.hot[d,r.id]
            first.append(ymd(m.date[d]))
    a['first_hot_day']=first
    subset=['signal','symbol','rank','today','ret7','increase','flow','matched','control_symbol','hot',
            'first_hot_day','lead','hours_after_entry','jump','joint','pre','price','fund','net',
            'control_hot','control_price','control_net','fast_price','fast_net']
    put('discoveries.csv',a[subset])
    rows=[];ci=[]
    for period in ['whole','late',*map(str,range(2021,2027))]:
        if period in STAGES:lo,hi=m.span(period)
        else:
            v=np.flatnonzero(m.date.year==int(period))
            lo,hi=v[0],v[-1]
        for group,g in [('all',a),('non_special',a[~special]),('special',a[special])]:
            w=g[(g.d>=lo-2)&(g.d<=hi-2)]
            if not len(w):continue
            mature=w[w.d+7<=hi]
            price=w[w.d+9<=hi]
            for z in ['hot','jump','joint','price','net','fast_price']:
                is_heat=z in ['hot','jump','joint']
                t=mature if is_heat else price
                t=t[t[z].notna()]
                if not len(t):continue
                q=t[t.matched&((~t.special_twin) if group=='non_special' else True)].copy()
                v=t[z]
                control=q['control_'+z]
                delta=q[z]-control
                tag=dict(group=group,period=period,metric=z)
                rows.append(dict(**tag,total=len(w),n=len(t),coins=t.symbol.nunique(),mean=v.mean(),median=v.median(),
                     hits=int((v>0).sum()),matched=len(q),matched_coins=q.symbol.nunique(),
                     signal=metric(q[z]),peer=metric(control),gap=metric(delta),median_gap=median(delta),
                     prior_hits=t.hot_before_entry.sum(),mean_if_not_hot=metric(t.loc[t.hot==0,z])))
                if len(q) and group=='non_special' and period in STAGES:
                    for item in intervals(q.d.to_numpy(),lo-2,hi-2,delta.to_numpy()):
                        item.pop('index')
                        ci.append(dict(**tag,**item))
    put('discovery_checks.csv',rows)
    put('non_special_intervals.csv',ci)
    a=a.assign(traded_return=a.net.where(a.traded))
    z=a.groupby('symbol',as_index=False).agg(alerts=('d','size'),mature=('hot','count'),
        hits=('hot','sum'),jumps=('jump','sum'),joint=('joint','sum'),price=('price','mean'),
        net=('traded_return','mean'),first=('signal','min'),last=('signal','max'))
    put('discovery_names.csv',z.sort_values(['alerts','symbol'],ascending=[False,True]))
    print('daily early',len(a),len(obs),len(used))

def pulse_context(m,h,p):
    # All labels are excluded from the calculation. An hour ending at t is the latest input.
    by_symbol={k:i for i,k in enumerate(m.symbols)}
    j=p.symbol.map(by_symbol).to_numpy(dtype='i')
    t=p.hour.to_numpy(dtype='i')
    d,l=np.divmod(t-1,24)
    assert (m.addr[d,j]>=0).all()
    # Rank the last 24 reported hours across all contracts. A partial listing can still qualify.
    # Hours without a report contribute no *observed* volume in this diagnostic rank only.
    rolling=np.zeros(len(t),dtype='i')
    for day,ii in p.groupby(d,sort=False).indices.items():
        prev=m.addr[day-1]
        now=m.addr[day]
        a=h.quote[prev].copy();b=h.quote[now].copy()
        a[prev<0]=np.nan;b[now<0]=np.nan
        volume=np.nancumsum(np.column_stack([np.zeros(m.n),a,b]),axis=1)
        full=(volume[:,25:]-volume[:,1:25]).T
        rank=ranks(full,full>0)
        rolling[ii]=rank[l[ii],j[ii]]
    assert (rolling>0).all()
    def last(hours):
        stop=t-1-hours
        row=m.addr[stop//24,j]
        return np.where(row>=0,h.last[row,stop%24],np.nan)
    price=last(0)
    direction=np.where(p.sign=='L',1.,-1.)
    p['move1']=direction*(safe(price,last(1))-1.)
    p['move24']=direction*(safe(price,last(24))-1.)
    p['rolling']=rolling
    p['clean']=p.cold&(rolling>72)
    p['year']=m.date[t//24].year
    return p

def explain_pulses(m,h):
    a=read(OUT/'pulse_events.csv.gz')
    p=pulse_context(m,h,a)
    oi=read(SRC/'interest.csv.gz')
    assert set(oi.sign)=={'L','S'}
    assert not oi.duplicated(['hour','symbol','sign']).any()
    z=oi.merge(p,how='left',on=['hour','symbol','sign'],validate='one_to_one')
    assert z.cold.all() and z.amount.notna().all()
    np.testing.assert_array_equal(m.symbols[z.id],z.symbol)
    for k in (5,65):
        np.testing.assert_array_equal(m.datehour(z.hour)-pd.Timedelta(minutes=k),pd.to_datetime(z['before'+str(k)]))
    rows=[];cl=[]
    for side in ['L','S']:
        for period in ['whole','late']:
            lo,hi=m.span(period)
            mask=(p.sign==side)&(p.hour>=lo*24)&(p.hour<(hi+1)*24)
            y=p[mask]
            w=z[(z.sign==side)&(z.hour>=lo*24)&(z.hour<(hi+1)*24)]
            checks={'dedup':y,'cold':y[y.cold],'cold_still':y[y.clean],
                    'cold_now_top':y[y.cold&(y['rolling']<=36)],'now_top':y[y['rolling']<=36],
                    'oi_sample':w,'oi_unavailable':w[w.oi_change.isna()],
                    'oi_up':w[w.oi_change>0],'oi_nonpositive':w[w.oi_change<=0]}
            for group,v in checks.items():
                if not len(v):continue
                tag=dict(side=side,period=period,group=group)
                r=dict(**tag,n=len(v),coins=v.symbol.nunique(),h_avail=v.hot.count(),
                       hot_n=int(v.hot.sum()),lead_h=median(v.lead),economic=v.price24.count(),
                       econ_med=median(v.price24),win=(v.price24.dropna()>0).mean(),
                       med1=median(v.move1),med24=median(v.move24),negative_before=(v.move1<0).mean(),
                       ranked_top=int((v['rolling']<=36).sum()),ranked_out=int((v['rolling']>72).sum()))
                for k in ('move1','move24','pre24','price1','price4','price8','price24','fund24','net24','hot','jump','joint'):
                    r[k]=metric(v[k])
                if 'oi_change' in v:r['median_oi']=median(v.oi_change)
                rows.append(r)
                if group in ('cold_still','cold_now_top','oi_up','oi_nonpositive'):
                    names=['hot','jump','price1','price24','net24']
                    for item in intervals(v.hour.to_numpy()//24,lo,hi,v[names].to_numpy()):
                        cl.append(dict(**tag,metric=names[item.pop('index')],**item))
    put('pulse_checks.csv',rows)
    put('pulse_check_intervals.csv',cl)
    put('interest_events.csv.gz',z[['hour','symbol','sign','imbalance','multiple','amount','oi65','oi5','oi_change',
                                  'rolling','move1','move24','pre24','hot','jump','price1','price24','fund24','net24']])
    print('pulse context',len(p),'OI',len(z),z.oi_change.notna().sum())

def main():
    m=Day();s=Signals(m);h=Hours(m)
    explain_daily(m,s)
    explain_pulses(m,h)
if __name__=='__main__':main()
