"""Within-event timing check only. No account is eligible for selection from this table."""
from study11 import *
def main():
    m=Day()
    h=Hours(m)
    label=Label(m,Signals(m),h)
    sample=read(SRC/'interest.csv.gz')
    w=read(SRC/'minute_windows.csv.gz')
    minute_day=m.date.get_indexer(pd.to_datetime(w.day))
    assert (minute_day>=0).all()
    w['hour']=minute_day*24+w.utc
    table=w.set_index(['symbol','hour'])
    assert not table.index.has_duplicates
    t=sample.hour.to_numpy()
    j=sample.id.to_numpy()
    direction=np.where(sample.sign=='L',1.,-1.)
    def lookup(offset):
        idx=pd.MultiIndex.from_arrays([m.roots[j],t+offset])
        z=table.reindex(idx)
        assert not z.day.isna().any()
        return z
    obs=lookup(-1)
    later=lookup(0)
    def val(x,field):return x[field].to_numpy(dtype=float)
    def get(x,slot):
        row=m.addr[slot//24,j]
        return np.where(row>=0,x[row,slot%24],np.nan)
    last=get(h.last,t-1)
    first=val(later,'first_last')
    signal=get(h.quote,t-1)
    after=get(h.quote,t)
    differs=[]
    for a,b in [(signal,val(obs,'hour_q')),(after,val(later,'hour_q'))]:
        ok=np.isfinite(a)&np.isfinite(b)
        differs.append(ok&~np.isclose(a,b,rtol=1.e-6,atol=.00001))
    alert_disagrees=differs[0]|differs[1]
    # Some delisted coins stop printing. Absent intervals and days are never filled with hypothetical prints.
    q5=safe(val(later,'fast5_q'),val(later,'fast5_v'))
    q30=safe(val(later,'fast30_q'),val(later,'fast30_v'))
    delayed=np.minimum(t+1,m.t*24-1)
    price=get(h.px,delayed)
    ref_late=np.where(delayed%24==0,m.open[delayed//24,j],get(h.last,t))
    methods=[('early5',q5,first,t,np.minimum(val(obs,'prior5_v'),val(later,'fast5_v'))),
             ('early30',q30,first,t,np.minimum(val(obs,'prior30_v'),val(later,'fast30_v'))),
             ('registered',price,ref_late,delayed,get(h.cap,delayed))]
    valid=(q5>0)&(q30>0)&(price>0)&(first>0)&(last>0)
    records=[];interval=[]
    def funding(u):
        return label.carried[u//24,j]+get(label.funding,u)
    def rate(d,v):
        adv=m.adv[d,j]
        return .0012*(1.+np.minimum(1.,45.*np.sqrt(v/np.maximum(np.nan_to_num(adv),1.))))
    spec=m.rule[j]
    for horizon in [1,24]:
        scheduled=t+1+horizon
        mature=scheduled<m.t*24
        close=np.minimum(scheduled,m.t*24-1)
        out=get(h.px,close)
        avail=mature&valid&(out>0)
        # An entry earlier in the day pays any funding before the standard entry window.
        returns={}
        for name,entry,ref,u,limit in methods:
            x=np.where(entry>0,entry,np.nan)
            base=np.where(ref>0,ref,np.nan)
            raw=direction*(out/x-1.)
            carry=-direction*(funding(close)-funding(u))/x
            toll=rate(u//24,30.)+rate(close//24,30.*out/x)*out/x
            net=raw+carry-toll
            # A *single* 30 USDT target with lot rounding, time-of-entry and exit volume ceilings.
            target=np.floor(30./base/spec[:,1]+1.e-8)*spec[:,1]
            daily_limit=np.minimum(.0002*m.adv[u//24,j],spec[:,2]*m.open[u//24,j])
            cap=np.minimum(.0001*limit,np.minimum(spec[:,2],daily_limit/base))
            meaningful=(target>0)&(target*ref>=np.maximum(5,spec[:,0])-1.e-8)&(target*x>=np.maximum(5,spec[:,0])-1.e-8)
            full=meaningful&(target<=cap+1.e-8)
            exit_ref=np.where(close%24==0,m.open[close//24,j],get(h.last,close-1))
            exit_cap=np.minimum(.0001*get(h.cap,close),np.minimum(spec[:,2],.0002*m.adv[close//24,j]/exit_ref))
            # The entry and exit may be on the same UTC day; never allocate the day twice.
            room=np.minimum(.0002*m.adv[close//24,j],spec[:,2]*m.open[close//24,j])
            combined=target*(exit_ref+np.where(close//24==u//24,base,0.))
            both=full&(exit_ref>0)&(target<=exit_cap+1.e-8)&(combined<=room+1.e-7)
            returns[name]=dict(raw=raw,carry=carry,fee=toll,net=net,full=full,both=both,pre=direction*(x/last-1.))
        for side in ['L','S']:
            pick=(sample.sign==side).to_numpy()
            for period in ('whole','late'):
                lo,hi=m.span(period)
                mask=pick&(t>=lo*24)&(scheduled<(hi+1)*24)
                ok=mask&avail
                for name,data in returns.items():
                    tag=dict(side=side,period=period,horizon=horizon,entry=name)
                    comp=returns['registered']
                    pair=data['both']&comp['both']
                    delta=data['net']-comp['net']
                    records.append(dict(**tag,draw=int(pick.sum()),mature=mask.sum(),complete=ok.sum(),
                            discrepancies=(ok&alert_disagrees).sum(),
                            **{k:float(v[ok].mean()) for k,v in data.items()},median=np.median(data['net'][ok]),
                            first_move=np.mean(direction[ok]*(first[ok]/last[ok]-1.)),
                            win=(data['net'][ok]>0).mean(),gap=delta[ok].mean(),
                            pair_both=(ok&pair).sum(),matched_gap=rowmean(delta[ok&pair]),
                            consistent_gap=rowmean(delta[ok&~alert_disagrees])))
                    if name!='registered':
                        for item in intervals(t[ok]//24,lo,hi,np.column_stack([data['net'][ok],delta[ok]])):
                            k=['net','gap'][item.pop('index')]
                            interval.append(dict(**tag,metric=k,**item))
        if horizon==24:
            fields={entry+'_'+k:v for entry,data in returns.items() for k,v in data.items()}
            z=pd.DataFrame(fields)
            z.loc[~avail,[k for k in z.columns if not k.endswith(('_full','_both'))]]=np.nan
            z['mature']=mature;z['comparable']=avail;z['source_flag']=alert_disagrees
            # Independently recompute published 24h outcomes on every directly priced pair.
            b=sample[['hour','symbol','sign']].merge(read(OUT/'pulse_events.csv.gz')[['hour','symbol','sign','net24']],
                         how='left',validate='one_to_one')
            np.testing.assert_allclose(z.registered_net[avail],b.net24[avail],atol=2.e-10)
            put('timing_events.csv.gz',pd.concat([b[['hour','symbol','sign']],z],axis=1))
    put('timing.csv',records)
    put('timing_intervals.csv',interval)
    print('sample',len(sample),'minute mismatch',alert_disagrees.sum(),'matched',avail.sum())
if __name__=='__main__':main()
