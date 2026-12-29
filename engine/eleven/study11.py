"""Forward outcomes: only run once every selector and account configuration is locked."""
from intraday11 import *
from scipy.stats import rankdata

def blocks(n,length,rng,B=5000):
    """Circular calendar resamples, shared across paired columns."""
    k=(n+length-1)//length
    return (rng.integers(0,n,(B,k),dtype='i4')[:,:,None]+np.arange(length,dtype='i4')) .reshape(B,-1)[:,:n]%n

def intervals(groups,t0,t1,values,seed=SEED):
    """Bootstrap event-weighted means. Empty dates remain on the calendar."""
    n=t1-t0+1
    x=np.array(values,float)
    if x.ndim==1:x=x[:,None]
    v=np.zeros((n,2*x.shape[1]))
    np.add.at(v,groups-t0,np.column_stack([np.nan_to_num(x),np.isfinite(x)]))
    rows=[]
    for length in (30,90):
        rng=np.random.default_rng(seed+length)
        count=5000
        # Sum contiguous blocks using prefix sums, without expanding an event per hour.
        prefix=np.vstack((np.zeros((1,v.shape[1])),np.tile(v,(2,1)).cumsum(0)))
        tot=np.zeros((count,v.shape[1]))
        for offset in range(0,n,length):
            draw=rng.integers(0,n,count)
            tot+=prefix[draw+min(length,n-offset)]-prefix[draw]
        a,b=np.split(tot,2,axis=1)
        means=safe(a,b)
        for k,r in enumerate(means.T):
            y=r[np.isfinite(r)]
            lo,hi=np.quantile(y,[.025,.975]) if len(y) else (np.nan,np.nan)
            rows.append(dict(index=k,block=length,valid=len(y),low=lo,high=hi))
    return rows

class Label:
    def __init__(self,m,s,h):
        self.m=m;self.s=s;self.h=h
        # Per-unit cost of holding a long over settlements. Include exit-hour
        # funding, never the funding settled ahead of the entry-hour order.
        cost=np.zeros_like(h.px)
        e=m.pay
        cost[e.row,e.hour]=e.rate*e.settle
        self.funding=cost.cumsum(1)
        self.carried=np.vstack([np.zeros((1,m.n)),m.funding.cumsum(0)])
        self.gone=np.where(m.valid,m.t,np.arange(m.t)[:,None])
        self.gone=np.minimum.accumulate(self.gone[::-1],axis=0)[::-1]
    def get(self,x,t,j):
        i=self.m.addr[t//24,j]
        return np.where(i>=0,x[i,t%24],np.nan)
    def heat(self,t,j):
        """An alert at UTC midnight may count the new day. Later alerts skip the partial day."""
        m,s=self.m,self.s
        d=(t+23)//24
        assert d.max()+6<m.t
        dates=d[:,None]+np.arange(7)
        hit=s.hot[dates,j[:,None]]
        count=hit.sum(1)
        early=np.where(count>=2,(d+1+np.argmax(hit,axis=1))*24-t,np.nan)
        baseline=self.get(self.h.last,t-1,j)
        # Today's close is known only when the day has ended.
        prev=m.close[t//24-1,j]
        baseline=np.where(t%24==0,prev,baseline)
        close=m.close[dates,j[:,None]]
        change=safe(close,baseline[:,None])-1.
        jump=(change>=.25).any(1)
        return dict(hot=(count>=2),lead=early,one=(count>=1),jump=jump,joint=jump&(count>=2),
                    closes=count,observed=np.isfinite(change).sum(1),first_top_day=d+np.argmax(hit,axis=1))
    def path(self,t,j,entry,exit,sign=1,notional=30.):
        """Unit signal experiment. Fixed fee schedule and unavailable-entry zeros.
        The fill-constrained accounts handle queues, minimums and partial inventory separately.
        """
        m,h=self.m,self.h
        assert ((t<=entry)&(entry<exit)&(exit<m.t*24)).all()
        def access(x,u):return self.get(x,u,j)
        px=access(h.px,entry)
        start=entry//24;stop=exit//24
        live=(px>0)&np.isfinite(px)
        first_gap=self.gone[start,j]
        gone=(first_gap<=stop)&live
        day=np.where(gone,first_gap-1,stop)
        last=np.where(gone,day*24+23,exit)
        at=access(h.px,exit)
        blocked=live&~gone&~(at>0)
        # Never backdate a fill: unresolved exits are marked with an explicit haircut.
        terminal=np.where(gone,m.mark[day,j],np.where(blocked,access(h.mc,exit),at))
        missing=(~np.isfinite(terminal)|(terminal<=0))&live
        terminal=np.where(missing,m.mark[day,j],terminal)
        terminal=np.where(live,terminal,1.)
        assert np.isfinite(terminal).all()
        openpx=np.where(live,px,1.)
        signal=np.where(t%24==0,m.close[t//24-1,j],access(h.last,t-1))
        def cost(u):
            return self.carried[u//24,j]+access(self.funding,u)
        income=np.where(live,-sign*(cost(last)-cost(entry))/openpx,0.)
        gross=np.where(live,sign*(terminal/openpx-1.),0.)
        def side(d,v):
            adv=m.adv[d,j]
            return .0012*(1.+np.minimum(1.,45.*np.sqrt(v/np.maximum(np.nan_to_num(adv),1.))))
        multiple=terminal/openpx
        entry_fee=side(start,notional)
        exit_fee=side(day,notional*multiple)
        fee=np.where(live,entry_fee+np.where(blocked|gone,.05,exit_fee)*multiple,0.)
        assert np.isfinite(income).all() and np.isfinite(gross).all()
        return dict(price=gross-fee,raw=gross,fund=income,net=gross-fee+income,fee=fee,
                pre=np.where(live,sign*(openpx/signal-1.),np.nan),unavailable=~live,
                delist=gone,unresolved=blocked,entry=entry,exit=exit,openpx=np.where(live,px,np.nan))
    def daily(self,d,j,days,sign=1):
        return self.path((d+1)*24,j,(d+2)*24+2,(d+2+days)*24+1,sign)

def rowmean(x):return float(np.nanmean(x)) if np.isfinite(x).any() else np.nan
def day_ic(x,y):
    if len(x)<10 or np.ptp(x)==0. or np.ptp(y)==0.:return np.nan
    a,b=rankdata(x),rankdata(y)
    return float(np.corrcoef(a,b)[0,1])

def tiers(m,s,label):
    # Reuse outcomes for each universe. Compare daily cross-sections, not individual trades.
    rows=[];weekly=[]
    for horizon in [1,3,7,14]:
        print('horizon',horizon,flush=True)
        allmask=np.stack([s.tiers[t] for t in TIERS[:-1]]).any(0)
        allmask[:m.start-2]=False
        allmask[m.t-2-horizon:]=False
        d,j=np.nonzero(allmask)
        gains=label.daily(d,j,horizon)
        v=np.full(m.shape,-1,dtype='i')
        v[d,j]=np.arange(len(d))
        for tier in TIERS:
            collect=[]
            mask=s.tiers[tier]&allmask
            for day in np.flatnonzero(mask.sum(1)>=10):
                jj=np.flatnonzero(mask[day]);ix=v[day,jj]
                assert (ix>=0).all()
                score=s.flow[day,jj];n=len(jj);k=(n+9)//10
                top=ix[np.argsort(-score,kind='stable')[:k]]
                low=ix[np.argsort(score,kind='stable')[:k]]
                row=dict(signal=day,date=m.date[day+2],pool=tier,days=horizon,count=n,per_side=k,
                    ic=day_ic(score,gains['raw'][ix]),pre_ic=day_ic(score,np.nan_to_num(gains['pre'][ix])),
                    ic_net=day_ic(score,gains['net'][ix]),unavailable=int(gains['unavailable'][ix].sum()),
                    blocked=int(gains['unresolved'][ix].sum()),delists=int(gains['delist'][ix].sum()),
                    market=gains['raw'][ix].mean())
                for side,sg,idx in [('long',1,top),('short',-1,low)]:
                    a=sg*gains['raw'][idx].mean()
                    fee=gains['fee'][idx].mean()
                    inc=sg*gains['fund'][idx].mean()
                    row.update({side+'_pre':sg*rowmean(gains['pre'][idx]),side+'_raw':a,side+'_price':a-fee,
                        side+'_fund':inc,side+'_fee':fee,side+'_net':a-fee+inc,side+'_vs_pool':a-sg*row['market']-fee})
                for k in ('net','price','pre','raw','fund'):
                    row['spread_'+k]=row['long_'+k]+row['short_'+k]
                collect.append(row)
            daily=pd.DataFrame(collect)
            if horizon==7:weekly.append(daily)
            for tag,(a,b) in STAGES.items():
                lo,hi=m.span(tag)
                w=daily[(daily.signal>=lo-2)&(daily.signal<=hi-2-horizon)]
                if not len(w):continue
                rate=w.drop(columns=['date','pool','signal','days']).mean().to_dict()
                rate.update({k:int(w[k].sum()) for k in ['unavailable','blocked','delists']})
                for k in ('spread_price','spread_net','ic'):
                    rate[k+'_positive']=float((w[k]>0).mean())
                rows.append(dict(period=tag,pool=tier,horizon=horizon,observations=len(w),coin_days=int(w['count'].sum()),**rate))
    put('tier_signals.csv',rows)
    daily=pd.concat(weekly,ignore_index=True)
    put('tier_days.csv.gz',daily)
    intervals_out=[]
    for tier in TIERS:
        for period in ('whole','late'):
            lo,hi=m.span(period)
            w=daily[(daily.pool==tier)&(daily.signal>=lo-2)&(daily.signal<=hi-9)]
            if not len(w):continue
            columns=['ic','spread_raw','spread_price','spread_net','long_vs_pool','short_vs_pool']
            for row in intervals(w.signal.to_numpy(),lo-2,hi-9,w[columns].to_numpy()):
                k=columns[row.pop('index')]
                intervals_out.append(dict(pool=tier,period=period,metric=k,mean=w[k].mean(),**row))
    put('tier_intervals.csv',intervals_out)

def match(s,d,j,picks,controls,extra=None):
    """One same-time control per signal without replacement, deterministic historical distance."""
    if not len(picks) or not len(controls):return {}
    z=[np.log(s.turn[d,j]),np.log(np.maximum(.005,s.vol[d,j])),s.r7[d,j]/.2]
    if extra is not None:z.extend(extra)
    z=np.column_stack(z)
    assert np.isfinite(z).all()
    dist=np.linalg.norm(z[picks,None,:]-z[controls][None,:,:],axis=2)
    result={}
    # Closest available pair first. No outcome enters the assignment.
    for _ in range(min(len(picks),len(controls))):
        x,y=np.unravel_index(dist.argmin(),dist.shape)
        if not np.isfinite(dist[x,y]):break
        result[picks[x]]=(controls[y],dist[x,y])
        dist[x,:]=np.inf;dist[:,y]=np.inf
    return result

def treatment(m,s,key,all_days=False,wide=False):
    a=s.events[key].copy()
    a[:m.start-2]=False;a[m.t-2:]=False
    if not all_days:a=stop_repeat(a,14)
    base,_=s.cases[key]
    if wide:base=s.cases['absorb'][0]
    rows=[]
    for d in np.flatnonzero(a.any(1)):
        j=np.flatnonzero(base[d]|a[d])
        picks=np.flatnonzero(a[d,j])
        controls=np.flatnonzero(base[d,j]&~s.events[key][d,j])
        extra=[np.log(s.accel[d,j])] if key in ['early','rising'] and not wide else []
        pairs=match(s,d,j,picks,controls,extra)
        for i in picks:
            u,l=pairs.get(i,(-1,np.nan))
            rows.append((d,j[i],-1 if u<0 else j[u],l))
    return pd.DataFrame(rows,columns=['d','id','twin','distance'])

def event_table(m,s,label,pairs,key,sign):
    if not len(pairs):return pairs
    tab=pairs.copy().reset_index(drop=True)
    d,j,twin=[tab[c].to_numpy() for c in ('d','id','twin')]
    tab['signal']=m.date[d]
    tab['name']=key
    tab['observed']=d+7<m.t
    tab['traded']=d+9<m.t
    tab['hour']=(d+1)*24
    tab['symbol']=m.symbols[j]
    tab['matched']=twin>=0
    tab['control_symbol']=np.where(twin>=0,m.symbols[twin],'')
    def fields(j,prefix):
        valid=j>=0
        for k,x in [('rank',s.rank),('today',s.today),('increase',s.accel),('turn',s.turn),('flow',s.flow),
                    ('ret7',s.r7),('vol',s.vol),('previous_negative',m.negative)]:
            tab[prefix+k]=np.where(valid,x[d,j],np.nan)
        heat=valid&tab.observed.to_numpy()
        if heat.any():
            for k,v in label.heat((d[heat]+1)*24,j[heat]).items():
                if k not in ('observed','first_top_day'):tab.loc[heat,prefix+k]=v.astype(float)
        for mode,good in [('standard',valid&tab.traded.to_numpy()),('sooner',valid&(d+8<m.t))]:
            if not good.any():continue
            x=d[good];y=j[good]
            if mode=='standard':result=label.daily(x,y,7,sign)
            else:result=label.path((x+1)*24,y,(x+1)*24+1,(x+8)*24+1,sign)
            for k,v in result.items():
                if mode=='sooner' and k not in ('price','net','pre'):continue
                if k in ('entry','exit','openpx'):continue
                tab.loc[good,prefix+('fast_' if mode=='sooner' else '')+k]=v.astype(float)
    fields(j,'')
    fields(twin,'control_')
    return tab

def recall(m,s,frame):
    """Count distinct hot episodes with at least one prior chance to alert."""
    cold=s.cases['flow'][0].copy()
    cold[:m.start-2]=False
    d,j=np.nonzero(cold&(np.arange(m.t)[:,None]+7<m.t))
    hit=s.hot[d[:,None]+np.arange(1,8),j[:,None]]
    yes=hit.sum(1)>=2
    first=d+1+np.argmax(hit,axis=1)
    # First subsequent top-36 day after seven days outside top 72 uniquely identifies an episode.
    assert not (s.hot[d,j]).any()
    keys=first*m.n+j
    z=frame[(frame.hot==1)&(frame.observed==True)]
    alerts=z.d.to_numpy();names=z.id.to_numpy()
    a=s.hot[alerts[:,None]+np.arange(1,8),names[:,None]]
    got=(alerts+1+np.argmax(a,axis=1))*m.n+names
    rows=[]
    for period in ['whole','late']:
        lo,hi=m.span(period)
        denom=yes&(d>=lo-2)&(d+7<=hi)
        total=np.unique(keys[denom])
        for method in ['flow','amount','early','absorb','rising','weak','pulse_buy','pulse_sell']:
            if method.startswith('pulse'):
                # Use full days after the observed intraday bar for the pulse-specific report.
                continue
            count=set()
            triggered=s.events[method].copy()
            triggered[:m.start-2]=False
            triggered=stop_repeat(triggered,14)
            take=denom&triggered[d,j]
            captured=np.unique(keys[take])
            if method=='early' and period=='whole':
                np.testing.assert_array_equal(np.unique(got),captured)
            rows.append(dict(period=period,method=method,eligible_days=int(((d>=lo-2)&(d+7<=hi)).sum()),
                   eligible_hit_days=int(denom.sum()),episodes=len(total),found=len(captured),
                   recall=len(captured)/len(total) if len(total) else np.nan))
    put('recall.csv',rows)

def event_stats(m,frame,tag,style,summaries,comparisons,uncertainty):
    signed=['hot','one','jump','joint','price','pre','raw','fund','net','fast_price','fast_net']
    covars=['turn','ret7','vol','increase','flow','rank','previous_negative']
    for period in STAGES:
        lo,hi=m.span(period)
        window=frame[(frame.d>=lo-2)&(frame.d<=hi-2)]
        if not len(window):continue
        obs=window[window.d+7<=hi]
        tr=window[window.d+9<=hi]
        item=dict(method=tag,style=style,period=period,alerts=len(window),observed=len(obs),traded=len(tr),
              censored=len(window)-len(obs),symbols=obs.symbol.nunique(),days=obs.d.nunique(),
              hit=int(obs.hot.sum()),false_positive=int((obs.hot==0).sum()),joint_n=int(obs.joint.sum()),
              one_n=int(obs.one.sum()),jump_n=int(obs.jump.sum()),lead_h=obs.lead.median() if obs.lead.notna().any() else np.nan,
              price_win=(tr.price>0).mean(),median_price=tr.price.median() if tr.price.notna().any() else np.nan,loss_on_miss=tr.loc[tr.hot==0,'price'].mean(),
              after_hit=tr.loc[tr.hot==1,'price'].mean(),missing=int(tr.unavailable.sum()),
              gone=int(tr.delist.sum()),blocked=int(tr.unresolved.sum()))
        for metric in signed+covars:
            w=obs if metric in ['hot','one','jump','joint']+covars else tr
            item[metric]=w[metric].mean()
        summaries.append(item)
        pairs=window[window.matched]
        if len(pairs)==0:continue
        delta=[];names=[]
        for metric in signed+covars:
            if 'control_'+metric not in pairs:continue
            end=7 if metric in ['hot','one','jump','joint']+covars else 9
            a=pairs[metric].where(pairs.d+end<=hi)
            b=pairs['control_'+metric].where(pairs.d+end<=hi)
            valid=a.notna()&b.notna()
            diff=(a-b).where(valid)
            comparisons.append(dict(method=tag,style=style,period=period,metric=metric,matched=int(valid.sum()),
                treated=a[valid].mean(),control=b[valid].mean(),delta=diff.mean(),wins=(diff[valid]>0).mean(),
                median_delta=diff.median() if valid.any() else np.nan,median_distance=pairs.distance[valid].median() if valid.any() else np.nan))
            if metric in ['hot','jump','joint','price','net','fast_price','pre']:
                names.append(metric);delta.append(diff.to_numpy())
        if period in ('whole','late') and style!='all' and len(delta):
            for result in intervals(pairs.d.to_numpy(),lo-2,hi-2,np.column_stack(delta)):
                k=names[result.pop('index')]
                uncertainty.append(dict(method=tag,style=style,period=period,metric=k,**result))

def events(m,s,label):
    tables=[];stats=[];comp=[];conf=[]
    for tag in EVENTS:
        for style in (['cooldown','all','wide'] if tag=='early' else ['cooldown','all']):
            matched=treatment(m,s,tag,all_days=style=='all',wide=style=='wide')
            tab=event_table(m,s,label,matched,tag,-1 if tag in ('weak','fade') else 1)
            tab['style']=style
            event_stats(m,tab,tag,style,stats,comp,conf)
            if style=='cooldown' or tag=='early':tables.append(tab)
            if tag=='early' and style=='cooldown':recall(m,s,tab)
    put('events.csv.gz',pd.concat(tables,ignore_index=True))
    put('event_summary.csv',stats)
    put('matches.csv',comp)
    put('event_intervals.csv',conf)

def pulse_study(m,s,label):
    a=read(OUT/'pulses.csv.gz').sort_values(['hour','id'])
    t=a.hour.to_numpy(dtype='i');j=a.id.to_numpy(dtype='i')
    d=t//24-1
    assert (s.rank[d,j]>72).all()
    # Full entry plus 24 hours, no gain on a missing entry.
    eligible=t+25<m.t*24
    hot=((t+23)//24)+6<m.t
    code=np.where(a.imbalance>=.10,1,np.where(a.imbalance<=-.10,-1,0))
    keep=np.zeros(len(a),bool)
    # Each side uses its own pre-specified cooldown clock. Full list is retained.
    last=np.full((3,m.n),-100000,dtype='i')
    for i,(u,v,k) in enumerate(zip(t,j,code)):
        if u-last[k,v]>=24:
            keep[i]=True
            last[k,v]=u
    rows=[];pairs=[];cl=[];events=[]
    # When a buy is matched to a similarly unusual print, ignore future heat and outcomes.
    for sign,side in [(1,'L'),(-1,'S')]:
        good=keep&(code==sign)
        subset=a.loc[good].copy()
        subset['sign']=side
        subset['symbol']=m.symbols[j[good]]
        ref=np.full(len(a),-1,dtype='i')
        offset=np.r_[0,np.flatnonzero(np.diff(t)!=0)+1,len(t)]
        logmult=np.log(a.multiple.to_numpy())
        for lo,hi in zip(offset,offset[1:]):
            if hi-lo<2:continue
            chosen=np.flatnonzero(good[lo:hi])
            others=np.flatnonzero(code[lo:hi]==0)
            if not len(chosen) or not len(others):continue
            mapping=match(s,d[lo],j[lo:hi],chosen,others,[logmult[lo:hi]])
            for ix,(cx,distance) in mapping.items():ref[lo+ix]=lo+cx
        subset['peer']=np.where(ref[good]>=0,m.symbols[j[ref[good]]],'')
        for metric,v in label.heat(t[hot],j[hot]).items():
            if metric not in ['hot','jump','joint','lead']:continue
            data=np.full(len(t),np.nan)
            data[hot]=v.astype(float)
            subset[metric]=data[good]
            subset['peer_'+metric]=np.where(ref[good]>=0,data[ref[good]],np.nan)
        for horizon in (1,4,8,24):
            end=t+1+horizon
            avail=end<m.t*24
            z=label.path(t[avail],j[avail],t[avail]+1,end[avail],sign)
            for metric in ('raw','pre','fee','price','net','fund','delist','unavailable','unresolved'):
                data=np.full(len(t),np.nan)
                data[avail]=z[metric]
                subset[metric+str(horizon)]=data[good]
                if metric in ('price','net','pre'):subset['peer_'+metric+str(horizon)]=np.where(ref[good]>=0,data[ref[good]],np.nan)
            for period in ('whole','late'):
                lo,hi=m.span(period)
                for pop in ['all','dedup','before','midnight','neutral']:
                    mask=avail&(t>=lo*24)&(end<(hi+1)*24)
                    mask&={'all':code==sign,'dedup':good,'before':good&a.cold.to_numpy(),
                           'midnight':(t%24==0)&(code==sign),'neutral':keep&(code==0)}[pop]
                    if not mask.any():continue
                    p=mask[avail]
                    rows.append(dict(side=side,horizon=horizon,sample=pop,period=period,n=p.sum(),
                              coins=len(np.unique(j[mask])),**{k:z[k][p].mean() for k in
                              ('raw','pre','fee','price','net','fund','delist','unavailable','unresolved')},
                              wins=(z['price'][p]>0).mean(),median=np.median(z['price'][p])))
        for period in ('whole','late'):
            lo,hi=m.span(period)
            for pop in ('all','before'):
                eligible=subset[(subset.hour>=lo*24)&(subset.hour<(hi+1)*24)]
                if pop=='before':eligible=eligible[eligible.cold]
                pair=eligible[eligible.peer!='']
                values=[]
                fields=['hot','jump','joint','pre24','price1','price4','price8','price24','net24']
                for metric in fields:
                    v=eligible[metric].dropna()
                    w=pair[metric];r=pair['peer_'+metric]
                    pairs.append(dict(side=side,period=period,sample=pop,metric=metric,n=len(v),
                             unconditional=v.mean(),matched=int((w-r).notna().sum()),signal=w.mean(),peer=r.mean(),
                             delta=(w-r).mean(),leader=eligible.lead.median() if eligible.lead.notna().any() else np.nan))
                    values.append(w-r)
                if len(pair):
                    for row in intervals(pair.hour.to_numpy()//24,lo,hi,np.column_stack(values)):
                        field=fields[row.pop('index')]
                        cl.append(dict(side=side,period=period,sample=pop,metric=field,**row))
        events.append(subset[['hour','symbol','sign','imbalance','multiple','amount','rank','cold','peer','hot','jump','joint',
                              'lead','pre24','price1','price4','price8','price24','fund24','net24','peer_price24','peer_hot']])
    put('pulse_summary.csv',rows);put('pulse_pairs.csv',pairs);put('pulse_intervals.csv',cl)
    put('pulse_events.csv.gz',pd.concat(events,ignore_index=True))

def main():
    lock=json.loads((OUT/'signal_lock.json').read_text())
    assert lock['hourly']==sha(IN/'hours.npz') and lock['pulses']==sha(OUT/'pulses.csv.gz')
    m=Day();s=Signals(m);h=Hours(m)
    label=Label(m,s,h)
    events(m,s,label)
    pulse_study(m,s,label)
    tiers(m,s,label)
if __name__=='__main__':main()
