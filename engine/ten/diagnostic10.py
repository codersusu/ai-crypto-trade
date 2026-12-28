"""Describe the actual trades underpinning a pool change and past-data-only alerts.
Future outcomes classify the alerts afterwards. They never enter a risk decision.
"""
from audit10 import *
from origins9 import stages,episodes
from squeeze9 import drain


def entry(l,v,h,key,tag):
    m=l.m
    core=dense_select(m.n-m.s,l.g['core'])
    pool=dense_select(m.n-m.s,l.g[key])
    u=stages(m,l.r,v.plan,pool,core,h,v.y,l.raw[key])
    a=u.groupby(['tier','group'],as_index=False).sum(numeric_only=True)
    b=episodes(m,l.r,h,v.y,pool,core)
    b['runs']=1
    fields=['runs','days','orders','net','cost','price','fund','log_net','log_price_after','log_fund']
    b=b.groupby(['side','tier','group'],as_index=False)[fields].sum()
    return a.assign(**tag),b.assign(**tag)


def table(alarm,event):
    n=len(event)
    hit=int((alarm&event).sum())
    flags=int(alarm.sum())
    true=int(event.sum())
    return dict(observed=n,alert=flags,events=true,hit=hit,missed=true-hit,false_alert=flags-hit,
                coverage=hit/true if true else np.nan,frequency=flags/n,
                precision=hit/flags if flags else np.nan,baseline=true/n)


def days_alerts(x):
    return {f:x[f].to_numpy()>0 for f in FLAGS}|dict(any=x.severity.to_numpy()>=1,red=x.severity.to_numpy()>=2)


def jump_records(l,v,h,prices,tag):
    m=l.m
    keys,_,high=prices
    k=np.flatnonzero(h.pre<0.)
    g=h.g[k];j=h.j[k];t=h.t[k]
    ix=np.searchsorted(keys,h.keys[k])
    assert np.array_equal(keys[ix],h.keys[k])
    prior=m.buf[1,g-1,j]
    assert (prior>0.).all()
    rise=high[ix]/prior[:,None]-1.
    local=l.feat[:,g,j]
    same=dict(same_negative=local[1]>0,same_jump=local[2]>0)
    alerts=days_alerts(v.state)
    short={f:flag[t] for f,flag in alerts.items()}
    y=[]
    samples=[]
    for threshold in (.25,.50,1.):
        crossed=rise.max(1)>=threshold
        first=(rise>=threshold).argmax(axis=1)
        early=crossed&(first==0)
        unclear=crossed&((first==1)|(first==2))
        later=crossed&(first>=3)&(h.post[k]<0.)
        exposed=early|later
        for label,target in [('potential',crossed),('exposed',exposed),('after',later)]:
            for field,warning in (short|same).items():
                stats=table(warning,target)
                y.append(dict(**tag,level=threshold,measure=label,unit='position',indicator=field,
                       before=int(early.sum()),uncertain=int(unclear.sum()),**stats))
            target_day=np.bincount(t[target],minlength=len(v.y))>0
            for field,warning in alerts.items():
                y.append(dict(**tag,level=threshold,measure=label,unit='day',indicator=field,**table(warning,target_day)))
        if threshold==.5:
            examples=pd.DataFrame(dict(time=m.idx[g],symbol=m.fc.columns[j-m.s],first=first,
                    max_rise=rise.max(1),pre=h.pre[k],post=h.post[k],early=early,uncertain=unclear,
                    after=later,exposed=exposed,**same,**short))
            samples.append(examples[crossed].assign(**tag))
    return y,samples


def exit_records(l,v,h,tag):
    m=l.m
    k=np.flatnonzero(h.pre<0.)
    z=drain(m,l.r,h,v.y,l.tape)
    g=h.g[k];j=h.j[k]
    capacity=l.feat[0,g,j]
    z['eta']=np.divide(z.pre,capacity,out=np.full(len(z),1.e6),where=capacity>0.)
    z['open_equity']=v.y.equity_before.to_numpy()[h.t[k]]
    z['left_one']=z.pre*z.after_one/z.open_equity
    results=[]
    for windows in (1,3,7):
        good=(g<=m.t-windows)&~z.missing&~z.delisted
        failure=(z.days==0)|(z.days>windows)
        if windows==1:
            good=(l.tape[0,g,j]>=0.)
            assert np.array_equal(failure,z.after_one>0.)
        expected=z.eta>min(windows,3)
        row=table(expected[good],failure[good])
        results.append(dict(**tag,horizon=windows,eta_threshold=min(windows,3),total=len(g),
           missing=z.missing.sum(),delisted=z.delisted.sum(),unknown=len(z)-int(good.sum()),no_capacity=(capacity<=0.).sum(),
           max_residual=z.left_one.max(),zero_fill=(z.after_one>=1.).sum(),max_short=(z.pre/z.open_equity).max(),**row))
    return results,z.nlargest(10,'left_one').assign(**tag)


def funds_used(v,h,tag):
    y,x=v.y,v.state
    p=y.nav.to_numpy()
    long=y.perp_long.to_numpy()/p
    short=y.perp_short.to_numpy()/p
    gross=long+short
    target=y.target.to_numpy()
    assert (gross>=0.).all()
    closed=(h.before!=0.)&((h.post*h.before)<=0.)
    opened=(h.post!=0.)&((h.before*h.post)<=0.)
    prev=h.prev
    metrics=dict(**tag,days=len(y),long=long.mean(),short=short.mean(),gross=gross.mean(),
        gross_p95=np.quantile(gross,.95),peak=max(gross),above1=int((gross>1.+1.e-7).sum()),
        net=(long-short).mean(),abs_net=np.abs(long-short).mean(),max_net=np.abs(long-short).max(),
        target=target.mean(),raw=x.raw_budget.mean(),paid_annual=(y.fee/prev).mean()*365.,
        receipts_annual=(y.funding/prev).mean()*365.,turnover=(y.turnover/prev).mean()*365.,
        loads_per_year=opened.mean()*len(h.post)*365./len(y),new_longs=int((opened&(h.post>0.)).sum()),
        new_shorts=int((opened&(h.post<0.)).sum()),closed=int(closed.sum()),
        times_full=int((gross>=.95).sum()),flat=int((gross==0.).sum()),
        alarms=int((x.severity>0.).sum()),red=int((x.severity==2.).sum()),
        max_pre=x.largest.max(),max_pair=x.pair.max(),min_buffer=x.buffer.min(),
        below20=int((x.buffer<.2).sum()),below10=int((x.buffer<.1).sum()),
        failed=int((x.buffer<=0.).sum()),avg_pre=x.gross_before.mean())
    return metrics


def main():
    l=lab10()
    setup(l)
    m=l.m
    prepare(m)
    prices=marks(m)
    alarms=[];events=[];exits=[];tails=[];admission=[];runs=[];capital=[];drivers=[]
    with scenario(m,l.tape,'base'):
        for name in NAMES+('replace_flat',):
            pool=name.split('_')[0]
            for period in (PAIR if name=='replace_flat' else PERIODS if name in MAIN else STARTS):
                tag=dict(name=name,period=period)
                v=l.run(name,period,mode='full')
                h=independent(l,v,'base','ordinary')
                capital.append(funds_used(v,h,tag))
                if period in STARTS and name in KEEP+('depth_limit','once_limit','fresh_limit','core_open'):
                    a,b=entry(l,v,h,pool,tag)
                    admission.append(a);runs.append(b)
                    stats,tail=exit_records(l,v,h,tag)
                    exits.extend(stats);tails.append(tail)
                    stats,samples=jump_records(l,v,h,prices,tag)
                    alarms.extend(stats);events.extend(samples)
                if name in AB+('sticky_switch','sticky_limit','sticky_open','replace_two','replace_defense'):
                    x=v.state
                    for field,flag in days_alerts(x).items():
                        others=[k for k in FLAGS if k!=field]
                        only=(x[others].max(axis=1).to_numpy()==0)
                        elevated=(x[field]>x[others].max(axis=1)).sum() if field in FLAGS else 0
                        drivers.append(dict(**tag,indicator=field,days=len(x),count=flag.sum(),
                             share=flag.mean(),alone=(only&flag).sum(),changes=int(elevated)))
            print('diagnosed',name,len(capital))
    put('capital.csv',capital)
    put('alerts.csv.gz',alarms)
    put('jumps50.csv',pd.concat(events,ignore_index=True))
    put('exit_forecast.csv',exits)
    put('exit_tails.csv.gz',pd.concat(tails,ignore_index=True))
    put('admission.csv.gz',pd.concat(admission,ignore_index=True))
    put('runs.csv.gz',pd.concat(runs,ignore_index=True))
    put('drivers.csv',drivers)
    print('missing windows in exit check',sum(x['missing'] for x in exits[::3]))


if __name__=='__main__':main()
