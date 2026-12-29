"""Additional descriptive checks. No alternative orders and no changes to decision gates."""
from margin12 import *
from audit12 import expand,bounds


def failures(e,a):
    rows=[]
    for item in a[a.failed].itertuples():
        m=e.m
        t=item.test
        period=item.period
        if t=='restart':
            t='base'
            d=m.date.get_loc(period)
            period=(d,d+719)
        result=e.run(item.name,period,t,item.capital,trace=True)
        assert result.stop==item.stopped_at>0 and item.reason==5
        tr=list(expand(e,result))
        hr,j,owner,ts,qty,pay,full,before,post,mark,close=tr
        # Apply the same settlement policy, independently on owned intervals.
        if t=='none':pay*=0.
        if t=='cap':
            where=m.addr[ts//24,j[owner]]
            pay[:]=np.minimum(pay,abs(qty)*e.h.receipt[where,ts%24])
        if t=='direct':
            where=m.addr[ts//24,j[owner]]
            pay[(pay>0.)&e.h.est[where,ts%24]]=0.
        if t=='cashstress':pay-=.5*abs(pay)
        check=bounds(e,result,tr,CASES[item.name])
        # Failure is counted even when the end-of-hour mark would recover.
        v=result.trades
        cash=item.capital-(v[:,3]*v[:,5]+v[:,6]).sum()+pay.sum()
        last=(ts==result.stop)&full
        equity=cash+(qty[last]*close[last]).sum()
        gross=(abs(qty[last])*close[last]).sum()
        prev=result.series('nav')[-2] if len(result.y)>1 else item.capital
        worst=result.series('minslack')[-1]*prev
        assert worst<=0 and check['first_bound']==item.stopped_at
        assert check['first_strict']==item.first10
        rows.append(dict(name=item.name,period=item.period,test=item.test,capital=item.capital,
            hour=str(m.datehour(item.stopped_at)),first10=str(m.datehour(item.first10)),
            largest_short=item.stop_short,prior=prev,room5=worst,hour_close_equity=equity,
            hour_close_gross=gross,hour_close_room5=equity-.05*gross,max_error=check['bound_error']))
    return pd.DataFrame(rows)


def background(m):
    # Historical *observed* daily extremes relative to the prior mark. These
    # are not the extra shocks applied on top of worst hourly prices.
    s=Signals(m)
    base=np.isfinite(m.high)&(lag(m.mark)>0)&(np.arange(m.t)[:,None]>=m.start)
    data=[]
    for group,mask in [('first72',(s.rank>=1)&(s.rank<=72)),('outside',s.tiers['outside'])]:
        d,j=np.nonzero(base&lag(mask,2,False))
        x=m.high[d,j]/m.mark[d-1,j]-1.
        y=m.low[d,j]/m.mark[d-1,j]-1.
        high=x.argmax();low=y.argmin()
        data.append(dict(group=group,days=len(np.unique(d)),coin_days=len(d),
            plus100=int((x>=1.).sum()),plus200=int((x>=2.).sum()),plus500=int((x>=5.).sum()),
            plus1131=int((x>=11.31).sum()),minus50=int((y<=-.5).sum()),
            high=x[high],high_name=m.symbols[j[high]],high_day=ymd(m.date[d[high]]),
            low=y[low],low_name=m.symbols[j[low]],low_day=ymd(m.date[d[low]])))
    return pd.DataFrame(data)


def attribution(e,a):
    m=e.m
    rows=[]
    for name in CASES:
        case=CASES[name]
        for p in ('whole','late'):
            item=a[(a.name==name)&(a.test=='base')&(a.period==p)&(a.capital==CAP)].iloc[0]
            r=e.run(name,p,attr=True)
            assert bool(r.stop)==item.failed
            if r.stop:continue
            base=r.start
            end=r.end+1
            prev=np.r_[CAP,r.series('nav')[:-1]]
            change=r.series('nav')/prev-1.
            log=np.log1p(change)
            f=np.divide(log,change,out=np.ones_like(log),where=change!=0.)/prev
            btc=np.flatnonzero(m.symbols=='BTC').item()
            move=m.close[base:end,btc]/m.close[base-1:end-1,btc]-1.
            # Only contemporaneous co-movement, not an input feature.
            beta=np.cov(change,move,ddof=1)[0,1]/move.var(ddof=1)
            corr=np.corrcoef(move,change)[0,1]
            k=365./len(prev)
            net=np.log1p(item.cagr)
            gross=log.sum()*k
            assert abs(net-gross)<1.e-9
            cuts=move<=np.quantile(move,.05)
            ups=move>=np.quantile(move,.95)
            z=dict(name=name,period=p,corr=corr,beta=beta,btc_tail=move[cuts].mean(),
                 down5=change[cuts].mean(),up5=change[ups].mean(),days5=int(cuts.sum()),
                 lognet=net,total=r.total('turn'),matched_pct=item.ratio)
            for tag in ('l','s'):
                q=sum(r.asset[:,A.index('log_'+tag)])*k
                px=(f*r.series(tag+'p')).sum()*k
                fund=(f*r.series(tag+'f')).sum()*k
                fees=(f*r.series(tag+'c')).sum()*k
                assert abs(q-(px+fund-fees))<2.e-8
                z.update({tag+'_net':q,tag+'_price':px,tag+'_fund':fund,tag+'_friction':-fees})
            assert abs(z['l_net']+z['s_net']-gross)<2.e-8
            for key,code in [('net','lognet'),('fees','logexp'),('fund','logfund')]:
                x=np.bincount(e.codes,weights=r.asset[:,A.index(code)])*k
                i=np.argmax(x)
                z[key+'_lead']=e.roots[i]
                z[key+'_log']=x[i]
                z[key+'_positive']=x[i]/np.maximum(x,0.).sum() if x[i]>0 else np.nan
            w=e.plans[name][1][base:end]
            z['target_gross']=np.abs(w).sum(1).mean()
            z['target_peak']=np.abs(w).sum(1).max()
            z['long_target']=np.maximum(w,0.).sum(1).mean()
            z['short_target']=-np.minimum(w,0.).sum(1).mean()
            z['time_gt_1']=r.total('over')/(len(prev)*24)
            z['time_gt_K']=r.custom('over_k').sum()/(len(prev)*24)
            days=np.flatnonzero(r.custom('add_over_k'))
            z['add_over']=len(days)
            if len(days):z['first_add']=ymd(m.date[base+days[0]])
            rows.append(z)
    return pd.DataFrame(rows)


def run():
    e=Engine()
    a=read(DEST/'accounts.csv.gz',low_memory=False)
    for k,out in [('failures.csv',failures(e,a)),('tails.csv',background(e.m)),('sides.csv',attribution(e,a))]:
        print(k,len(out),flush=True)
        put(k,out,DEST)


if __name__=='__main__':run()
