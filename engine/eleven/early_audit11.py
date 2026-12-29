"""Independent event check from the raw calendar. No call to Signals, Label or stop_repeat."""
from base11 import *
from math import ceil,fsum
def check():
    m=Day()
    q=m.quote
    turn=pd.DataFrame(q).where(q>0.).rank(axis=1,ascending=False,method='first').to_numpy()
    activity=np.zeros(m.shape,bool)
    activity[m.pay.day,m.pay.asset]=True
    dates=[];first=[];recent={};episodes=set();inclusive=[];if_rounded=[];prior={}
    for d in range(m.start-2,m.t-2):
        eligible=(np.isfinite(q[d-89:d+1]).all(0)&activity[d-6:d+1].all(0)&
                  (q[d]>=1.25e6)&(q[d-13:d+1]>0.).all(0))
        ids=np.flatnonzero(eligible)
        v=q[d-29:d+1,ids]
        value=np.median(v,axis=0)
        i=ids[np.argsort(-value,kind='stable')[72:]]
        i=i[np.median(q[d-29:d+1,i],axis=0)>=5.e6]
        if len(i)<10:continue
        flow=(2*m.taker[d-13:d+1,i]/q[d-13:d+1,i]-1.).mean(0)
        lead=i[np.argsort(-flow,kind='stable')[:ceil(len(i)/10)]]
        quiet=i[(turn[d-6:d+1,i]>72).all(0)]
        if d+7<m.t and len(quiet):
            hits=turn[d+1:d+8,quiet]<=36
            for k in np.flatnonzero(hits.sum(0)>=2):episodes.add((d+1+int(hits[:,k].argmax()),quiet[k]))
        for j in np.intersect1d(quiet,lead):
            if flow[i==j][0]<=0 or m.close[d,j]>1.10*m.close[d-7,j]:continue
            if np.median(q[d-2:d+1,j])<1.5*np.median(q[d-29:d-2,j]):continue
            inclusive.append((d,j))
            if d-prior.get(j,-10000)>=14:
                if_rounded.append((d,j))
                prior[j]=d
            # Reproduce the preregistered binary floating test and count equality separately.
            if m.close[d,j]/m.close[d-7,j]-1.>.10:continue
            dates.append((d,j))
            if d-recent.get(j,-10000)>=14:
                first.append((d,j))
                recent[j]=d
    tab=read(OUT/'events.csv.gz')
    heat=read(OUT/'recall.csv').query("method=='early' and period=='whole'").iloc[0]
    assert len(episodes)==heat.episodes
    results=[]
    for group,events in [('cooldown',first),('all',dates)]:
        file=tab[(tab['style']==group)&(tab.name=='early')]
        if sorted(events)!=sorted(zip(file.d,file.id)):
            print('Actual',len(events),'expected',len(file))
            for d,j in sorted(set(events)^set(zip(file.d,file.id)))[:10]:
                print('delta',d,j,m.date[d],m.symbols[j],(d,j) in events,
                      m.close[d,j]/m.close[d-7,j],np.median(q[d-2:d+1,j])/np.median(q[d-29:d-2,j]))
            raise AssertionError('primary events')
        hit=up=both=one=0
        for a in file.itertuples(index=False):
            d=a.d;j=a.id
            if d+7>=m.t:continue
            hot=(turn[d+1:d+8,j]<=36).sum()
            rise=(m.close[d+1:d+8,j]>=1.25*m.close[d,j]).any()
            assert a.hot==int(hot>=2) and a.one==int(hot>=1)
            assert a.jump==int(rise) and a.joint==int(rise and hot>=2)
            hit+=int(hot>=2);one+=int(hot>=1);up+=int(rise);both+=int(rise and hot>=2)
        results.append(dict(group=group,rows=len(file),hit=hit,one_day=one,jump=up,both=both,opportunities=len(episodes)))
    # Revalue actual entry/exit hours on all matched and unmatched primary events.
    rounded=set(inclusive)-set(dates)
    assert sorted(first)==sorted(if_rounded)
    assert all(abs(m.close[d,j]/m.close[d-7,j]-1.-.10)<1.e-12 for d,j in rounded)
    detail=[dict(day=ymd(m.date[d]),symbol=m.symbols[j],
          hot=int((turn[d+1:d+8,j]<=36).sum()>=2),
          jump=int((m.close[d+1:d+8,j]>=1.25*m.close[d,j]).any())) for d,j in sorted(rounded)]
    from intraday11 import Hours
    h=Hours(m)
    e=m.pay
    ledger={}
    wanted=np.unique([j for d,j in dates]+tab.loc[(tab.name=='early')&(tab['style']=='cooldown')&tab.matched,'twin'].tolist())
    for i in np.flatnonzero((e.day>=m.start)&np.isin(e.asset,wanted)):
        ledger.setdefault((int(e.day[i]),int(e.asset[i])),[]).append((e.hour[i],e.rate[i]*e.settle[i]))
    worst=0.;n=0;lost=0
    for a in tab[(tab['style']=='cooldown')&(tab.name=='early')].itertuples(index=False):
        if not a.traded:continue
        for j,prefix in [(a.id,''),(a.twin,'control_')]:
            if j<0:continue
            x=a.d+2;y=a.d+9
            p=m.addr[x,j]
            entry=h.px[p,2] if p>=0 else 0.
            if entry<=0:
                assert getattr(a,prefix+'unavailable')==1
                lost+=1
                continue
            def rate(d,v):
                return .0012*(1.+min(1.,45.*np.sqrt(v/max(1.,m.adv[d,j]))))
            f=[];stop=y
            gone=False
            for d in range(x,y+1):
                if m.addr[d,j]<0:
                    stop=d-1;gone=True
                    break
                for hour,fee in ledger.get((d,j),[]):
                    if (d>x or hour>2) and (d<y or hour<=1):f.append(fee)
            p=m.addr[stop,j]
            if gone:
                last=m.mark[stop,j];exit_fee=.05
            else:
                last=h.px[p,1]
                if not last>0:last=h.mc[p,1];exit_fee=.05
                else:exit_fee=rate(y,30.*last/entry)
            price=(last-entry)/entry-rate(x,30.)-last/entry*exit_fee
            cash=-fsum(f)/entry
            assert np.isfinite(price+cash)
            worst=max(worst,abs(price-getattr(a,prefix+'price')),abs(cash-getattr(a,prefix+'fund')))
            n+=1
    assert worst<1.e-9
    record('discovery_audit.json',dict(labels=results,paths=n,missing=lost,max_error=worst,boundary=detail,
         inclusive=len(inclusive),inclusive_cooled=len(if_rounded)))
    print(results,n,lost,worst)
if __name__=='__main__':check()
