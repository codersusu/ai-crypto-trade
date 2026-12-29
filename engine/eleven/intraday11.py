"""One-hour observations, aligned to the end of the last available bar."""
from books11 import *

class Hours:
    def __init__(self,m):
        nc=len(m.keys)
        with np.load(IN/'hours.npz') as z:
            for field in ('quote','buy','volume','last','lo','hi','mc'):
                # The order of cells is stable under every calendar truncation.
                v=np.ascontiguousarray(z[field][:,:nc*24].T).view('<f8').reshape(-1,24)
                setattr(self,field,v)
        self.deals(m)
    def deals(self,m):
        self.px=np.divide(self.quote,self.volume,out=np.zeros_like(self.volume),where=self.volume>0)
        self.px[~np.isfinite(self.volume)]=-1.
        self.cap=np.zeros_like(self.px)
        self.cap[:,1:]=np.minimum(self.volume[:,:-1],self.volume[:,1:])
        before=m.addr[m.ix-1,m.jx]
        self.cap[:,0]=np.minimum(self.volume[before,-1],self.volume[:,0])
        self.cap[before<0,0]=np.nan
        self.px[~np.isfinite(self.cap)]=-1.
        self.cap[~np.isfinite(self.cap)]=0.
        # Only the historical execution model uses the independently reconciled 01-02 windows.
        for h in (1,2):
            a,b=m.tape[:,2*h-2:2*h].T
            use=a>=0.
            self.px[use,h]=a[use]
            self.cap[use,h]=b[use]
        assert np.isfinite(self.px).all() and (self.cap>=0).all()

def history14(m,h):
    """For each completed hour, mean of 14 adjacent 24-hour imbalances.
    Missing/empty blocks are not imputed. Compute a separate pre-spike baseline.
    """
    eligible=(m.valid & m.old)
    flow=np.full(h.quote.shape,np.nan)
    med=np.full_like(flow,np.nan)
    ratio=np.full_like(flow,np.nan)
    for j in np.flatnonzero(eligible[m.start-1:].any(0)):
        good=m.addr[:,j]>=0
        ix=m.addr[good,j]
        src=np.full((m.t,24),np.nan)
        src[good]=h.quote[ix]
        previous=pd.Series(src.ravel()).rolling(168,min_periods=168).median().shift().to_numpy().reshape(m.t,24)
        med[ix]=previous[good]
        # Exactly 24 complete contiguous hours must be available per daily block.
        def blocks(v):
            a=np.full((m.t,24),np.nan)
            a[good]=v[ix]
            return pd.Series(a.ravel()).rolling(24,min_periods=24).sum().to_numpy().reshape(m.t,24)
        q=blocks(h.quote)
        b=blocks(h.buy)
        t=np.where(q>0,safe(2*b-q,q),np.nan)
        # Re-align the same end-of-hour across calendar days.
        u=history(t,14,'mean')
        flow[ix]=u[good]
        ratio[ix]=safe(h.quote[ix],med[ix])
    return flow,ratio,med

def obs(m,s,h,collect=True):
    roll,ratio,med=history14(m,h)
    years=[]
    impulse=[]
    nzero=0
    base=(m.start*24)
    end=(m.t*24)
    records={k:[] for k in SCANS}
    # For UTC d hh:00 the membership date is d-1. Only hh-1 is observable.
    for d in range(m.start,m.t):
        day=np.flatnonzero(s.tiers['outside'][d-1])
        nt=len(day)
        a=m.addr[d-1,day]
        b=m.addr[d,day]
        assert (a>=0).all()
        def window(x):
            z=np.column_stack([x[a,23],x[b,:23]]).T
            z[1:,b<0]=np.nan
            return z
        p=window(roll)
        q=window(h.quote)
        x=window(h.buy)
        vol=window(ratio)
        prior=window(med)
        sign=safe(2*x-q,q)
        trial=(q>=100000.)&(vol>=3.)&(prior>0)
        buy=trial&(sign>=.10)
        sell=trial&(sign<=-.10)
        assert not (buy&sell).any()
        if collect and nt:
            hr,i=np.nonzero(trial)
            j=day[i]
            impulse.append(pd.DataFrame(dict(hour=d*24+hr,id=j,
                         amount=q[hr,i],median=prior[hr,i],multiple=vol[hr,i],imbalance=sign[hr,i],
                         slow=p[hr,i],cold=s.cold[d-1,j],rank=s.rank[d-1,j])))
        # At midnight observe the same time range as the daily model.
        delta=np.abs(p[0]-s.flow[d-1,day])
        years.append(dict(date=m.date[d],candidates=nt,opportunities=24*nt,slow=np.isfinite(p).sum(),
                     known=np.isfinite(q).sum(),history=np.isfinite(prior).sum(),
                     median_zero=(prior==0).sum(),volume=trial.sum(),buy=buy.sum(),sell=sell.sum(),
                     midnight_lack=(~np.isfinite(p[0])).sum(),midnight_diff=(delta>1.e-6).sum(),
                     max_delta=np.nanmax(delta) if np.isfinite(delta).any() else 0.))
        if not nt:
            for key in SCANS:records[key].extend([([],set(),[],set())]*24)
            continue
        alive=np.isfinite(p)
        long,keep_l=leaders(p,alive)
        short,keep_s=leaders(-p,alive)
        def ordered(z,score,flip=-1):
            i=np.flatnonzero(z)
            if len(i)>1:i=i[np.argsort(score[i]*flip,kind='stable')]
            return day[i].tolist()
        for u in range(24):
            records['slow'].append((ordered(long[u],p[u]),set(day[keep_l[u]].tolist()),
                           ordered(short[u],p[u],1),set(day[keep_s[u]].tolist())))
            records['fast'].append((ordered(buy[u],sign[u]),None,ordered(sell[u],sign[u],1),None))
            v=ordered(trial[u],vol[u])
            records['vol'].append((v,None,v,None))
    assert all(len(k)==end-base for k in records.values())
    if collect:
        data=pd.concat(impulse,ignore_index=True)
        put('pulses.csv.gz',data)
        put('hour_scans.csv.gz',years)
    return records

def schedules(m,records):
    x={}
    for c in CASES:
        style,n,phase=code(c.book)
        name=name_for(c)
        if style not in SCANS or name in x:continue
        samples=records[style][phase::n]
        times=np.arange(m.start*24+phase,m.t*24,n,dtype='i')
        if style in ('vol','fast') and c.side!='B':
            if c.side=='L':samples=[(z[0],None,[],None) for z in samples]
            else:samples=[([],None,z[2],None) for z in samples]
        x[name]=select(times,samples,0 if style=='slow' else 24,False,
                       *((2,3) if c.risk=='slots' else (6,12)))
    return x

def verify_prefix(m,s,books,cut):
    stop=m.date.get_loc(cut)+1
    small=Day(cut)
    r=Signals(small)
    for a,b in zip(s.features(),r.features()):
        np.testing.assert_array_equal(a[:stop],b)
    x=daily(small,r)
    h=Hours(small)
    seq=obs(small,r,h,False)
    x.update(schedules(small,seq))
    for k,b in x.items():
        assert b.hash()==books[k].clipped(stop*24).hash(),k
    return dict(cut=cut,periods=stop,matched=len(x),features=len(s.features()))

def audit_causal(m,s,h,records):
    """Calculate scans directly from a past slice; no rolling implementation shared."""
    g=np.random.default_rng(SEED)
    sample=set(g.integers(24*m.start,24*m.t,size=550).tolist())
    for i,(a,_,b,_) in enumerate(records['fast']):
        if a or b:
            if i%43==0:sample.add(m.start*24+i)
    count=tested=0
    for t in sorted(sample):
        d=t//24
        candidates=np.flatnonzero(s.tiers['outside'][d-1])
        if not len(candidates):continue
        look=np.arange(t-336,t)
        address=m.addr[look[:,None]//24,candidates[None,:]]
        def copy(v):
            x=v[address,look[:,None]%24].copy()
            x[address<0]=np.nan
            return x
        q=copy(h.quote);b=copy(h.buy)
        qsum=q.reshape(14,24,-1).sum(1)
        bsum=b.reshape(14,24,-1).sum(1)
        score=np.mean(safe(2*bsum-qsum,qsum),axis=0)
        known=np.isfinite(score)
        val=np.median(q[-169:-1],axis=0)
        strong=(q[-1]>=1e5)&(q[-1]>=3*val)&(val>0)
        side=safe(2*b[-1]-q[-1],q[-1])
        i=t-m.start*24
        for sign,pos in [(1,0),(-1,2)]:
            active=strong&(sign*side>=.10)
            right=candidates[active][np.argsort(-sign*side[active],kind='stable')].tolist()
            assert right==records['fast'][i][pos]
            order=candidates[known][np.argsort(-sign*score[known],kind='stable')].tolist()
            n=len(order)
            if n<10:order=[]
            assert order[:(n+9)//10]==records['slow'][i][pos]
            assert set(order[:(n+4)//5])==records['slow'][i][pos+1]
        count+=len(candidates);tested+=1
    return dict(scans=tested,observations=count)

def build(lock=True):
    m=Day();s=Signals(m)
    h=Hours(m)
    books=daily(m,s)
    records=obs(m,s,h)
    books.update(schedules(m,records))
    for c in CASES:
        if c.satellite():assert name_for(c) in books
    check=audit_causal(m,s,h,records)
    prefix=[]
    for cut in ['2023-12-31','2025-12-31']:
        prefix.append(verify_prefix(m,s,books,cut))
        print('checked prefix',cut,flush=True)
    old=json.loads((OUT/'daily_lock.json').read_text())
    assert old['features']==digest(*s.features()) and old['calendar']==sha(IN/'calendar.npz')
    assert all(books[k].hash()==v for k,v in old['plans'].items())
    table=[]
    for k,b in books.items():
        meta=verify_book(m,k,b)
        target=CACHE/(k+'.npz')
        store_book(target,b)
        assert fetch_book(target).hash()==meta['digest']
        table.append(meta)
    put('books.csv',table)
    details=dict(**old,hourly=sha(IN/'hours.npz'),prefix=prefix,independent=check,
                 books={k:v.hash() for k,v in books.items()},
                 pulses=sha(OUT/'pulses.csv.gz'),scans=sha(OUT/'hour_scans.csv.gz'))
    if lock:record('signal_lock.json',details)
    else:assert details==json.loads((OUT/'signal_lock.json').read_text())
    print('schedules',len(books),check,flush=True)

if __name__=='__main__':
    import sys
    build('--check' not in sys.argv)
