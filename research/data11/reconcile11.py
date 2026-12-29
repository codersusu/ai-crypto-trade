"""Validate suspect hours against independent Binance trade files & minute snapshots.
The work list contains no performance or held-position fields.
"""
from hours11 import *
from sources11 import fetch,CDN,quote
from concurrent.futures import ProcessPoolExecutor,ThreadPoolExecutor

def queue():
    f=read(SRC/'suspect.csv.gz',na_filter=False)
    return list(f.itertuples(index=False))
def path(s,k,d,step='1h'):
    leaf=f'{s}USDT-{step}-{d}.zip'
    return f'data/futures/um/daily/{k}/{s}USDT/{step}/{leaf}'

def files():
    jobs=set()
    for r in queue():
        s=r.symbol.rstrip('@')
        if r.n==0 or r.n==23 or (r.n<24 and r.prev_eligible):
            jobs.add((s,r.date,'klines','1h'))
        if r.n==23 or r.n==0 or r.diff or r.session_diff or r.close_diff:
            jobs.add((s,r.date,'klines','1m'))
        if s.isascii() and (r.mark==16777215 or (r.mark and r.prev_eligible)):
            jobs.add((s,r.date,'markPriceKlines','1h'))
    return sorted(jobs)
def get(item):
    key=path(item[0],item[2],item[1],item[3])
    url=CDN+quote(key)
    b=fetch(key,url,allow404=True)
    return dict(symbol=item[0],date=item[1],kind=item[2],step=item[3],
                sha256=hashlib.sha256(b).hexdigest() if b else '',url=url)

def download():
    tasks=files()
    print('daily independent archives',len(tasks))
    rows=[]
    with ThreadPoolExecutor(6) as pool:
        for i,v in enumerate(pool.map(get,tasks)):
            rows.append(v)
            if (i+1)%500==0:print('archive',i+1)
    f=pd.DataFrame(rows)
    print(f[f.sha256==''].groupby(['kind','step']).size())
    put('witness_sources.csv.gz',f,SRC)

def tape(obj):
    s,d=obj
    key=f'data/futures/um/daily/trades/{s}USDT/{s}USDT-trades-{d}.zip'
    url=CDN+quote(key)
    b=fetch(key,url,allow404=True,retain=False) if '--missing-trades' in sys.argv else ((old/key).read_bytes() if (old/key).exists() else b'')
    if not b:return None
    stamp=int(pd.Timestamp(d,tz='UTC').value//1000000)
    z=zipfile.ZipFile(io.BytesIO(b))
    name=z.namelist()[0]
    skip=int(not z.open(name).readline().split(b',')[0].isdigit())
    out=np.zeros((24,6))
    last=-1;tid=-1;gap=out_of_order=0
    for part in pd.read_csv(z.open(name),skiprows=skip,header=None,usecols=[0,1,2,4,5],chunksize=250000):
        idx,price,qty,time,maker=[v.to_numpy() for _,v in part.items()]
        assert (time>=stamp).all() and (time<stamp+24*H).all()
        assert maker.dtype==bool and (qty>0).all() and (price>0).all()
        if tid!=-1:
            gap+=int(idx[0]!=tid+1);out_of_order+=int(idx[0]<=tid or time[0]<last)
        gap+=int(np.sum(np.diff(idx)!=1));out_of_order+=int(((np.diff(time)<0)|(np.diff(idx)<=0)).sum())
        last=time[-1];tid=idx[-1]
        hr=(time-stamp)//H
        for k,w in enumerate([price*qty,price*qty*(~maker),qty,None]):
            out[:,k]+=np.bincount(hr,weights=w,minlength=24)
        starts=np.r_[0,np.flatnonzero(np.diff(hr)!=0)+1]
        ends=np.r_[starts[1:]-1,len(hr)-1]
        out[hr[ends],4]=price[ends]
        need=out[hr[starts],5]==0
        out[hr[starts[need]],5]=price[starts[need]]
    return dict(symbol=s,date=d,url=url,sha256=hashlib.sha256(b).hexdigest(),
                count=int(out[:,3].sum()),gap=gap,order=out_of_order),out

def raw():
    jobs=sorted({(v.symbol.rstrip('@'),v.date) for v in queue() if v.n==23 or v.n==0 or v.diff or v.session_diff or v.close_diff})
    supplement='--missing-trades' in sys.argv
    items=[];parts=[]
    if supplement:
        have=read(SRC/'trade_sources.csv.gz',na_filter=False).set_index(['symbol','date']).index
        jobs=[p for p in jobs if p not in have]
    print('Trade files',len(jobs))
    poolclass=ThreadPoolExecutor if supplement else ProcessPoolExecutor
    with poolclass(3 if supplement else 2) as pool:
        for k,data in enumerate(pool.map(tape,jobs)):
            if data:
                row,a=data
                items.append(row)
                parts.append(a)
            if (k+1)%100==0:print('trades',k+1,'of',len(jobs))
    frame=pd.DataFrame(items)
    pref='extra_' if supplement else ''
    put(pref+'trade_sources.csv.gz',frame,SRC)
    np.savez_compressed(CACHE/(pref+'prints.npz'),stats=np.stack(parts))
    print(len(frame),frame[['count','gap','order']].sum())

if __name__=='__main__':
    if '--trades' in sys.argv or '--missing-trades' in sys.argv:raw()
    if '--download' in sys.argv:download()

def minutes(a):
    assert a.shape[1]==12 and np.isfinite(a[:,:11]).all()
    g=a[:,0].astype('i8')
    assert (g%60000==0).all()
    t=(g-ZERO)//60000
    o,h,l,c=a[:,1:5].T
    valid=(l>0)&(l<=np.minimum(o,c))&(h>=np.maximum(o,c))&(a[:,6]==g+59999)
    vol,q,b=a[:,5],a[:,7],a[:,10]
    valid&=(vol>=0)&(q>=0)&(b>=0)&(b<=q+1.e-6)&(q>=vol*l*.99999-.01)&(q<=vol*h*1.00001+.01)
    valid&=((vol>0)==(q>0))
    u,ix=np.unique(t[valid],return_index=True)
    data=np.column_stack([q,b,vol,c])[valid][ix]
    z=np.full((24*60,4),np.nan)
    z[u%1440]=data
    z=z.reshape(24,60,4)
    whole=np.isfinite(z[:,:,0]).all(1)
    w=np.column_stack((z.sum(1)[:,:3],z[:,-1,3]))
    w[~whole]=np.nan
    return w

def near(a,b):
    return np.isclose(a,b,rtol=1.e-6,atol=.00001)

def witnesses(m,idx,out):
    frame=read(SRC/'witness_sources.csv.gz',na_filter=False).sort_values('step',kind='stable')
    valid=frame[frame.sha256!='']
    mins={}
    counts={}
    for v in valid.itertuples(index=False):
        key=path(v.symbol,v.kind,v.date,v.step)
        assert v.url==CDN+quote(key)
        b=(old/key).read_bytes()
        assert hashlib.sha256(b).hexdigest()==v.sha256
        stamp=int(pd.Timestamp(v.date,tz='UTC').value//1000000)
        a=parse(b,'zip')
        assert (a[:,0]>=stamp).all() and (a[:,0]<stamp+24*H).all()
        side=v.kind=='klines'
        if v.step=='1m':
            w=minutes(a)
            mins[v.symbol,v.date]=w
            good=np.isfinite(w[:,0])
            t=(stamp-ZERO)//H+np.arange(24)[good]
            y=w[good]
        else:
            assert v.step=='1h'
            t,y,_=interpret(a,side)
        key=(v.kind,v.step)
        n=scatter(m,idx[v.symbol],out,t,y,side,True)
        counts[key]=counts.get(key,0)+n
    print('supplemented from independent archives',counts)
    # A sensitivity tape built AFTER checking whole days. Never used to create the primary schedule.
    alt={}
    for pref in ('','extra_'):
        file=SRC/(pref+'trade_sources.csv.gz')
        if not file.exists():continue
        rows=read(file,na_filter=False)
        vals=np.load(CACHE/(pref+'prints.npz'))['stats']
        for r,a in zip(rows.itertuples(index=False),vals,strict=True):
            assert (r.symbol,r.date) not in alt
            assert not r.order and r.count==a[:,3].sum()
            value=a[:,[0,1,2,4]].copy()
            value[value[:,2]==0,3]=np.nan
            alt[r.symbol,r.date]=value,r.gap
    resolution=[]
    ids=[];values=[]
    for s,date in sorted(set(mins)|set(alt)):
        d=m.date.get_loc(date)
        k=idx[s][d]
        assert k>=0
        j=m.jx[k]
        goal=np.array([m.quote[d,j],m.taker[d,j]])
        primary=out[k,:,:4]
        minute=mins.get((s,date))
        tape,gap=alt.get((s,date),(None,-1))
        def agrees(y):
            return bool(y is not None and near(np.sum(y[:,:2],0),goal).all())
        def mismatch(y):
            if y is None:return -1
            ok=np.isfinite(y[:,0])&np.isfinite(primary[:,0])
            return int((~near(y[ok,:3],primary[ok,:3]).all(1)).sum())
        a,b,c=agrees(primary),agrees(tape),agrees(minute)
        selected='original'
        n=0
        if not a and (b or c):
            selected='trades' if b else 'minute'
            other=tape if b else minute
            take=np.isfinite(primary).all(1)&np.isfinite(other).all(1)&~near(primary[:,:3],other[:,:3]).all(1)
            n=int(take.sum())
            if n:
                ids.extend((k*24+np.flatnonzero(take)).tolist())
                values.extend(other[take])
        resolution.append(dict(symbol=m.symbols[j],date=date,original_ok=a,tape_ok=b,minute_ok=c,
                               gaps=gap,tape_mismatch=mismatch(tape),minute_mismatch=mismatch(minute),
                               source=selected,changed_hours=n))
    z=pd.DataFrame(resolution)
    print(z.groupby('source').agg(days=('date','size'),changed=('changed_hours','sum')))
    put('resolutions.csv.gz',z,SRC)
    assert len(set(ids))==len(ids)
    np.savez_compressed(IN/'alternate.npz',id=np.array(ids,dtype='i'),data=np.array(values,dtype='d'))

def refresh():
    # Recheck the sparse sensitivity input after optional, non-retained raw files
    # of historical trades have been streamed. The frozen primary panel is read only.
    from intraday11 import Hours
    m=Day()
    h=Hours(m)
    x=np.stack([getattr(h,k) for k in ORDER],axis=-1)
    witnesses(m,index(m),x)
    for k,f in enumerate(ORDER):
        np.testing.assert_array_equal(x[:,:,k],getattr(h,f))
if __name__=='__main__' and '--refresh' in sys.argv:refresh()
