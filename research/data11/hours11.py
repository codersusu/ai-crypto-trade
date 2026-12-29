"""Preserve complete hourly USD-M trade & mark bars for the whole listed panel.
Source selection is calendar-only. Reconciliations are reports, never ex-post sample filters.
"""
from pathlib import Path
import sys, io, zipfile, json, hashlib
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'engine/eleven'))
from base11 import Day,read,put,record,ROOT,IN,SRC,CACHE
from sources11 import paths,old,types
H=3600000
ZERO=1546300800000
ORDER=['quote','buy','volume','last','lo','hi','mc']
def parse(b,fmt):
    if fmt=='json':
        return np.asarray(json.loads(b),dtype='d').reshape(-1,12)
    with zipfile.ZipFile(io.BytesIO(b)) as archive:
        assert len(archive.namelist())==1
        z=archive.read(archive.namelist()[0])
    if not z:return np.empty((0,12))
    head=int(not z[:1].isdigit())
    if head and len(z.splitlines())==1:return np.empty((0,12))
    return np.loadtxt(io.BytesIO(z),delimiter=',',dtype='d',skiprows=head,ndmin=2)
def interpret(a,trade):
    assert a.shape[1]==12 and np.isfinite(a[:,:11]).all()
    g=a[:,0].astype('i8')
    assert (g%H==0).all()
    t=(g-ZERO)//H
    complete=(a[:,6]==g+H-1)
    o,h,l,c=a[:,1:5].T
    valid=(l>0)&(l<=np.minimum(o,c))&(h>=np.maximum(o,c))
    if trade:
        vol,q,b=a[:,5],a[:,7],a[:,10]
        valid&=(vol>=0)&(q>=0)&(b>=0)&(b<=q+1.e-6)&(q>=vol*l*.99999-.01)&(q<=vol*h*1.00001+.01)
        valid&=((vol>0)==(q>0))
        data=np.column_stack((q,b,vol,c))
    else:data=np.column_stack((l,h,c))
    keep=valid&complete
    meta=[len(t),int((~valid).sum()),int((~complete).sum())]
    t=t[keep];data=data[keep]
    dup=0
    if len(t) and (np.diff(t)<=0).any():
        un,ix,inv=np.unique(t,return_index=True,return_inverse=True)
        assert np.array_equal(data[ix][inv],data)
        dup=len(t)-len(un);t=un;data=data[ix]
    return t,data,meta+[dup]

def scatter(m,addr,out,t,data,trade,replace=False):
    d,h=divmod(t,24)
    assert (d>=0).all() and (d<m.t).all()
    i=addr[d]
    good=i>=0
    i=i[good];h=h[good];w=data[good]
    z=slice(0,4) if trade else slice(4,7)
    if not replace:
        assert np.isnan(out[i,h,z]).all()
        out[i,h,z]=w
    else:
        # Never overwrite previously observed volume or narrow independently checked bounds.
        take=~np.isfinite(out[i,h,3 if trade else 6])
        i=i[take];h=h[take];w=w[take]
        if not trade:
            w[:,0]=np.fmin(w[:,0],out[i,h,4]);w[:,1]=np.fmax(w[:,1],out[i,h,5])
        out[i,h,z]=w
    return len(i)

def index(m):
    slots={}
    for k,j in enumerate(m.roots):
        pos=slots.setdefault(j,np.full(m.t,-1,dtype='i'))
        use=m.valid[:,k]
        assert (pos[use]<0).all()
        pos[use]=m.addr[use,k]
    return slots

def panel(m):
    idx=index(m)
    out=np.full((len(m.keys),24,7),np.nan)
    records=[]
    sources=read(SRC/'sources.csv.gz',na_filter=False)
    for num,v in enumerate(sources.itertuples(index=False)):
        if v.status!='ok':continue
        rel,url=paths(v.symbol,v.month,v.kind)
        assert v.url==url
        try:
            body=(old/rel).read_bytes()
            assert hashlib.sha256(body).hexdigest()==v.sha256
            a=parse(body,'json' if rel.endswith('.json') else 'zip')
            trade=v.kind=='klines'
            t,data,stats=interpret(a,trade)
            if len(t):
                month=m.date[t//24].to_period('M')
                assert month.min()==pd.Period(v.month) and month.max()==pd.Period(v.month)
            n=scatter(m,idx[v.symbol],out,t,data,trade)
            records.append([v.symbol,v.kind,v.month,*stats,n])
        except Exception:
            print('Source error',url,flush=True)
            raise
        if num%5000==0:print('parsed',num,flush=True)
    rep=pd.DataFrame(records,columns=['symbol','kind','month','bars','invalid','partial','dup','assigned'])
    print(rep.groupby('kind').sum(numeric_only=True))
    put('bar_counts.csv.gz',rep,SRC)
    # Reuse previously hashed API responses for contracts missing historical monthly mark archives.
    alt=read(ROOT/'research/data9/new_sources.csv',na_filter=False).set_index('sha256')
    missing=sources[(sources.kind==types[1])&(sources.status!='ok')].symbol.unique()
    prior=[]
    for symbol in sorted(missing):
        for path in sorted((old/'round9').glob(symbol+'_*_markPriceKlines_1h.json')):
            raw=path.read_bytes()
            digest=hashlib.sha256(raw).hexdigest()
            url=alt.loc[digest,'url']
            assert isinstance(url,str) and 'markPriceKlines' in url
            a=parse(raw,'json')
            t,x,_=interpret(a,False)
            n=scatter(m,idx[symbol],out,t,x,False,True)
            prior.append(dict(symbol=symbol,url=url,sha256=digest,valid=len(t),addressed=n))
    if prior:put('prior_marks.csv',prior,SRC)
    if (SRC/'witness_sources.csv.gz').exists():
        from reconcile11 import witnesses
        witnesses(m,idx,out)
    # Published post-audit bounds, including venues where the archive is minute-sampled.
    env=np.load(CACHE/'envelope.npz')
    ix=m.addr.ravel()[env['cells']]
    assert (ix>=0).all()
    out[ix,:,4]=np.fmin(out[ix,:,4],env['low'])
    out[ix,:,5]=np.fmax(out[ix,:,5],env['high'])
    if (SRC/'repairs.csv.gz').exists():
        for v in read(SRC/'repairs.csv.gz',na_filter=False).itertuples(index=False):
            body=(CACHE/'repairs'/v.file).read_bytes()
            assert hashlib.sha256(body).hexdigest()==v.sha256
            a=parse(body,'json' if v.file.endswith('.json') else 'zip')
            trade=v.kind=='klines'
            t,data,_=interpret(a,trade)
            scatter(m,idx[v.symbol],out,t,data,trade,True)
    return out

def report(m,x):
    T=m.t
    first=m.date.get_loc('2020-12-01')
    d,j=m.ix,m.jx
    q,b,v,c,lo,hi,mc=np.moveaxis(x,2,0)
    active=d>=first
    good=np.isfinite(q)
    valid=np.isfinite(lo)&np.isfinite(hi)
    eligible=np.zeros(m.shape,bool)
    eligible[1:]=m.old[:-1]&m.eligible[:-1]
    def misses(mask):
        # Store a compact per-day bitmask for patches and provenance.
        return (mask@(1<<np.arange(24,dtype='i'))).astype('i')
    f=pd.DataFrame(dict(symbol=m.symbols[j],date=m.date[d],prev_eligible=eligible[d,j],
          trade=misses(~good),limits=misses(~valid),mark=misses(~np.isfinite(mc)),
          zero=misses(q==0),n=good.sum(1),marks=valid.sum(1)))
    def diff(a,z):return abs(a-z)>np.maximum(.00001,abs(z)*1.e-6)
    far=np.zeros(len(d),bool)
    for k,raw,base in [('quote',q,m.quote),('taker',b,m.taker)]:
        a=np.nansum(raw,1);z=base[d,j]
        mismatch=diff(a,z)&active
        print(k,'complete days differing >1ppm',int((mismatch&good.all(1)).sum()),'all',int(mismatch.sum()))
        far|=mismatch
        f[k+'_hour']=a;f[k+'_day']=z
    f['diff']=far
    f['close_diff']=diff(c[:,-1],m.close[d,j])
    f['mark_diff']=diff(mc[:,-1],m.mark[d,j])
    f['range_diff']=((lo<m.low[d,j,None]*.999)|(hi>m.high[d,j,None]*1.001)).any(1)
    f['session_diff']=False
    for hr in (1,2):
        price,limit=m.tape[:,2*hr-2:2*hr].T
        bar=np.divide(q[:,hr],v[:,hr],out=np.zeros(len(d)),where=v[:,hr]>0)
        cap=np.minimum(v[:,hr-1],v[:,hr])
        f['session_diff']|=(price>=0)&((np.abs(bar-price)>abs(price)*1.e-6+1.e-13)|diff(cap,limit))
    issue=(~good.all(1))|(~valid.all(1))|(~np.isfinite(mc).all(1))|far|f.close_diff|f.mark_diff|f.range_diff|f.session_diff
    put('hour_flags.csv.gz',f[issue&active],SRC)
    print(f[issue&active].groupby(['prev_eligible'])[['diff','close_diff','mark_diff','range_diff','session_diff']].sum())
    for name in ('trade','limits','mark'):
        print('missing',name,((f[name]>0)&active).sum(),'prev eligible',((f[name]>0)&active&f.prev_eligible).sum())
    print('zero',int(((f.zero>0)&active).sum()))
    result=[]
    for yr in range(2021,2027):
        for state in (True,False):
            mask=(m.date.year[d]==yr)&(f.prev_eligible.to_numpy()==state)
            result.append(dict(year=yr,prev_eligible=state,days=int(mask.sum()),hours=int(24*mask.sum()),
                trade=int(good[mask].sum()),bounds=int(valid[mask].sum()),mark=int(np.isfinite(mc[mask]).sum()),
                zeros=int((q[mask]==0).sum()),complete=int(good[mask].all(1).sum()),
                aggregate_diff=int((mask&good.all(1)&far).sum()),execution_diff=int((mask&f.session_diff).sum())))
    put('hour_coverage.csv',result)
    assert (b[good]>=0).all() and (b[good]<=q[good]+1.e-6).all()
    assert (lo[valid]>0).all() and (hi[valid]>=lo[valid]).all()

def save(m,x):
    # Standard NPY members with a reversible byte shuffle. No float rounding.
    target=IN/'hours.npz'
    with zipfile.ZipFile(target,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as f:
        for i,k in enumerate(ORDER):
            z=np.ascontiguousarray(x[:,:,i],dtype='<f8')
            shuffled=np.ascontiguousarray(z.view('u1').reshape(-1,8).T)
            with f.open(k+'.npy','w',force_zip64=True) as buf:np.save(buf,shuffled,allow_pickle=False)
            print(k,'MB',round(f.getinfo(k+'.npy').compress_size/1.e6,1),flush=True)
    with np.load(target) as f:
        for i,k in enumerate(ORDER):
            a=np.ascontiguousarray(f[k].T).view('<f8').reshape(-1,24)
            np.testing.assert_array_equal(a,x[:,:,i])

if __name__=='__main__':
    m=Day()
    x=panel(m)
    report(m,x)
    if '--save' in sys.argv:save(m,x)
