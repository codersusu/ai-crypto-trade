"""Minute-price mechanism check on exactly the frozen OI sample. No new portfolio is selected."""
from interest11 import sample,fetch,CDN,quote,ThreadPoolExecutor
from hours11 import *
from reconcile11 import path
from base11 import OUT
from collections import defaultdict

def plan(s):
    jobs=defaultdict(set)
    for v in s.itertuples(index=False):
        root=v.symbol.rstrip('@')
        for t in (int(v.hour),int(v.hour-1)):
            stamp=ZERO+t*H
            day=str(pd.Timestamp(stamp,unit='ms').date())
            jobs[root,day].add(t%24)
    return [(root,day,sorted(h)) for (root,day),h in sorted(jobs.items())]

def extract(v):
    symbol,day,observations=v
    key=path(symbol,'klines',day,'1m')
    uri=CDN+quote(key)
    body=fetch(key,uri,allow404=True,retain=False)
    if not body:
        # A missing daily object can still be present in the official monthly archive.
        alt=f'data/futures/um/monthly/klines/{symbol}USDT/1m/{symbol}USDT-1m-{day[:7]}.zip'
        fallback=CDN+quote(alt)
        archive=fetch(alt,fallback,allow404=True,retain=False)
        if archive:
            uri,body=fallback,archive
    grid=np.full((1440,3),np.nan)
    dupe=bad=0;digest=''
    if body:
        digest=hashlib.sha256(body).hexdigest()
        a=parse(body,'zip')
        stamp=int(pd.Timestamp(day).value//1000000)
        if '/monthly/' in uri:a=a[(a[:,0]>=stamp)&(a[:,0]<stamp+24*H)]
        t=a[:,0].astype('i8')
        assert (t%60000==0).all() and (t>=stamp).all() and (t<stamp+24*H).all()
        idx=(t-stamp)//60000
        o,h,l,c=a[:,1:5].T
        vol,q=a[:,5],a[:,7]
        keep=np.isfinite(a[:,:11]).all(1)&(a[:,6]==t+59999)&(l>0)&(h>=np.maximum(o,c))&(l<=np.minimum(o,c))
        keep&=(vol>=0)&(q>=0)&((vol>0)==(q>0))&(q>=vol*l*.99999-.01)&(q<=vol*h*1.00001+.01)
        unique,i,count=np.unique(idx,return_index=True,return_counts=True)
        dupe=int((count>1).sum())
        bad=int((~keep).sum())
        i=i[(count==1)&keep[i]]
        grid[idx[i]]=np.column_stack([q[i],vol[i],c[i]])
    meta=dict(symbol=symbol,date=day,url=uri,sha256=digest,valid=int(np.isfinite(grid[:,0]).sum()),bad=bad,duplicates=dupe)
    rows=[]
    for u in observations:
        bar=grid[u*60:(u+1)*60]
        r=dict(symbol=symbol,day=day,utc=u)
        for tag,i,j in [('prior5',55,60),('prior30',30,60),('first',0,1),('fast5',1,6),('fast30',1,31),('hour',0,60)]:
            v=bar[i:j]
            ok=np.isfinite(v).all()
            r[tag+'_q']=float(v[:,0].sum()) if ok else None
            r[tag+'_v']=float(v[:,1].sum()) if ok else None
            r[tag+'_last']=float(v[-1,2]) if ok else None
        rows.append(r)
    return meta,rows

def run():
    m=Day()
    s=sample(m)
    jobs=plan(s)
    print('minute dates',len(jobs))
    if '--download' not in sys.argv:return
    cache=CACHE/'minute_windows.jsonl'
    got={}
    if cache.exists():
        for line in cache.read_text().splitlines():
            if not line:continue
            try:r=json.loads(line)
            except ValueError:continue
            got[r[0]['symbol'],r[0]['date']]=r
    todo=[v for v in jobs if v[:2] not in got or not got[v[:2]][0]['sha256']]
    with cache.open('a') as f,ThreadPoolExecutor(4) as pool:
        f.write('\n')
        for k,r in enumerate(pool.map(extract,todo)):
            f.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n')
            f.flush()
            got[r[0]['symbol'],r[0]['date']]=r
            if (k+1)%500==0:print('minute archives',k+1,flush=True)
    records=[];rows=[]
    for symbol,day,observations in jobs:
        r,items=got[symbol,day]
        assert [x['utc'] for x in items]==observations
        records.append(r);rows.extend(items)
    put('minute_sources.csv.gz',records,SRC)
    put('minute_windows.csv.gz',rows,SRC)
    print('days',len(records),'windows',len(rows),'unavailable',sum(not r['sha256'] for r in records))
if __name__=='__main__':run()
