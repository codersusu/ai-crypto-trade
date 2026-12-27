"""Bybit V5 historical extension, adapted from the fourth-round fetch.py. Run python3 fetch.py cache /path/to/crypto4."""
import sys, json, os, datetime as dt, csv, gzip, hashlib, threading, time, ssl
from concurrent.futures import ThreadPoolExecutor,as_completed
from urllib.request import urlopen
from urllib.error import HTTPError
from urllib.parse import urlencode
from pathlib import Path
day=86400000
begin=1717200000000
end=1798329599999
root=Path(__file__).resolve().parent/'inputs'/'extra'
root.mkdir(parents=True,exist_ok=True)
cache=Path(sys.argv[1])
cache.mkdir(exist_ok=True,parents=True)
base='https://api.bybit.com/v5/market/'
lock=threading.Lock();next_t=0;ctx=ssl.create_default_context()
def sha(b):return hashlib.sha256(b).hexdigest()
def get(url):
    global next_t
    dest=cache/(sha(url.encode())+'.gz')
    if dest.exists():
        with gzip.open(dest,'rb') as f:stamp=f.readline().decode().strip();raw=f.read()
    else:
        for i in range(6):
            with lock:
                start=max(next_t,time.monotonic());next_t=start+.075
            time.sleep(max(0,start-time.monotonic()))
            try:
                with urlopen(url,timeout=22,context=ctx) as r:raw=r.read()
                data=json.loads(raw)
                if data['retCode'] in (10006,10429,10016):
                    with lock:next_t=max(next_t,time.monotonic()+3)
                    time.sleep(3);continue
                if data['retCode']: raise ValueError([url,data])
                break
            except HTTPError as e:
                if e.code in (403,404,400) or i==5:raise
                if e.code==429:
                    with lock:next_t=max(next_t,time.monotonic()+max(30,int(e.headers.get('Retry-After','30'))))
                else:time.sleep(2**i)
            except (OSError,ValueError):
                if i==5:raise
                time.sleep(2**i)
        else:raise RuntimeError(url)
        stamp=dt.datetime.now(dt.timezone.utc).isoformat()
        with gzip.open(dest.with_suffix('.tmp'),'wb',compresslevel=2) as f:f.write((stamp+'\n').encode());f.write(raw)
        dest.with_suffix('.tmp').replace(dest)
    return json.loads(raw)['result'],(url,sha(raw),stamp)
def pages(s,kind,observed=None):
    fund=kind=='fund'
    n=200 if fund else 1000
    t=end;res=[];refs=[]
    if observed:t=max(observed)
    for i in range(400):
        kw=dict(category='linear',symbol=s+'USDT')
        if fund:kw.update(limit=n,endTime=t)
        else:kw.update(interval={'price':'D','mark':'240','hour':'60'}[kind],limit=n,end=t)
        url=base+('funding/history' if fund else 'kline' if kind=='price' else 'mark-price-kline')+'?'+urlencode(kw)
        data,ref=get(url);refs.append(ref)
        rows=data['list']
        if not rows:break
        assert data.get('symbol',s+'USDT')==s+'USDT'
        if fund:
            assert all(x['symbol']==s+'USDT' for x in rows)
            rec=[(int(x['fundingRateTimestamp']),x['fundingRate']) for x in rows]
        else:
            rec=[(int(x[0]),*x[1:5],x[6] if kind=='price' else '0') for x in rows]
        assert all(z[0]<=t for z in rec)
        assert all(x[0]>y[0] for x,y in zip(rec,rec[1:]))
        res.extend(z for z in rec if z[0]>=begin)
        t=rec[-1][0]-1
        if t<begin or len(rec)<n:break
        if observed:
            left=[x for x in observed if x<=t]
            if not left:break
            t=max(left)
    else:raise RuntimeError('pagination exceeded')
    return res[::-1],refs
def fetch(pair):
    s,kind=pair
    dest=cache/(s+'_'+kind+'.json.gz')
    if dest.exists():return
    rows,log=pages(s,kind)
    if kind=='fund':
        need=[t for t,r in rows if t%(day//6)]
        if need:
            extra,refs=pages(s,'hour',need)
            log.extend(refs)
            hm={k[0]:k[1] for k in extra}
            rows=[(t,r,hm.get(t,'')) for t,r in rows]
        else:rows=[(*k,'') for k in rows]
    with gzip.open(dest.with_suffix('.tmp'),'wt',compresslevel=2) as f:json.dump((rows,log),f)
    dest.with_suffix('.tmp').replace(dest)
def write(pool):
    def load(s,k):
        with gzip.open(cache/(s+'_'+k+'.json.gz'),'rt') as f:return json.load(f)
    with (root/'sources.csv').open('w') as f,gzip.open(root/'klines.csv.gz','wt') as a,gzip.open(root/'markPriceKlines.csv.gz','wt') as b,gzip.open(root/'fundingRate.csv.gz','wt') as c:
        refs=csv.writer(f);refs.writerow(['url','sha256','utc'])
        wa,wb,wc=map(csv.writer,(a,b,c));wa.writerow('symbol time o h l c quote'.split());wb.writerow('symbol time o h l c quote'.split());wc.writerow('symbol time rate mark'.split())
        for s in pool:
            p,lp=load(s,'price');m,lm=load(s,'mark');fr,lf=load(s,'fund')
            refs.writerows(lp+lm+lf)
            for x in p:wa.writerow([s]+x)
            opens={};d={}
            for t,o,h,l,cl,q in m:
                assert t%(day//6)==0
                opens[t]=o
                k=t//day*day
                if k not in d:d[k]=[o,h,l,cl,0]
                r=d[k]
                if float(h)>float(r[1]):r[1]=h
                if float(l)<float(r[2]):r[2]=l
                r[3]=cl
            for k,v in sorted(d.items()):wb.writerow([s,k]+v)
            for t,rate,op in fr:wc.writerow([s,t,rate,opens.get(t,op)])

def run():
    with (Path(sys.argv[2])/'inputs'/'transfer'/'selection.csv').open() as f:
        pool=[x['symbol'] for x in csv.DictReader(f) if x['rule']=='unused']
    assert len(set(pool))==len(pool)==252
    failed=[]
    tasks=[(s,k) for k in ['price','mark','fund'] for s in pool]
    with ThreadPoolExecutor(12) as ex:
        jobs={ex.submit(fetch,pair):pair for pair in tasks}
        for i,j in enumerate(as_completed(jobs)):
            try:j.result()
            except Exception as e:print(jobs[j],repr(e),flush=True);failed.append(jobs[j])
            if i%15==0:print(i,jobs[j],time.ctime(),flush=True)
    assert not failed,failed
    write(pool)
if __name__=='__main__':run()
