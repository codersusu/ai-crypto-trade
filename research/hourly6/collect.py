"""Public Binance USD-M / cash hourly data. No authentication or trading calls."""
from pathlib import Path
import argparse,calendar,datetime as dt,threading,gzip,json,hashlib,time,os
from urllib.request import urlopen
from urllib.parse import urlencode
from urllib.error import HTTPError
from concurrent.futures import ThreadPoolExecutor,as_completed
HERE=Path(__file__).resolve().parent
CACHE=HERE/'cache'
UTC=dt.timezone.utc
def location(key):
    sym,month=key
    return CACHE/(sym+'_'+month+'.gz')
def endpoints(key):
    sym,month=key; cat,base=sym.split('.',1)
    assert cat in ('s','p') and base.isalnum()
    y,m=map(int,month.split('-'))
    a=dt.datetime(y,m,1,tzinfo=UTC)
    b=min(a+dt.timedelta(days=calendar.monthrange(y,m)[1]),dt.datetime(2026,12,27,tzinfo=UTC))
    assert dt.datetime(2025,1,1,tzinfo=UTC)<=a<b
    domain='https://fapi.binance.com/fapi/v1/klines?' if cat=='p' else 'https://data-api.binance.vision/api/v3/klines?'
    return domain+urlencode(dict(symbol=base+'USDT',startTime=int(a.timestamp())*1000,endTime=int(b.timestamp())*1000-1,limit=1000,interval='1h'))
lock=threading.Lock();start=[0.]
def fetch(key,prior=None):
    file=location(key)
    url=endpoints(key)
    if file.exists():
        rec=json.load(gzip.open(file)); assert rec['url']==url
        return 'existing'
    s,month=key
    if prior and s.startswith('p.'):
        source=Path(prior)/(s[2:]+'_'+month+'.gz')
        if source.exists():
            rec=json.load(gzip.open(source))
            assert rec['url']==url and rec['symbol']==s[2:]
            rec['symbol']=s
            with gzip.open(file,'wt') as f:json.dump(rec,f)
            return 'prior'
    for i in range(5):
        with lock:
            delta=start[0]-time.monotonic()
            if delta>0:time.sleep(delta)
            start[0]=time.monotonic()+.315
        try:
            with urlopen(url,timeout=22) as f:data=f.read()
            bars=json.loads(data)
            assert isinstance(bars,list)
            break
        except HTTPError as e:
            if e.code in [400,403,404,418] or i==4:raise
            if e.code==429:
                with lock:start[0]=max(start[0],time.monotonic()+max(60,int(e.headers.get('Retry-After','60'))))
        except OSError:
            if i==4:raise
        time.sleep(2**i)
    rec=dict(symbol=s,month=month,url=url,hash=hashlib.sha256(data).hexdigest(),
        bars=[[v[0],v[5],v[7],v[1],v[4]] for v in bars if (v[0]//3600000)%24 in (0,1,2)])
    with gzip.open(file.with_suffix('.tmp'),'wt') as f:json.dump(rec,f)
    file.with_suffix('.tmp').replace(file)
    return 'download'
def collect(keys,prior=None):
    CACHE.mkdir(exist_ok=True)
    stats={}
    with ThreadPoolExecutor(5) as pool:
        jobs={pool.submit(fetch,k,prior):k for k in sorted(keys)}
        for i,j in enumerate(as_completed(jobs)):
            try:result=j.result()
            except Exception as e:
                print(jobs[j],str(e),flush=True);result='error'
            stats[result]=stats.get(result,0)+1
            if i%100==99:print(i+1,stats,flush=True)
    print('done',stats,flush=True)
    return stats
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--prior',type=Path)
    ap.add_argument('--list',type=Path,default=HERE/'requests.tsv')
    args=ap.parse_args()
    pairs={tuple(v.split('\t')) for v in args.list.read_text().splitlines() if v}
    if collect(pairs,args.prior).get('error'):raise SystemExit(1)
