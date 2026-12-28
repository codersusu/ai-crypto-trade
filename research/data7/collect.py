"""Public market data recovery and cross-checks, with caches. See METHODS for reproducibility limits."""
from catalog import *
import zipfile,io,gzip,threading,random,math
from concurrent.futures import ThreadPoolExecutor,as_completed
from urllib.error import HTTPError
from urllib.parse import urlencode
import pandas as pd
import numpy as np
from collections import Counter
CACHE=HERE/'cache'
S3='https://s3-ap-northeast-1.amazonaws.com/data.binance.vision?delimiter=/&prefix='
CDN='https://data.binance.vision/'
FAPI='https://fapi.binance.com/fapi/v1/'
SPOT='https://data-api.binance.vision/api/v3/'
BASE={'perp':'futures/um','spot':'spot'}
DAY=86400000
HOUR=3600000
END=1798329600000
FIRST=1577836800000
NONCOIN=['BLUEBIRD','DOTECO','FOOTBALL']
SRC=['data','extra','third','fourth','fresh']
def raw(k,fields=None):
    rows=[]
    for src in SRC:
        a=pd.read_csv(LAB/'inputs'/src/(k+'.csv.gz'),keep_default_na=False,na_values=[''],usecols=fields)
        if src!='data':a=a[~a.symbol.isin(['BTC','ETH'])]
        rows.append(a)
    return pd.concat(rows,ignore_index=True)
def names():
    orig={x['symbol'] for x in load(LAB/'inputs/spot/bn_symbols.csv') if x['pool']=='include'}
    return sorted((a['side'],a['symbol']) for a in load(IN/'assets.csv') if int(a['monthly']) and (
        (a['side']=='perp' and (int(a['original']) or (not int(a['api']) and a['symbol'] not in NONCOIN))) or
        (a['side']=='spot' and (a['symbol'] in orig or not int(a['api'])))))
locks={k:threading.Lock() for k in ['s3','api','fund']};nexttime=Counter()
def fetch(key,url,allow404=False,retain=True):
    p=CACHE/key
    if p.exists():return p.read_bytes()
    p.parent.mkdir(exist_ok=True,parents=True)
    typ='s3' if not url.startswith((FAPI,SPOT)) else ('fund' if 'fundingRate' in url else 'api')
    for retry in range(5):
        with locks[typ]:
            delay=nexttime[typ]-time.monotonic()
            if delay>0:time.sleep(delay)
            nexttime[typ]=time.monotonic()+dict(s3=.13,api=.27,fund=.83)[typ]
        try:
            with urlopen(url,timeout=90 if '/daily/trades/' in url else 32) as f:b=f.read()
            if url.startswith(CDN):
                with zipfile.ZipFile(io.BytesIO(b)) as z:
                    assert len(z.namelist())==1 and not z.testzip()
            elif url.startswith(S3):ET.fromstring(b)
            else:assert isinstance(json.loads(b),list)
            if retain:
                temp=p.with_name(p.name+'.part')
                temp.write_bytes(b);temp.replace(p)
            return b
        except HTTPError as e:
            if allow404 and e.code==404:return b''
            if e.code in [400,403,404,418] or retry==4:raise
            if e.code==429:
                with locks[typ]:nexttime[typ]=max(nexttime[typ],time.monotonic()+max(60,int(e.headers.get('Retry-After','60'))))
        except (OSError,ValueError,zipfile.BadZipFile):
            if retry==4:raise
        time.sleep(2**retry)
def jobs(items,fn,workers=10):
    items=sorted(set(items));out=[];bad=[]
    with ThreadPoolExecutor(workers) as pool:
        futures={pool.submit(fn,k):k for k in items}
        for j,q in enumerate(as_completed(futures)):
            try:out+=q.result()
            except Exception as e:
                bad.append((futures[q],str(e)));print('error',futures[q],str(e)[:120],flush=True)
            if j%100==99 or j+1==len(items):print(j+1,'of',len(items),'failed',len(bad),flush=True)
    if bad:print('retry required',len(bad),flush=True)
    return out
def key(side,sym,kind,step='1d'):
    return 'data/'+BASE[side]+'/monthly/'+kind+'/'+sym+'USDT/'+(step+'/' if kind!='fundingRate' else '')
def listing(a):
    s,x=a;prefix=key(s,x,'klines');url=S3+quote(prefix)
    b=fetch('lists/'+s+'/'+x+'.xml',url)
    doc=ET.fromstring(b)
    assert doc.findtext('./{*}IsTruncated')=='false'
    files=[v.text for v in doc.findall('./{*}Contents/{*}Key') if v.text.endswith('.zip')]
    months=[f[-11:-4] for f in files if '2019-01'<=f[-11:-4]<'2026-12']
    return [dict(side=s,symbol=x,months=' '.join(months),sha256=sha(b),url=url)]
def index():
    rows=jobs(names(),listing)
    write(IN/'calendar.csv',sorted(rows,key=lambda a:(a['side'],a['symbol'])))
    assert len(rows)==len(names())
def archive_file(args):
    side,x,typ,step,month=args
    path=key(side,x,typ,step)+x+'USDT-'+(step if typ!='fundingRate' else 'fundingRate')+'-'+month+'.zip'
    return path,CDN+quote(path)
def archive(args):
    side,x,typ,step,month=args
    path,url=archive_file(args)
    b=fetch(path,url,allow404=True)
    return [dict(side=side,symbol=x,kind=typ,step=step,month=month,sha256=sha(b) if b else '',url=url)]
def csvzip(b):
    with zipfile.ZipFile(io.BytesIO(b)) as z:
        with z.open(z.namelist()[0]) as src:
            return [line for line in csv.reader(io.TextIOWrapper(src,encoding='utf-8-sig')) if line and line[0].isdigit()]
def apipages(name,side,sym,kind,step,a,b):
    url=(FAPI if side=='perp' else SPOT)+kind+'?'
    assert sym.isalnum() and step in ['8h','2h','1h','1d']
    for i in range(100):
        if a>=b:return
        uri=url+urlencode(dict(symbol=sym+'USDT',startTime=a,endTime=b-1,limit=1000))
        if kind!='fundingRate':uri+='&interval='+step
        tag=name+'/'+sym+f'_{a}_{b}_{kind}_{step}.json'
        data=fetch(tag,uri)
        obj=json.loads(data)
        yield dict(symbol=sym,kind=kind,step=step,start=a,stop=b,sha256=sha(data),url=uri),obj
        if len(obj)<1000:return
        stamp=obj[-1][0] if kind!='fundingRate' else obj[-1]['fundingTime']
        assert stamp>=a
        a=stamp+1
    raise ValueError('pagination limit')
def bounds(f):
    for sym,g in f.groupby('symbol'):
        t=(g.time//HOUR)*HOUR
        for period in (8,2,1):
            aligned=t[t%(period*HOUR)==0];t=t[t%(period*HOUR)!=0]
            if len(aligned):yield sym,str(period)+'h',int(aligned.min()),int(aligned.max())+1
def getmarks(args):
    x,step,a,b=args
    rows=[];slots=[]
    for src,obs in apipages('marks','perp',x,'markPriceKlines',step,a,b):
        rows.append(src)
        for t,o,h,l,c,*rest in obs:slots.append([x,t,float(o),float(h),float(l),float(c),step])
    return [(rows,slots)]
def marks():
    f=raw('fundingRate')
    bad=f[(f.mark.fillna(0)<=0)&(f.time<END)]
    wants=list(bounds(bad))
    found=jobs(wants,getmarks,6)
    logs=[s for r in found for s in r[0]]
    write(HERE/'marks_sources.csv',sorted(logs,key=lambda s:(s['symbol'],s['step'],s['start'])))
    x=pd.DataFrame([s for r in found for s in r[1]],columns='symbol time o h l c step'.split())
    x=x.sort_values(['symbol','time','step']).drop_duplicates(['symbol','time'],keep='last')
    x=x.merge(bad.assign(time=bad.time//HOUR*HOUR)[['symbol','time']],validate='one_to_one')
    print('settlement observations',len(x),'of',len(bad),'needed')
    x.to_csv(IN/'marks.csv.gz',index=False,compression=dict(method='gzip',mtime=0))
    assert len(found)==len(wants)
if __name__=='__main__':
    for job in sys.argv[1:]:{'index':index,'marks':marks}[job]()
