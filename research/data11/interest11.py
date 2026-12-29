"""One explanatory sample. No result or future popularity determines event selection."""
from hours11 import *
from sources11 import fetch,CDN,quote
from base11 import SEED,OUT
import csv,math
from concurrent.futures import ThreadPoolExecutor

def sample(m):
    p=read(OUT/'pulses.csv.gz').sort_values(['hour','id'])
    p=p[p.imbalance.abs()>=.10].copy()
    p['sign']=np.where(p.imbalance>0,'L','S')
    p['symbol']=m.symbols[p.id]
    last={}
    active=[]
    for u,j,k in zip(p.hour,p.id,p.sign):
        ok=u-last.get((j,k),-100000)>=24
        if ok:last[j,k]=u
        active.append(ok)
    cold=p[p.cold&np.array(active)]
    rng=np.random.default_rng(SEED)
    parts=[]
    for side in ('L','S'):
        x=cold[cold.sign==side]
        idx=rng.choice(len(x),min(len(x),4096),replace=False)
        parts.append(x.iloc[idx])
    s=pd.concat(parts).sort_values(['hour','id']).reset_index(drop=True)
    s=s[['hour','id','symbol','sign']]
    for minutes in (65,5):
        s['before'+str(minutes)]=(m.datehour(s.hour)-pd.Timedelta(minutes=minutes)).strftime('%Y-%m-%d %H:%M:%S')
    return s

def tasks(s):
    return sorted(set((v.symbol.rstrip('@'),stamp[:10]) for v in s.itertuples(index=False)
                for stamp in (v.before5,v.before65)))

def metric(params):
    symbol,day=params
    path=f'data/futures/um/daily/metrics/{symbol}USDT/{symbol}USDT-metrics-{day}.zip'
    uri=CDN+quote(path)
    body=fetch(path,uri,allow404=True,retain=False)
    vals={}
    bad=dups=clash=other=0
    digest=''
    if body:
        digest=hashlib.sha256(body).hexdigest()
        z=zipfile.ZipFile(io.BytesIO(body))
        for r in csv.DictReader(io.TextIOWrapper(z.open(z.namelist()[0]),encoding='utf-8-sig')):
            t=r['create_time']
            if not t.startswith(day) or r['symbol']!=symbol+'USDT':
                other+=1
                continue
            try:x=float(r['sum_open_interest'])
            except (ValueError,TypeError):x=math.nan
            if not math.isfinite(x) or x<=0:
                bad+=1
                x=None
            if t in vals:
                dups+=1
                if x!=vals[t]:
                    clash+=1
                    x=None
            vals[t]=x
    summary=dict(symbol=symbol,date=day,url=uri,sha256=digest,valid=sum(v is not None for v in vals.values()),
                 invalid=bad,duplicates=dups,conflicts=clash,other=other)
    # Retain exactly the two requested minute stamps, not a reconstruction from neighbors.
    keep={k:v for k,v in vals.items() if k.endswith(':55:00')}
    return summary,keep

def run():
    m=Day()
    s=sample(m)
    queue=tasks(s)
    print('predeclared sample',len(s),'jobs',len(queue))
    if '--download' not in sys.argv:return
    cache=CACHE/'metrics'
    cache.mkdir(exist_ok=True,parents=True)
    def job(x):
        sym,day=x
        target=cache/(sym+'_'+day+'.json')
        if target.exists():return json.loads(target.read_text())
        result=metric(x)
        raw=json.dumps(result,ensure_ascii=False,allow_nan=False)
        tmp=target.with_suffix('.tmp')
        tmp.write_text(raw)
        tmp.replace(target)
        return result
    all_values={}
    sources=[]
    with ThreadPoolExecutor(5) as pool:
        for i,(summary,data) in enumerate(pool.map(job,queue)):
            symbol=summary['symbol']
            sources.append(summary)
            all_values.update({(symbol,k):v for k,v in data.items()})
            if (i+1)%500==0:print('interest',i+1,flush=True)
    for k in [65,5]:
        s['oi'+str(k)]=[all_values.get((sym.rstrip('@'),stamp),np.nan)
                    for sym,stamp in zip(s.symbol,s['before'+str(k)])]
    s['oi_change']=s.oi5/s.oi65-1
    print(s.groupby('sign').oi_change.agg(['count','mean','median']))
    put('interest_sources.csv.gz',sources,SRC)
    put('interest.csv.gz',s,SRC)
if __name__=='__main__':run()
