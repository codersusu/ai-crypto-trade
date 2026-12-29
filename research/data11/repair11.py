"""Identify full-hour gaps with second-source API or day/month comparisons.
A failure is visible. No synthetic observations are created.
"""
from hours11 import *
from sources11 import fetch,FAPI,urlencode,CDN,quote
from concurrent.futures import ThreadPoolExecutor
from urllib.error import HTTPError

def query(obj):
    s,d,k=obj
    start=int(pd.Timestamp(d,tz='UTC').timestamp()*1000)
    end=start+24*H
    url=FAPI+k+'?'+urlencode(dict(symbol=s+'USDT',startTime=start,endTime=end-1,interval='1h',limit=24))
    path='r11_'+k+'/'+s+'_'+d+'.json'
    try:body=fetch(path,url,allow404=True)
    except HTTPError as exc:
        if exc.code!=400:raise
        body=b''
    if not body:return obj,None
    a=parse(body,'json')
    if not len(a):return obj,None
    t,values,stats=interpret(a,k==types[0])
    assert (t*H+ZERO>=start).all() and (t*H+ZERO<end).all()
    key=hashlib.sha256(body).hexdigest()
    filename=key+'.json'
    (CACHE/'repairs'/filename).write_bytes(body)
    return obj,dict(symbol=s,date=d,kind=k,file=filename,url=url,sha256=key,rows=len(t),invalid=stats[1])

def needs():
    unresolved=read(SRC/'hour_flags.csv.gz',na_filter=False)
    direct=[]
    m=Day()
    where={j:i for i,j in enumerate(m.symbols)}
    for r in unresolved.itertuples(index=False):
        for k,mask in zip(types,[r.trade,r.mark|r.limits]):
            if not mask:continue
            d,j=m.date.get_loc(r.date),where[r.symbol]
            valid=m.valid[:,j]
            internal=d>0 and d+1<len(valid) and valid[d-1] and valid[d+1]
            if internal or r.prev_eligible:
                direct.append((r.symbol.rstrip('@'),r.date,k))
    return sorted(set(direct))

def run():
    (CACHE/'repairs').mkdir(exist_ok=True,parents=True)
    tasks=needs()
    print('gaps',len(tasks),flush=True)
    if '--fill' not in sys.argv:return
    got=[];missing=[]
    if (SRC/'repairs.csv.gz').exists():got=read(SRC/'repairs.csv.gz',na_filter=False).to_dict('records')
    already={(r['symbol'],r['date'],r['kind']) for r in got}
    with ThreadPoolExecutor(4) as executor:
        for i,(job,r) in enumerate(executor.map(query,[t for t in tasks if t not in already])):
            if r:got.append(r)
            else:missing.append(job)
            if (i+1)%100==0:print('checked',i+1,flush=True)
    print('verified',len(got),'missing',len(missing),missing[:5])
    if got:put('repairs.csv.gz',pd.DataFrame(got).sort_values(['symbol','date','kind']),SRC)
if __name__=='__main__':run()
