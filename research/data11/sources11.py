"""Index archived Binance USD-M hours. Network traffic only with --fill."""
from pathlib import Path
import sys,json,hashlib
import pandas as pd
import numpy as np
from urllib.parse import quote,urlencode
from concurrent.futures import ThreadPoolExecutor
src=Path(__file__).resolve().parent
repo=src.parents[1]
old=repo/'research/data7/cache'
cache=repo/'cache/round11'
sys.path.insert(0,str(repo/'research/data7'))
from collect import fetch,END,FAPI,CDN
types=['klines','markPriceKlines']

def paths(sym,month,k):
    if month=='2026-12':
        start=1796083200000
        key=('tail_perp' if k=='klines' else 'mark_tail')+f'/{sym}_{start}_{END}_{k}_1h.json'
        url=FAPI+k+'?'+urlencode(dict(symbol=sym+'USDT',startTime=start,endTime=END-1,limit=1000,interval='1h'))
    else:
        key=f'data/futures/um/monthly/{k}/{sym}USDT/1h/{sym}USDT-1h-{month}.zip'
        url=CDN+quote(key)
    return key,url

def keys():
    with np.load(src/'inputs/calendar.npz') as f:
        codes=f['symbols']; t,j=divmod(f['cells'],len(codes))
        month=f['days'].astype('datetime64[M]').astype(str)
    valid=month[t]>='2020-12'
    a=pd.DataFrame({'sym':np.char.rstrip(codes,'@')[j[valid]],'month':month[t[valid]]})
    b=a.value_counts(sort=False)
    return [(s,d,k,n) for (s,d),n in b.items() for k in types]

def one(task):
    s,d,k,n=task
    key,url=paths(s,d,k)
    was=(old/key).is_file()
    body=b''
    try:
        if was or '--fill' in sys.argv:
            body=fetch(key,url,allow404=True)
        status='ok' if body else ('missing' if '--fill' in sys.argv else 'uncached')
    except Exception as e:
        status=str(e)[:80]
    return (s,d,k,n,url,hashlib.sha256(body).hexdigest() if body else '',status)

def main():
    tasks=keys()
    empty=[g for g in tasks if not (old/paths(*g[:3])[0]).is_file()]
    print('monthly hours',len(tasks),'missing',len(empty),'dec',sum(x[1]=='2026-12' for x in empty))
    if '--count' in sys.argv:return
    got=[]
    todo=sorted(tasks,key=lambda g:((old/paths(*g[:3])[0]).is_file(),g[1]!='2026-12',g[1],g[0],g[2]))
    with ThreadPoolExecutor(6) as pool:
        for i,v in enumerate(pool.map(one,todo)):
            got.append(v)
            if (i+1)%500==0:print(i+1,flush=True)
    data=pd.DataFrame(got,columns=['symbol','month','kind','days','url','sha256','status']).sort_values(['symbol','month','kind'])
    print(data.groupby(['kind','status']).size().head(15))
    # Verify all existing published hashes on their canonical URLs.
    a=pd.read_csv(repo/'research/data7/download_index.csv.gz',na_filter=False).query("sha256!=''")
    z=data.query("status=='ok'").merge(a,on='url')
    print('earlier reference checks',len(z),'disagree',(z.sha256_x!=z.sha256_y).sum())
    assert (z.sha256_x==z.sha256_y).all()
    data.to_csv(src/'sources.csv.gz',index=False,compression={'method':'gzip','mtime':0})

if __name__=='__main__':main()
