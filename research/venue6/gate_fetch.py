"""Public Gate futures historical flow. Run python3 gate_fetch.py cache_gate /path/to/repo after preparing the Bybit snapshot."""
from concurrent.futures import ThreadPoolExecutor,as_completed
from urllib.request import urlopen,Request
from urllib.error import HTTPError
from urllib.parse import urlencode
from pathlib import Path
import datetime as dt,time,hashlib,threading,sys,csv,json,gzip
HERE=Path(__file__).resolve().parent
cache=Path(sys.argv[1])
cache.mkdir(parents=True,exist_ok=True)
root=Path(sys.argv[2])
base='https://api.gateio.ws/api/v4/futures/usdt/'
clock=0.;lock=threading.Lock()
sha=lambda b:hashlib.sha256(b).hexdigest()
def get(path):
    global clock
    url=base+path
    name=cache/(sha(url.encode())+'.gz')
    if name.exists():
        with gzip.open(name,'rb') as f:stamp=f.readline().decode().strip();raw=f.read()
    else:
        for i in range(5):
            with lock:
                t=max(time.monotonic(),clock);clock=t+.17
            time.sleep(max(0,t-time.monotonic()))
            try:
                with urlopen(Request(url,headers={'Accept':'application/json'}),timeout=15) as f:raw=f.read()
                data=json.loads(raw)
                assert isinstance(data,list),str(data)[:160]
                break
            except HTTPError as e:
                if e.code in [400,403,404] or i==4:raise
                if e.code==429:
                    with lock:clock=max(clock,time.monotonic()+max(30,int(e.headers.get('Retry-After','30'))))
                else:time.sleep(2**i)
            except (OSError,ValueError):
                if i==4:raise
                time.sleep(2**i)
        stamp=dt.datetime.now(dt.timezone.utc).isoformat()
        with gzip.open(name.with_suffix('.tmp'),'wb') as f:f.write((stamp+'\n').encode());f.write(raw)
        name.with_suffix('.tmp').replace(name)
    return json.loads(raw),(url,sha(raw),stamp)
def fetch(s):
    k=s+'_USDT'
    data,ref=get('contract_stats?'+urlencode(dict(contract=k,interval='1d',limit=180,**{'from':1783036800})))
    assert all(int(x['time'])%86400==0 for x in data)
    return [(s,int(x['time']),x.get('long_taker_size'),x.get('short_taker_size'),x.get('lsr_taker'),x.get('mark_price')) for x in data if 1783036800<=int(x['time'])<1798329600],ref
def symbols(p):
    with p.open() as f:return {x['symbol'] for x in csv.DictReader(f) if x.get('sample','True')=='True'}
def main():
    directory,info=get('contracts')
    # Include the extended sample, beyond the original 240 flagged names.
    with (HERE/'inputs/frozen/perp_rules.csv').open() as f:by={x['symbol'] for x in csv.DictReader(f)}
    bn=set().union(*(symbols(root/'inputs'/n/'contracts.csv') for n in ('data','extra','third','fourth','fresh')))
    inst=sorted({x['name'][:-5] for x in directory if x['name'].endswith('_USDT') and not x.get('in_delisting') and x.get('type')=='direct'} & by & bn)
    print('Gate universe',len(directory),len(inst),flush=True)
    assert len(inst)>0
    out=[];refs=[info];fail=[]
    with ThreadPoolExecutor(5) as ex:
        jobs={ex.submit(fetch,s):s for s in inst}
        for i,future in enumerate(as_completed(jobs)):
            try:
                rows,source=future.result()
                out+=rows;refs.append(source)
            except Exception as e:
                print(jobs[future],str(e),flush=True);fail.append(jobs[future])
            if i%30==0:print(i,len(out),flush=True)
    print('Failed',fail,flush=True)
    dest=HERE/'inputs/gate';dest.mkdir(parents=True,exist_ok=True)
    with gzip.open(dest/'stats.csv.gz','wt') as f:
        w=csv.writer(f);w.writerow(['symbol','time','long','short','ratio','mark']);w.writerows(sorted(out))
    with (dest/'sources.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['url','sha256','utc']);w.writerows(sorted(refs))
    with (dest/'universe.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['symbol','downloaded']);w.writerows([[s,s not in fail] for s in inst])
if __name__=='__main__':main()
