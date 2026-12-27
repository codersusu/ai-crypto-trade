"""Public Gate futures candle checks. Run python3 gate_audit.py cache_gate /path/to/repo after gate_fetch.py."""
from gate_fetch import *
dest=HERE/'inputs/gate';dest.mkdir(parents=True,exist_ok=True)
with (dest/'universe.csv').open() as f:inst=[r['symbol'] for r in csv.DictReader(f) if r['downloaded']=='True']
def bars(symbol):
    rows,info=get('candlesticks?contract='+symbol+'_USDT&interval=1d&from=1783036800&to=1798329599')
    return [[symbol,r['t'],r['v'],r['o'],r['c'],r['sum']] for r in rows],info
out=[];src=[]
with ThreadPoolExecutor(5) as ex:
    jobs={ex.submit(bars,s):s for s in inst}
    for i,future in enumerate(as_completed(jobs)):
        try:
            rows,ref=future.result()
            out+=rows;src.append(ref)
        except Exception as e:print(jobs[future],str(e),flush=True)
        if i%50==0:print(i,len(out),flush=True)
with gzip.open(dest/'bars.csv.gz','wt') as f:
    w=csv.writer(f);w.writerow(['symbol','time','volume','o','c','quote']);w.writerows(sorted(out))
with (dest/'bar_sources.csv').open('w') as f:
    w=csv.writer(f);w.writerow(['url','sha256','utc']);w.writerows(sorted(src))
