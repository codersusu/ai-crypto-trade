"""Re-aggregate daily exchange series from one-hour bars (archive, then a short REST tail).
The selection uses raw volume and existence only. Never pass an ex-post sampling mask to signals.
"""
from archive import *
from histories import store
from collections import defaultdict
def eligible(side):
    if side=='perp':
        x=raw('klines');x['date']=pd.to_datetime(x.time,unit='ms')
        threshold=5e6
    else:
        x=pd.read_csv(LAB/'inputs/spot/bn.csv.gz',na_filter=False,parse_dates=['date']);threshold=2e6
    q=x.pivot(index='date',columns='symbol',values='quote').where(lambda t:t>0)
    # Check every month of names once liquid enough to enter the broad rank universe, with warmup.
    good=q.rolling(30).median().ge(threshold)&q.ge(threshold/4)
    if side=='spot':good&=q.rolling(30).median().where(good).rank(axis=1,ascending=False).le(70)
    need=good.rolling(16,min_periods=1).max().iloc[::-1].rolling(46,min_periods=1).max().iloc[::-1]
    return set((s,d) for d,s in need.groupby(need.index.to_period('M')).max().stack().loc[lambda t:t>0].index if str(d)>='2020-09')
def taskset():
    out=[];dates=available()
    p=eligible('perp')
    for s,xc in [('perp',p),('spot',eligible('spot')|{(s[4:] if s.startswith('1000') else s,d) for s,d in p})]:
        old=official()
        for x,d in xc:
            if str(d) in dates.get((s,x),[]) or str(d)=='2026-12' and (s,x) in dates:
                out.append((s,x,'klines','1h',str(d)))
    for s,x,kind,step,d in recovery(dates):
        if kind=='klines':out.append((s,x,'klines','1h',d))
    # Extra cross-check for the entire months containing an implausible VWAP, not only the 17 rows.
    for s,x in dates:
        if s=='perp':
            for d in ('2023-09','2023-11'):
                if d in dates[s,x]:out.append((s,x,'klines','1h',d))
    return sorted(set(out))
def tail(args):
    side,x,typ,step,d=args
    a=int(pd.Timestamp(d,tz='UTC').timestamp()*1000)
    r=list(apipages('tail_'+side,side,x,'klines',step,a,END))
    assert len(r)==1
    meta,obs=r[0]
    return [dict(side=side,symbol=x,kind=typ,step=step,month=d,sha256=meta['sha256'],url=meta['url'])]
def getbartape(src):
    s,x,k,i,d=[src[j] for j in ('side','symbol','kind','step','month')]
    if d=='2026-12':
        a=int(pd.Timestamp(d,tz='UTC').timestamp()*1000)
        data=(CACHE/('tail_'+s)/(x+f'_{a}_{END}_klines_1h.json')).read_bytes()
        assert sha(data)==src['sha256']
        return json.loads(data)
    path,_=archive_file((s,x,k,i,d));data=(CACHE/path).read_bytes()
    assert sha(data)==src['sha256']
    return csvzip(data)
def run(work,group):
    if group=='dec':
        work=[t for t in work if t[-1]=='2026-12']
        fn=tail
    else:
        work=[t for t in work if t[-1]!='2026-12' and (
            (group=='priority')==(t[0]=='perp' and t[-1] in ('2023-09','2023-11')))]
        fn=archive
    print(group,len(work),flush=True)
    records=jobs(work,fn,workers=6 if group=='dec' else 10)
    records.sort(key=lambda r:r['url'])
    write(IN/f'hours_{group}_sources.csv',records)
    print(group,'absent ZIPs',sum(not r['sha256'] for r in records),flush=True)
    assert len(records)==len(work)
if __name__=='__main__':
    args=taskset();print(Counter(a[0] for a in args),flush=True)
    for k in sys.argv[1:]:
        assert k in ('core','priority','dec')
        run(args,k)
