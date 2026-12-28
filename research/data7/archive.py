"""Small public ZIP files from the Binance bulk archive. No keys. Exact requests in archive_sources."""
from collect import *
import calendar
def available():
    months={}
    for s,x in names():
        t=ET.parse(CACHE/'lists'/s/(x+'.xml'))
        files=[v.text for v in t.findall('./{*}Contents/{*}Key') if v.text.endswith('.zip')]
        months[s,x]=sorted(f[-11:-4] for f in files if '2020-01'<=f[-11:-4]<'2026-12')
    return months
def official():
    n0={x['symbol'] for x in load(LAB/'inputs/data/contracts.csv')}
    return n0
def present():
    f=raw('klines');s=pd.read_csv(LAB/'inputs/spot/bn.csv.gz',na_filter=False)
    obs={}
    for side,df in [('perp',f),('spot',s)]:
        dates=pd.to_datetime(df.time,unit='ms') if side=='perp' else pd.to_datetime(df.date)
        df['month']=dates.dt.to_period('M').astype(str)
        for x,g in df.groupby('symbol'):
            obs[side,x]=set(g.month)
    return obs
def recovery(months):
    old=official();active=present()
    for (s,x),dates in months.items():
        new=x not in old if s=='perp' else x=='NBT'
        for m in dates:
            if new or m not in active.get((s,x),set()):
                yield (s,x,'klines','1d',m)
                if s=='perp':
                    yield (s,x,'fundingRate','na',m)
                    yield (s,x,'markPriceKlines','8h',m)
def sampling(months):
    randomizer=random.Random(702814)
    for (s,x),dates in sorted(months.items()):
        valid=[d for d in dates if d>='2021-01']
        if not valid:continue
        # draw by symbol, never based on realized strategy profit
        date=randomizer.choice(valid)
        samples={date}
        if s=='perp' and x in ('BTC','ETH','LAB','BTW','SIREN','EVAA','1000PEPE','1000SHIB','BNX','JUP'):
            samples.update(d for d in valid if d.endswith(('-03','-06','-09','-12')))
        for d in samples:
            yield s,x,'klines','1d',d
            if s=='perp':
                yield s,x,'fundingRate','na',d
                yield s,x,'markPriceKlines','1d',d
def extract(rows,tag):
    cols={'klines':'symbol time o h l c quote taker volume trades','fundingRate':'symbol time interval rate',
          'markPriceKlines':'symbol time o h l c'}
    grouped={}
    for src in rows:
        if not src['sha256']:continue
        job=[src[k] for k in ('side','symbol','kind','step','month')]
        p,u=archive_file(job);b=(CACHE/p).read_bytes()
        assert sha(b)==src['sha256']
        s,x,k,i,d=job;values=grouped.setdefault((s,k,i),[])
        for r in csvzip(b):
            stamp=int(r[0]);stamp=stamp//1000 if stamp>=10**15 else stamp
            if k=='klines':arr=[float(r[j]) for j in (1,2,3,4,7,10,5,8)]
            elif k=='fundingRate':arr=[int(float(r[1])),float(r[2])]
            else:arr=list(map(float,r[1:5]))
            values.append([x,stamp]+arr)
    for (s,k,i),v in grouped.items():
        f=pd.DataFrame(v,columns=cols[k].split()).sort_values(['symbol','time'])
        same=f.duplicated()
        if same.any():
            label=tag+'_'+s+'_'+k+'_'+i
            f[same][['symbol','time']].to_csv(HERE/(label+'_exact_duplicates.csv'),index=False)
            f=f[~same]
        assert not f.duplicated(['symbol','time']).any()
        print(tag,s,k,i,len(f),flush=True)
        f.to_csv(IN/f'{tag}_{s}_{k}_{i}.csv.gz',index=False,compression=dict(method='gzip',mtime=0))
def run(tag):
    months=available()
    jobs0=sorted(set((recovery if tag=='recovery' else sampling)(months)))
    print('start',tag,len(jobs0),flush=True)
    records=jobs(jobs0,archive,workers=10)
    records.sort(key=lambda r:r['url'])
    write(HERE/(tag+'_sources.csv'),records)
    print(tag,'absent ZIPs',sum(not r['sha256'] for r in records),flush=True)
    extract(records,tag)
    assert len(records)==len(jobs0)
if __name__=='__main__':
    for tag in sys.argv[1:]:
        assert tag in ['recovery','sample']
        run(tag)
