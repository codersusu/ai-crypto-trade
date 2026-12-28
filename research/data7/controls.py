"""One randomly chosen liquid market per calendar month and venue type.
No conflict or portfolio screen. Check independently published SHA256 files.
"""
from raw_check import *
from urllib.error import URLError
import re
OUT=LAB/'results/round7'
def plan():
    rng=np.random.default_rng(7202814)
    for side in ['perp','spot']:
        b=inputs(side)
        q=b.pivot(index='time',columns='symbol',values='quote')
        minimum=5.e6 if side=='perp' else 2.e6
        avail=q.gt(0.).rolling(90).sum().eq(90)&q.rolling(30).median().ge(minimum)&q.ge(minimum/4.)
        t=pd.to_datetime(q.index,unit='ms')
        for d in pd.period_range('2021-01','2026-12',freq='M'):
            g=avail[t.to_period('M')==d]
            i,j=np.where(g.values)
            s=rng.integers(len(i))
            yield side,g.columns[j[s]],int(g.index[i[s]])
def ctl(job):
    side,x,t=job
    day=pd.Timestamp(t,unit='ms').strftime('%Y-%m-%d')
    return [(dict(**meta,side=side),obs) for meta,obs in one((day,x),side)]
def collect():
    tasks=list(plan())
    assert len(set(tasks))==144
    z=jobs(tasks,ctl,workers=2)
    assert len(z)==len(tasks)
    z.sort(key=lambda t:t[0]['url'])
    write(HERE/'control_sources.csv',[r[0] for r in z])
    df=pd.DataFrame([r[1] for r in z if r[1] is not None])
    store(df,'control_fills')
    print(df.groupby('side').agg(days=('n','size'),gaps=('errors','sum'),fills=('n','sum')),flush=True)
def checksums(row):
    url,h=row
    assert url.startswith(CDN) and url.endswith('.zip')
    target=url+'.CHECKSUM'
    p=CACHE/(target[len(CDN):])
    if not p.exists():
        p.parent.mkdir(parents=True,exist_ok=True)
        for i in range(5):
            try:
                with urlopen(target,timeout=30) as f:val=f.read(4096)
                assert re.fullmatch(rb'[A-Fa-f0-9]{64}',val.split()[0])
                p.write_bytes(val);break
            except HTTPError as e:
                if e.code==404:break
                if e.code in [403,418,429] or i==4:raise
                time.sleep(2**i)
            except (URLError,TimeoutError):
                if i==4:raise
                time.sleep(2**i)
    published=p.read_bytes() if p.exists() else b''
    stated=published.split()[0].decode().lower() if published else ''
    return [dict(url=target,sha256=sha(published) if published else '',local=h,published=stated,
                 check='absent' if not stated else ('matched' if h==stated else 'mismatch'))]
def integrity():
    # Short list of known conflict examples and the two monthly controls. Include historical rates too.
    refs=[(r['url'],r['sha256']) for r in load(HERE/'control_sources.csv') if r['sha256']]
    for day,names in GROUP.items():
        for sym in names:
            path='data/futures/um/daily/trades/'+sym+'USDT/'+sym+'USDT-trades-'+day+'.zip'
            if (CACHE/path).exists():refs.append((CDN+path,sha((CACHE/path).read_bytes())))
    for r in load(HERE/'control_sources.csv'):
        if r['side']!='perp':continue
        path,uri=archive_file(('perp',r['symbol'],'fundingRate','na',pd.Timestamp(int(r['time']),unit='ms').strftime('%Y-%m')))
        if (CACHE/path).exists():refs.append((uri,sha((CACHE/path).read_bytes())))
    wanted=sorted(set(refs))
    out=jobs(wanted,checksums,workers=2)
    assert len(out)==len(wanted)
    write(HERE/'checksums_sources.csv',sorted(out,key=lambda r:r['url']))
    print(Counter(r['check'] for r in out))
    assert not any(r['check']=='mismatch' for r in out)
def outage_checks():
    # Check every raw archive on the widespread missing hour, including files
    # whose aggregate trade-ID ranges were not contiguous.
    t='2024-10-28'
    base=CACHE/'data/futures/um/daily/trades'
    sources=sorted(base.glob('*/*-trades-'+t+'.zip'))
    assert len(sources)==298
    refs=[(CDN+str(path.relative_to(CACHE)),sha(path.read_bytes())) for path in sources]
    out=jobs(refs,checksums,workers=3)
    assert len(out)==len(refs)
    write(HERE/'outage_checksums_sources.csv',sorted(out,key=lambda r:r['url']))
    print(Counter(r['check'] for r in out))
    assert not any(r['check']=='mismatch' for r in out)
def inspect():
    keys=['symbol','time']
    control=pd.read_csv(IN/'control_fills.csv.gz',na_filter=False)
    assert len(control)==len(control.drop_duplicates(['side',*keys]))
    keys_found=set(map(tuple,control[['side',*keys]].to_numpy()))
    assert keys_found<=set(plan())
    z=[]
    for side,r in control.groupby('side'):
        original=inputs(side)
        match=r.merge(original,on=keys,suffixes=['_fill',''],validate='one_to_one')
        assert len(match)==len(r)
        cols=['o','h','l','c','quote','taker']+(['volume'] if side=='perp' else [])
        d=match[['side',*keys,'n','errors','unordered']].copy()
        d['date']=pd.to_datetime(d.time,unit='ms')
        for k in cols:d[k+'_diff']=match[k+'_fill']/match[k]-1.
        d['ratio_gap']=match.taker_fill/match.quote_fill-match.taker/match.quote
        d['trade_gap']=match.trades_fill-match.trades
        d['material']=d[[k+'_diff' for k in cols]].abs().max(axis=1)>.0001
        z.append(d)
    f=pd.concat(z,ignore_index=True)
    f.to_csv(OUT/'controls.csv',index=False)
    print(f.groupby('side').agg(days=('symbol','size'),fills=('n','sum'),broken=('errors','sum'),conflicts=('material','sum')))
    data=pd.concat([pd.read_csv(HERE/k,na_filter=False) for k in ['checksums_sources.csv','outage_checksums_sources.csv']]).drop_duplicates()
    assert data.url.is_unique
    assert (data.published.eq(data.local)|data.published.eq('')).all()
    print(data.check.value_counts())
if __name__=='__main__':
    for action in sys.argv[1:] or ['inspect']:
        {'sample':collect,'integrity':integrity,'inspect':inspect,'outage':outage_checks}[action]()
