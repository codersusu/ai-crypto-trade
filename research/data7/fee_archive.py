"""Second channel for published funding rates, including delistings and interval changes."""
from archive import *
from histories import store
def pull():
    work=[('perp',x,'fundingRate','na',d) for (s,x),dates in available().items() if s=='perp'
          for d in dates if d>='2020-01']
    print('monthly groups',len(work),flush=True)
    records=jobs(work,archive,workers=5)
    records.sort(key=lambda t:t['url'])
    write(IN/'fund_archives.csv',records)
    assert len(records)==len(work)
    print('missing',sum(not r['sha256'] for r in records),flush=True)
def extract_all():
    f=IN/'archive_rates.csv.gz'
    n=0
    with gzip.GzipFile(filename=f,mode='wb',mtime=0,compresslevel=5) as w:
        w.write(b'symbol,time,interval,rate\n')
        for s in load(IN/'fund_archives.csv'):
            if not s['sha256']:continue
            k=tuple(s[a] for a in ('side','symbol','kind','step','month'))
            path,url=archive_file(k)
            data=(CACHE/path).read_bytes()
            assert sha(data)==s['sha256']
            lines=[]
            for row in csvzip(data):
                ts,span,fee=row[:3]
                assert int(ts)%HOUR<60000 and int(ts)<END and abs(float(fee))<=.1
                lines.append(','.join([s['symbol'],ts,span,fee])+'\n')
            w.write(''.join(lines).encode());n+=len(lines)
    print('archive events',n,flush=True)
if __name__=='__main__':
    if 'reduce' not in sys.argv:pull()
    extract_all()
