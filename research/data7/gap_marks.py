"""One-minute mark archives for missing settlement prices and missing daily risk bars."""
from marks_hour import *
def sample(job):
    x,ts=job
    day=pd.Timestamp(ts,unit='ms').strftime('%Y-%m-%d')
    path='data/futures/um/daily/markPriceKlines/'+x+'USDT/1m/'+x+'USDT-1m-'+day+'.zip'
    uri=CDN+quote(path)
    body=fetch(path,uri,allow404=True)
    metadata=dict(symbol=x,time=ts,sha256=sha(body) if body else '',url=uri)
    data=[]
    if body:
        records=csvzip(body)
        for t,o,h,l,c,*rest in records:
            t=int(t);o,h,l,c=map(float,(o,h,l,c))
            assert 0<l<=min(o,c)<=max(o,c)<=h and ts<=t<ts+DAY and t%60000==0
            data.append([x,t,o,h,l,c])
    return [(metadata,data)]
def main():
    # The broader archive checks have already found 57 unpriced events from the first pass.
    f=pd.read_csv(LAB/'cache/round7/fund.csv',na_filter=False)
    z=f[f.estimate==2].copy()
    a=set((x,int(t//DAY*DAY)) for x,t in z[['symbol','time']].values)
    for x in ('BNX','LIT','CVX','CTK','CVC'):
        for d in ('2021-07-01','2022-10-02','2023-02-24'):
            a.add((x,int(pd.Timestamp(d).value//1000000)))
    from edges import read7
    a.update((x,int(t)) for x,t in read7('gap_checks')[['symbol','time']].values)
    rawdata=jobs(a,sample,workers=2)
    assert len(rawdata)==len(a)
    rawdata.sort(key=lambda t:t[0]['url'])
    write(HERE/'minute_mark_sources.csv',[r[0] for r in rawdata])
    d=pd.DataFrame([v for r in rawdata for v in r[1]],columns='symbol time o h l c'.split()).drop_duplicates()
    assert not d.duplicated(['symbol','time']).any()
    print('minute mark days',len(a),len(d),'matched settlement marks',len(d.merge(z,on=['symbol','time'])),flush=True)
    store(d,'minute_marks')
if __name__=='__main__':main()
