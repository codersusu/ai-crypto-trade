"""Cross-check mark OHLC and settlement timing at hourly resolution. No proxy fills here."""
from hours import *
from histories import store
def pull(args):
    side,x,k,i,d=args
    if d!='2026-12':return archive(args)
    a=int(pd.Timestamp(d,tz='UTC').timestamp()*1000)
    m=list(apipages('mark_tail',side,x,k,i,a,END))
    assert len(m)==1
    return [dict(side=side,symbol=x,kind=k,step=i,month=d,sha256=m[0][0]['sha256'],url=m[0][0]['url'])]
def download():
    # The bulk files are minute-sampled mark prices, not trade OHLC.
    groups=set()
    for side,x,typ,i,d in taskset():
        if side=='perp':groups.add((side,x,'markPriceKlines',i,d))
    prices=pd.read_csv(LAB/'cache/round7/perp.csv',na_filter=False,usecols=['symbol','time','o','opening','c','closing'])
    prices['day']=prices.time
    gap=((prices.o/prices.opening-1).abs()>.01)|((prices.c/prices.closing-1).abs()>.03)
    extra=prices[gap].copy()
    f=pd.read_csv(LAB/'cache/round7/fund.csv',na_filter=False)
    m=pd.read_csv(LAB/'cache/round7/perp.csv',na_filter=False,usecols=['symbol','time','hi','lo']).rename(columns={'time':'day'})
    z=f.assign(day=f.time//DAY*DAY).merge(m,on=['symbol','day'],validate='many_to_one')
    z=z[(z.mark>z.hi*1.001)|(z.mark<z.lo*.999)|(z.estimate==2)]
    selected=pd.concat([extra[['symbol','day']],z[['symbol','day']]])
    priority=set()
    for x,t in selected.values:priority.add(('perp',x,'markPriceKlines','1h',pd.Timestamp(t,unit='ms').strftime('%Y-%m')))
    print('monthly groups',len(groups),'additional checks',len(priority-groups),flush=True)
    records=[]
    for group in [priority,groups-priority]:
        rows=jobs(group,pull,workers=6)
        assert len(rows)==len(group)
        records.extend(rows)
        records.sort(key=lambda t:t['url'])
        write(IN/'markhour_sources.csv',records)
def readmark(row):
    x,d=row['symbol'],row['month']
    if not row['sha256']:return []
    if d=='2026-12':
        a=int(pd.Timestamp(d,tz='UTC').timestamp()*1000)
        data=(CACHE/'mark_tail'/(x+f'_{a}_{END}_markPriceKlines_1h.json')).read_bytes()
        assert sha(data)==row['sha256']
        return json.loads(data)
    path,_=archive_file(('perp',x,'markPriceKlines','1h',d))
    data=(CACHE/path).read_bytes()
    assert sha(data)==row['sha256']
    return csvzip(data)
def run():
    data=[]
    for row in load(IN/'markhour_sources.csv'):
        r=readmark(row)
        if not r:continue
        a=np.array([v[:5] for v in r],dtype='d');t=a[:,0].astype('i8')
        if (np.diff(t)<=0).any():
            a=np.unique(a,axis=0);t=a[:,0].astype('i8')
        assert (np.diff(t)>0).all() and (t%HOUR==0).all(),row['url']
        d,ix,n=np.unique(t//DAY*DAY,return_index=True,return_counts=True)
        for day,i,count in zip(d,ix,n):
            v=a[i:i+count]
            valid=((v[:,2]>=v[:,[1,4]].max(axis=1))&(v[:,3]<=v[:,[1,4]].min(axis=1))&(v[:,3]>0))
            if not valid.all():continue
            data.append([row['symbol'],day,count,v[0,1],v[:,2].max(),v[:,3].min(),v[-1,4]])
    frame=pd.DataFrame(data,columns='symbol time n o h l c'.split())
    assert not frame.duplicated(['symbol','time']).any()
    print('hourly marks',len(frame),frame.n.sum())
    store(frame,'hour_marks')
if __name__=='__main__':download();run()
