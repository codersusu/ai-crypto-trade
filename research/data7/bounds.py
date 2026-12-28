"""Freeze the hourly mark bounds actually needed and the matched, independent hour opens for fee validation."""
from marks_hour import *
from concurrent.futures import ProcessPoolExecutor
CF=LAB/'cache/round7'
RESULT=LAB/'results/round7'
def validated(row):
    x=readmark(row)
    if not x:return None
    a=np.asarray([v[:5] for v in x],dtype='d')
    t=a[:,0].astype('i8')
    if (np.diff(t)<=0).any():
        a=np.unique(a,axis=0);t=a[:,0].astype('i8')
    assert (np.diff(t)>0).all() and (t%HOUR==0).all() and t.max()<END
    valid=(a[:,2]>=np.maximum(a[:,1],a[:,4]))&(a[:,3]<=np.minimum(a[:,1],a[:,4]))&(a[:,3]>0.)
    return a[valid]
def extract_one(row):
    z=validated(row)
    if z is None:return None
    return row['symbol'],z[:,0].astype('i8')//HOUR,z[:,1]
def proxy_inputs():
    # Keep only overlapping contract hours, in the same order as the canonical per-event table.
    f=pd.read_csv(CF/'fund.csv',na_filter=False,usecols=['symbol','time'])
    ids,labels=pd.factorize(f.symbol)
    scale=1000000
    m=dict(zip(labels,np.arange(len(labels))))
    keys=ids*scale+f.time.values//HOUR
    assert (np.diff(keys)>0).all()
    data=np.zeros(len(keys))
    with ProcessPoolExecutor(2) as pool:
        for i,v in enumerate(pool.map(extract_one,load(IN/'markhour_sources.csv'),chunksize=15)):
            if v is None or v[0] not in m:continue
            if i%2000==0:print('hourly mark to settlement',i,flush=True)
            sym,t,p=v
            target=m[sym]*scale+t
            h=np.searchsorted(keys,target).clip(0,len(keys)-1)
            ok=keys[h]==target
            assert np.all(data[h[ok]]==0.)
            data[h[ok]]=p[ok]
    np.savez_compressed(IN/'event_hours.npz',keys=keys,symbols=np.array(list(labels)),price=data)
def compare_proxy():
    f=pd.read_csv(CF/'fund.csv',na_filter=False)
    ids,labels=pd.factorize(f.symbol)
    with np.load(IN/'event_hours.npz') as b:
        np.testing.assert_array_equal(b['symbols'],np.array(list(labels)))
        np.testing.assert_array_equal(b['keys'],ids*1000000+f.time.values//HOUR)
        f['hour_open']=b['price']
    f['year']=pd.to_datetime(f.time,unit='ms').dt.year
    f['known']=f.hour_open>0
    f['error']=abs(f.hour_open/f.mark-1).where(f.known)
    f['big']=f.error>.001
    out=f.groupby(['restored','year','estimate']).agg(n=('time','size'),match=('known','sum'),med=('error','median'),
          p99=('error',lambda v:v.quantile(.99)),p999=('error',lambda v:v.quantile(.999)),largest=('error','max'),over10bp=('big','sum')).reset_index()
    out.to_csv(RESULT/'proxy_accuracy.csv',index=False)
    z=f[f.estimate==0].nlargest(40,'error')
    z[['symbol','time','rate','restored','error']].to_csv(RESULT/'proxy_outliers.csv',index=False)
def prep():
    needs=pd.read_csv(CF/'required_marks.csv',na_filter=False,parse_dates=['date']).sort_values('code')
    indices=json.loads((CF/'contract_index.json').read_text())
    assert np.array_equal(needs.symbol.to_numpy(),np.array(indices)[needs.code.values%len(indices)])
    assert np.array_equal((needs.date-pd.Timestamp('2019-01-01')).dt.days,needs.code.values//len(indices))
    assert needs.code.is_unique
    return needs.reset_index(drop=True),indices
def build_bounds():
    needs,indices=prep()
    rows=load(IN/'markhour_sources.csv')
    if (IN/'add_marks_sources.csv').exists():rows+=load(IN/'add_marks_sources.csv')
    table={(r['symbol'],r['month']):r for r in rows}
    keys=needs.code.values
    lo=np.zeros((len(needs),24));hi=np.zeros_like(lo)
    needs['month']=needs.date.dt.strftime('%Y-%m')
    for (symbol,month),group in needs.groupby(['symbol','month']):
        token=symbol[2:]
        if (token,month) not in table:continue
        row=table[token,month];data=validated(row)
        if data is None:continue
        t=data[:,0].astype('i8')//HOUR
        aim=(group.date.to_numpy().astype('datetime64[D]').astype('i8')[:,None]*24+np.arange(24)).ravel()
        index=np.searchsorted(t,aim).clip(0,len(t)-1)
        valid=t[index]==aim
        lo[group.index]=np.where(valid,data[index,3],0.).reshape(-1,24)
        hi[group.index]=np.where(valid,data[index,2],0.).reshape(-1,24)
    assert np.all((hi>=lo)&(lo>=0))
    np.savez_compressed(IN/'bounds.npz',keys=keys,lo=lo,hi=hi,symbols=np.array(indices))
    print('derivative days',len(keys),'unknown hours',(lo<=0).sum(),'unknown days',np.any(lo<=0,axis=1).sum())
def extra_marks():
    needs,_=prep()
    prior={(s['symbol'],s['month']) for s in load(IN/'markhour_sources.csv')}
    tasks={('perp',x[2:],'markPriceKlines','1h',d) for x,d in zip(needs.symbol,needs.date.dt.strftime('%Y-%m')) if (x[2:],d) not in prior}
    old=load(IN/'add_marks_sources.csv') if (IN/'add_marks_sources.csv').exists() else []
    tasks-={(r['side'],r['symbol'],r['kind'],r['step'],r['month']) for r in old}
    print('extra candidate months',len(tasks))
    if not tasks:return
    src=jobs(tasks,pull,workers=4)
    assert len(src)==len(tasks)
    write(IN/'add_marks_sources.csv',sorted(old+src,key=lambda t:t['url']))
def add_hours():
    q=pd.read_csv(CF/'missing_bars.csv',na_filter=False,parse_dates=['date'])
    if q.empty:print('no missing bars');return
    have=set()
    for group in ('priority','core','dec'):
        have.update((row['side'],row['symbol'],row['month']) for row in load(IN/('hours_'+group+'_sources.csv')))
    old=load(IN/'add_hours_sources.csv') if (IN/'add_hours_sources.csv').exists() else []
    have.update((r['side'],r['symbol'],r['month']) for r in old)
    tasks={('spot' if x[0]=='s' else 'perp',x[2:],d) for x,d in zip(q.symbol,q.date.dt.strftime('%Y-%m'))}-have
    print('extra execution months',len(tasks))
    if not tasks:return
    items=[(s,x,'klines','1h',d) for s,x,d in tasks]
    src=jobs([a for a in items if a[-1]!='2026-12'],archive,workers=5)+jobs([a for a in items if a[-1]=='2026-12'],tail,workers=3)
    assert len(src)==len(tasks)
    src=sorted(old+src,key=lambda t:t['url'])
    write(IN/'add_hours_sources.csv',src)
    from aggregate import reduce_file,FIELDS
    for side in ['spot','perp']:
        rows=[v for r in src if r['side']==side and r['sha256'] for v in reduce_file(r)]
        store(pd.DataFrame(rows,columns=FIELDS),'add_hours_'+side)
if __name__=='__main__':
    for action in sys.argv[1:]:
        {'prices':proxy_inputs,'bounds':build_bounds,'compare':compare_proxy,'extra':extra_marks,'tape':add_hours}[action]()
