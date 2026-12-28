"""Re-aggregate daily OHLC, trade amount, aggressor amount and execution-hour constraints.
This step requires cached raw public hours. The offline package contains its compact output.
"""
from hours import *
from concurrent.futures import ProcessPoolExecutor
FIELDS='symbol time o h l c quote taker volume trades n errors slots v0 v1 v2 px1 px2 shortened empty_malformed extended'.split()
def reduce_file(src):
    rows=getbartape(src)
    if not rows:return []
    _,sym=src['side'],src['symbol']
    # Kline files are in ms, or us in recent spot files. Keep only complete intervals.
    a=np.asarray([r[:11] for r in rows],dtype='d')
    unit=1000 if a[0,0]>=10**15 else 1
    t=a[:,0].astype('i8')//unit
    if (np.diff(t)<=0).any():
        a=np.unique(a,axis=0);t=a[:,0].astype('i8')//unit
    assert (t%HOUR==0).all() and (np.diff(t)>0).all() and t.max()<END,src['url']
    closes=a[:,6].astype('i8')//unit
    # Some venue maintenance intervals ended early. Keep the reported trade amounts,
    # label the incomplete interval and do not supply volume for an assumed full trading hour.
    malformed=(closes<t)|(closes>=t+HOUR)
    # e.g. 2020-12-21 had zero-trade placeholders with a close before the open.
    empty=malformed&(a[:,7]==0)
    assert (a[empty][:,[5,7,8,10]]==0).all(),src['url']
    # e.g. RVN 2021-12-24 04:00 has a last timestamp 37 ms beyond the normal boundary.
    # Keep the reported amount for reconciliation but prohibit execution in this bar.
    extended=malformed&~empty
    assert (closes[extended]>=t[extended]+HOUR).all(),src['url']
    shortened=closes!=t+HOUR-1
    assert pd.Timestamp(t[0],unit='ms').strftime('%Y-%m')==src['month']
    bad=((a[:,3]>np.minimum(a[:,1],a[:,4]))|(a[:,2]<np.maximum(a[:,1],a[:,4]))|
         (a[:,10]>a[:,7]+1.e-6)|(a[:,10]<0)|(a[:,7]<0)|(a[:,5]<0)|
         (a[:,7]<a[:,5]*a[:,3]*(1.-1.e-6)-.01)|(a[:,7]>a[:,5]*a[:,2]*(1.+1.e-6)+.01))
    bad|=extended
    day=t//DAY*DAY;hr=(t-day)//HOUR
    indices,ix,count=np.unique(day,return_index=True,return_counts=True)
    lo=np.minimum.reduceat(np.where(a[:,7]>0,a[:,3],np.inf),ix)
    hi=np.maximum.reduceat(np.where(a[:,7]>0,a[:,2],0.),ix)
    totals=np.add.reduceat(a[:,[7,10,5,8]],ix,axis=0)
    errors=np.add.reduceat(bad.astype('i'),ix)
    # Zero size never confers execution capacity.
    result=[]
    for i,(d,j,n) in enumerate(zip(indices,ix,count)):
        if totals[i,0]<=0:continue
        obs=a[j:j+n]
        traded=np.flatnonzero(obs[:,7]>0)
        v=np.zeros(3);px=np.zeros(3);mask=0
        for row in range(j,min(j+n,j+3)):
            h=hr[row]
            if h<3:
                mask|=1<<h
                if not bad[row] and not shortened[row] and a[row,5]>0:
                    v[h]=a[row,5];px[h]=a[row,7]/v[h]
        result.append((sym,d,obs[traded[0],1],hi[i],lo[i],obs[traded[-1],4],*totals[i],n,errors[i],mask,*v,*px[1:],int(shortened[j:j+n].sum()),int(empty[j:j+n].sum()),int(extended[j:j+n].sum())))
    return result
def run(which):
    src=[]
    for group in which:src.extend(load(IN/('hours_'+group+'_sources.csv')))
    src=[s for s in src if s['sha256']]
    for side in ['perp','spot']:
        keys=sorted([s for s in src if s['side']==side],key=lambda s:(s['symbol'],s['month']))
        if not keys:continue
        assert len(keys)==len(set((s['symbol'],s['month']) for s in keys))
        dest=IN/('hours_'+side+'.csv.gz') if len(which)==3 else CACHE/('part_'+side+'.csv.gz')
        rows=0
        with ProcessPoolExecutor(3) as pool,open(dest,'wb') as file,gzip.GzipFile(fileobj=file,mode='wb',mtime=0,compresslevel=3) as f:
            f.write((','.join(FIELDS)+'\n').encode())
            for j,data in enumerate(pool.map(reduce_file,keys,chunksize=20)):
                if j%2000==0:print(side,j,'/',len(keys),flush=True)
                if data:
                    f.write(('\n'.join(','.join(str(v) for v in row) for row in data)+'\n').encode());rows+=len(data)
        print(dest.name,rows,flush=True)
if __name__=='__main__':run(sys.argv[1:] or ['priority','core','dec'])
