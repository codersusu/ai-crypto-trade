"""Count empty hours independently of Kline totals and return signals.
Statistics are conditional on having a labelled day with positive turnover and 24 bars.
"""
from aggregate import *
OUT=LAB/'results/round7'
def inspect_one(s):
    rows=getbartape(s)
    if not rows:return []
    data=np.asarray([(int(v[0]),float(v[7])) for v in rows])
    if data[0,0]>=10**15:data[:,0]//=1000
    data=np.unique(data,axis=0)
    t=data[:,0].astype('i8')
    assert (np.diff(t)>0).all() and (t%HOUR==0).all()
    dates,ix,count=np.unique(t//DAY*DAY,return_index=True,return_counts=True)
    total=np.add.reduceat(data[:,1],ix)
    adv=float(1250000 if s['side']=='perp' else 500000)
    use=(count==24)&(total>=adv)
    if not np.any(use):return []
    z=(data[ix[use,None]+np.arange(24),1]<=0.).astype(int)
    return list(zip(dates[use],z))
def collect():
    sources=[]
    for group in ('priority','core','dec'):sources+=load(IN/('hours_'+group+'_sources.csv'))
    rows=[]
    for side in ['perp','spot']:
        keys=[s for s in sources if s['side']==side and s['sha256']]
        tab={}
        with ProcessPoolExecutor(2) as pool:
            for j,data in enumerate(pool.map(inspect_one,keys,chunksize=25)):
                for t,r in data:
                    if t not in tab:tab[t]=np.zeros(25,dtype=int)
                    tab[t][0]+=1
                    tab[t][1:]+=r
                if j%5000==0:print(side,j,'/',len(keys),flush=True)
        for t,x in sorted(tab.items()):rows.append([side,t,*x])
    a=pd.DataFrame(rows,columns=['side','time','included']+['hour'+str(i) for i in range(24)])
    store(a,'outages')
def inspect():
    a=pd.read_csv(IN/'outages.csv.gz',na_filter=False)
    assert not a.duplicated(['side','time']).any()
    z=a.melt(id_vars=['side','time','included'],var_name='hour',value_name='empty')
    z=z[z['empty']>0].copy()
    z.hour=z.hour.str[4:].astype(int)
    z['date']=pd.to_datetime(z.time,unit='ms')
    z['proportion']=z['empty']/z.included
    assert (z.proportion<=1.).all()
    w=z[(z['empty']>=5)&(z.proportion>.25)]
    w.sort_values(['date','side','hour']).to_csv(OUT/'empty_hours.csv',index=False)
    print(w.groupby('side').date.nunique().to_string())
    print(w[w.side=='perp'].nlargest(10,'empty').to_string(index=False))
if __name__=='__main__':
    if 'collect' in sys.argv:collect()
    inspect()
