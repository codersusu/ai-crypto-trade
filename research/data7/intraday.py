"""Escalate conflicting day/hour observations to public 1m bars and trade-level checks."""
from collect import *
from histories import store
def inputs(side):
    if side=='perp':
        v=pd.read_csv(LAB/'inputs/flow.csv.gz',na_filter=False)
        return raw('klines').merge(v[['symbol','time','taker','volume','trades']],on=['symbol','time'],how='left')
    x=pd.read_csv(LAB/'inputs/spot/bn.csv.gz',na_filter=False)
    x['time']=pd.to_datetime(x.date).astype('int64')//1000000
    return x
def material(v,side):
    fields='o c l h quote taker'.split()+(['volume'] if side=='perp' else [])
    mismatch=np.zeros(len(v),bool)
    for k in fields:
        mismatch|=(abs(v[k]-v[k+'_hr'])>np.maximum(abs(v[k])*.0001,1e-8)).values
    return mismatch|(v.errors>0)
def hints(day,hour,side):
    ix=['symbol','time']
    a=day[day.quote>0].merge(hour,on=ix,suffixes=['','_hr'],validate='one_to_one')
    mark=material(a,side)
    return set((side,x,t) for x,t in a.loc[mark&(a.n==24),ix].values)
def vwap_bad(v):
    return (v.volume>0)&((v.quote<v.l*v.volume*(1-1.e-6)-.01)|(v.quote>v.h*v.volume*(1+1.e-6)+.01)|(v.taker>v.quote)|(v.taker<0))
def endpoint(args):
    side,x,t,kind=args
    day=pd.Timestamp(t,unit='ms').strftime('%Y-%m-%d')
    info='klines/'+x+'USDT/1m/'+x+'USDT-1m-' if kind=='minute' else 'aggTrades/'+x+'USDT/'+x+'USDT-aggTrades-'
    path='data/'+BASE[side]+'/daily/'+info+day+'.zip'
    return path,CDN+quote(path)
def check(args):
    side,x,t,kind=args;path,url=endpoint(args);b=fetch(path,url,allow404=True)
    src=dict(side=side,symbol=x,time=t,kind=kind,sha256=sha(b) if b else '',url=url)
    if not b:return [(src,None)]
    if kind=='minute':
        ar=np.array([r[:11] for r in csvzip(b)],float)
        if not len(ar):return [(src,None)]
        unit=1000 if ar[0,0]>=10**15 else 1
        stamp=ar[:,0].astype('i8')//unit
        assert np.all(stamp//DAY==t//DAY) and np.all(stamp%60000==0) and (np.diff(stamp)>0).all()
        inrange=(ar[:,5]*ar[:,3]*(1-1.e-6)<=ar[:,7]+.01)&(ar[:,5]*ar[:,2]*(1+1.e-6)>=ar[:,7]-.01)
        clean=inrange&(ar[:,10]<=ar[:,7]+1.e-6)&(ar[:,10]>=0)
        totals=ar[:,[5,7,10]].sum(axis=0)
        obs=ar[ar[:,5]>0]
        if not len(obs):return [(src,None)]
        row=dict(side=side,symbol=x,time=t,kind=kind,o=obs[0,1],h=obs[:,2].max(),l=obs[:,3].min(),c=obs[-1,4],
                 volume=totals[0],quote=totals[1],taker=totals[2],trades=int(ar[:,8].sum()),n=len(ar),errors=int((~clean).sum()))
    else:
        z=zipfile.ZipFile(io.BytesIO(b))
        d=pd.read_csv(z.open(z.namelist()[0]),header=None,names='id price qty first last t buyer'.split())
        if not str(d.iloc[0,0]).isdigit():d=d.iloc[1:].copy()
        if d.empty:return [(src,None)]
        amt=d.qty.astype(float)*d.price.astype(float)
        buyer=d.buyer.astype(str).str.lower()
        assert buyer.isin(['true','false']).all()
        assert (d.t.astype('int64')//DAY==t//DAY).all()
        q=d.price.astype(float)
        row=dict(side=side,symbol=x,time=t,kind=kind,o=q.iloc[0],h=q.max(),l=q.min(),c=q.iloc[-1],
                 volume=d.qty.astype(float).sum(),quote=amt.sum(),taker=amt[buyer=='false'].sum(),trades=int((d['last'].astype('int64')-d['first'].astype('int64')+1).sum()),n=len(q),errors=0)
    return [(src,row)]
def work(which):
    plan=[]
    for s in ['perp','spot']:
        if s=='spot' and which=='priority':continue
        d=inputs(s)
        a=pd.read_csv(CACHE/'part_perp.csv.gz' if which=='priority' else IN/f'hours_{s}.csv.gz',na_filter=False)
        issues=hints(d,a,s)
        if s=='perp':
            severe=[(s,x,t) for x,t in d.loc[vwap_bad(d),['symbol','time']].values]
            plan+=[(*item,'trades') for item in severe];issues.update(severe)
        print(s,'minute requests',len(issues),flush=True)
        plan+=[(*item,'minute') for item in issues]
    return plan
def run(which):
    plan=sorted(work(which));found=jobs(plan,check,workers=4)
    found.sort(key=lambda t:t[0]['url'])
    write(HERE/'intraday_sources.csv',[r[0] for r in found])
    z=pd.DataFrame([r[1] for r in found if r[1] is not None])
    print(z.groupby('kind').agg(rows=('symbol','size'),bad=('errors','sum'),observations=('n','sum')))
    store(z,'checks')
    assert len(found)==len(plan)
if __name__=='__main__':run(sys.argv[1])
