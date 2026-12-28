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
def check(args,retain=True):
    side,x,t,kind=args;path,url=endpoint(args);b=fetch(path,url,allow404=True,retain=retain)
    src=dict(side=side,symbol=x,time=t,kind=kind,sha256=sha(b) if b else '',url=url)
    if not b:return [(src,None)]
    if kind=='minute':
        ar=np.array([r[:11] for r in csvzip(b)],float)
        if not len(ar):return [(src,None)]
        unit=1000 if ar[0,0]>=10**15 else 1
        initial_rows=len(ar)
        stamp=ar[:,0].astype('i8')//unit
        if (np.diff(stamp)<=0).any():
            ar=np.unique(ar,axis=0)
            stamp=ar[:,0].astype('i8')//unit
        assert np.all(stamp//DAY==t//DAY) and np.all(stamp%60000==0) and (np.diff(stamp)>0).all()
        inrange=(ar[:,5]*ar[:,3]*(1-1.e-6)<=ar[:,7]+.01)&(ar[:,5]*ar[:,2]*(1+1.e-6)>=ar[:,7]-.01)
        clean=inrange&(ar[:,10]<=ar[:,7]+1.e-6)&(ar[:,10]>=0)
        totals=ar[:,[5,7,10]].sum(axis=0)
        obs=ar[ar[:,5]>0]
        if not len(obs):return [(src,None)]
        row=dict(side=side,symbol=x,time=t,kind=kind,o=obs[0,1],h=obs[:,2].max(),l=obs[:,3].min(),c=obs[-1,4],
                 volume=totals[0],quote=totals[1],taker=totals[2],trades=int(ar[:,8].sum()),n=len(ar),errors=int((~clean).sum()),
                 minute_duplicates=initial_rows-len(ar))
    else:
        z=zipfile.ZipFile(io.BytesIO(b))
        header=not z.open(z.namelist()[0]).readline().split(b',')[0].isdigit()
        parts=pd.read_csv(z.open(z.namelist()[0]),header=None,skiprows=int(header),usecols=range(7),chunksize=100000)
        n=trades=broken=0;h=0.;l=np.inf;quote_volume=volume=taker=0.
        tail=None;last=None;prev_stamp=None
        slots=np.zeros(3);piece=np.zeros(3);unexplained=0;unordered=0
        for d in parts:
            d.columns='id price qty first last t buyer'.split()
            if d.empty:continue
            qty=d.qty.to_numpy(dtype='d');q=d.price.to_numpy(dtype='d')
            amt=qty*q
            buyer=d.buyer.astype(str).str.lower()
            assert buyer.isin(['true','false']).all()
            stamp=d.t.to_numpy(dtype='i8')
            if stamp[0]>=10**15:stamp=stamp//1000
            assert (stamp//DAY==t//DAY).all()
            if not n:o=q[0]
            hr=(stamp-t)//HOUR
            slots+=np.bincount(hr,weights=qty,minlength=24)[:3]
            piece+=np.bincount(hr,weights=amt,minlength=24)[:3]
            start=d['first'].to_numpy(dtype='i8')
            stop=d['last'].to_numpy(dtype='i8')
            assert np.all(stop>=start)
            unexplained+=int((start[1:]!=stop[:-1]+1).sum())+int(last is not None and start[0]!=last+1)
            unordered+=int(np.sum(np.diff(stamp)<0))+int(prev_stamp is not None and stamp[0]<prev_stamp)
            prev_stamp=stamp[-1]
            last=stop[-1]
            c=q[-1];l=min(l,q.min());h=max(h,q.max());n+=len(q)
            volume+=qty.sum();quote_volume+=amt.sum();taker+=amt[buyer.values=='false'].sum()
            trades+=int((d['last'].to_numpy(dtype='i8')-d['first'].to_numpy(dtype='i8')+1).sum())
            keys=d.id.to_numpy(dtype='i8')
            broken+=int((np.diff(keys)!=1).sum())+int(tail is not None and keys[0]!=tail+1)
            tail=keys[-1]
        if not n:return [(src,None)]
        row=dict(side=side,symbol=x,time=t,kind=kind,o=o,h=h,l=l,c=c,volume=volume,quote=quote_volume,
            taker=taker,trades=trades,n=n,errors=broken,raw_gaps=unexplained,unordered=unordered,
            v0=slots[0],v1=slots[1],v2=slots[2],px1=piece[1]/slots[1] if slots[1]>0 else 0.,px2=piece[2]/slots[2] if slots[2]>0 else 0.)
    return [(src,row)]
def material_trades(day,hour,side):
    keys=['symbol','time']
    a=day[day.quote>0].merge(hour,on=keys,suffixes=['','_hr'],validate='one_to_one')
    a=a[material(a,side)&(a.n==24)].copy()
    a['ratio']=(a.taker/a.quote-a.taker_hr/a.quote_hr).abs()
    big=(a.ratio>.004)|((a.o/a.o_hr-1).abs()>.001)|((a.c/a.c_hr-1).abs()>.001)|((a.quote/a.quote_hr-1).abs()>.10)
    severe=set((side,x,t) for x,t in a.loc[big,keys].values)
    for t,b in a.groupby('time'):
        if len(b)>=40:
            for x in b.nlargest(2,'ratio').symbol:severe.add((side,x,t))
    return severe
def work(which):
    plan=[]
    for s in ['perp','spot']:
        if s=='spot' and which=='priority':continue
        d=inputs(s)
        if which=='all':
            from edges import read7
            extra=[read7(s+'_klines'),read7('recovery_'+s+'_klines_1d')]
            if s=='perp':extra.append(read7('edges_perp_klines_1d'))
            d=pd.concat([d]+extra,ignore_index=True).drop_duplicates(['symbol','time'])
        a=pd.read_csv(CACHE/'part_perp.csv.gz' if which=='priority' else IN/f'hours_{s}.csv.gz',na_filter=False)
        issues=hints(d,a,s)
        if which=='all':
            if s=='perp':
                # Market-wide volume discrepancies found during the first cross checks.
                # The last date was detected by a random raw-trade control when all
                # three Kline intervals agreed. Include even inactive-in-the-study names.
                dates=pd.to_datetime(['2023-08-16','2023-11-10','2024-03-27','2024-03-28','2024-10-28'])
                sample=d[(d.quote>0)&d.time.isin(dates.astype('int64')//1000000)]
                issues.update((s,x,t) for x,t in sample[['symbol','time']].values)
            advanced=issues if s=='perp' else material_trades(d,a,s)
            plan+=[(*item,'trades') for item in advanced]
        if s=='perp':
            severe=[(s,x,t) for x,t in d.loc[vwap_bad(d),['symbol','time']].values]
            plan+=[(*item,'trades') for item in severe];issues.update(severe)
        print(s,'minute requests',len(issues),flush=True)
        plan+=[(*item,'minute') for item in issues]
    return plan
def run(which):
    plan=sorted(set(work(which)));found=jobs(plan,check,workers=4)
    found.sort(key=lambda t:t[0]['url'])
    assert len(found)==len(plan)
    write(HERE/'intraday_sources.csv',[r[0] for r in found])
    z=pd.DataFrame([r[1] for r in found if r[1] is not None])
    print(z.groupby('kind').agg(rows=('symbol','size'),bad=('errors','sum'),observations=('n','sum')))
    store(z,'checks')
if __name__=='__main__':run(sys.argv[1])
