"""Investigate unavailable execution or margin hours with independent daily files.
Only the fills and risk tests consume these observations. No eligibility rule uses this sample.
"""
from bounds import *
from raw_check import one
def gaps():
    missing=pd.read_csv(CF/'missing_bars.csv',na_filter=False)
    items={('spot' if k[0]=='s' else 'perp',k[2:],d,'klines') for k,d in missing[['symbol','date']].values}
    requests,_=prep()
    with np.load(IN/'bounds.npz') as data:
        assert np.array_equal(data['keys'],requests.code)
        lack=(data['lo']<=0).any(axis=1)
    items.update(('perp',k[2:],str(d.date()),'markPriceKlines') for k,d in requests.loc[lack,['symbol','date']].values)
    if (IN/'missing_sessions.csv').exists():
        prev=load(IN/'missing_sessions.csv')
        items.update((r['side'],r['symbol'],r['date'],r['kind']) for r in prev)
    assert items
    write(IN/'missing_sessions.csv',[dict(side=s,symbol=x,date=d,kind=k) for s,x,d,k in sorted(items)])
    print('checking missing sessions',Counter((s,k) for s,x,d,k in items),flush=True)
def getday(s,x,d,k,h):
    path=key(s,x,k,h).replace('/monthly/','/daily/')+x+'USDT-'+h+'-'+d+'.zip'
    uri=CDN+quote(path)
    body=fetch(path,uri,allow404=True)
    t=pd.Timestamp(d).value//1000000
    source=dict(side=s,symbol=x,date=d,kind=k,step=h,url=uri,sha256=sha(body) if body else '')
    if not body:return source,[]
    a=np.asarray([u[:11] for u in csvzip(body)],dtype='d')
    return source,a
def info(x):
    s,x,d,k=x
    src=[];bars={}
    for h in ('1m','1h'):
        meta,a=getday(s,x,d,k,h)
        src.append(meta)
        bars[h]=a
    t=pd.Timestamp(d).value//1000000
    if not len(bars['1h']) and s=='perp':
        try:
            pages=list(apipages('session_gap',s,x,k,'1h',t,t+DAY))
            assert len(pages)==1
            r,a=pages[0]
            src.append(dict(side=s,symbol=x,date=d,kind=k,step='api1h',url=r['url'],sha256=r['sha256']))
            bars['1h']=np.asarray([u[:11] for u in a],dtype='d')
        except HTTPError as exc:
            if exc.code!=400:raise
    stats=dict(side=s,symbol=x,date=d,kind=k,n1m=len(bars['1m']),n1h=len(bars['1h']))
    q={}
    for h,a in bars.items():
        if not len(a):continue
        unit=1000 if a[0,0]>=10**15 else 1
        u=a[:,0].astype('i8')//unit
        step=60000 if h=='1m' else HOUR
        assert np.all(u//DAY==t//DAY) and np.all(u%step==0) and np.all(np.diff(u)>0)
        valid=(a[:,2]>=a[:,[1,4]].max(axis=1))&(a[:,3]<=a[:,[1,4]].min(axis=1))&(a[:,3]>0.)
        complete=a[:,6].astype('i8')//unit==u+step-1
        starts=u-t
        stats['first_'+h]=int(starts[0]//60000)
        stats['partial_'+h]=int((~complete).sum())
        if k=='klines':
            valid&=(a[:,10]>=0)&(a[:,10]<=a[:,7]+1.e-6)&(a[:,5]>=0)&(a[:,7]>=0)
            valid&=(a[:,5]*a[:,3]*(1.-1.e-6)<=a[:,7]+.01)&(a[:,5]*a[:,2]*(1.+1.e-6)>=a[:,7]-.01)
            stats['quote_'+h]=a[:,7].sum()
            stats['taker_'+h]=a[:,10].sum()
            stats['trades_'+h]=int(a[:,8].sum())
        cells=[]
        for i in range(24):
            use=(starts//HOUR==i)
            b=a[use]
            if not len(b):continue
            if k=='klines' and i<3:
                stats[h+'_v'+str(i)]=b[:,5].sum()
            if len(b)*step!=HOUR or not (valid[use]&complete[use]).all():continue
            rec=dict(o=b[0,1],h=b[:,2].max(),l=b[:,3].min(),c=b[-1,4])
            if k=='klines':rec.update(volume=b[:,5].sum(),quote=b[:,7].sum(),taker=b[:,10].sum(),n=b[:,8].sum())
            cells.append((i,rec))
        q[h]=dict(cells)
    joined=[]
    for i,r in q.get('1h',{}).items():
        other=q.get('1m',{}).get(i)
        if other is None:continue
        ok=all(np.isclose(v,other[f],rtol=1.e-6,atol=1.e-8) for f,v in r.items())
        if not ok and k=='klines':continue
        if k=='markPriceKlines':
            r['h']=max(r['h'],other['h'])
            r['l']=min(r['l'],other['l'])
        joined.append(dict(side=s,symbol=x,time=t,kind=k,hour=i,agree=ok,**r))
    stats['joined']=len(joined)
    stats['agree']=sum(int(row['agree']) for row in joined)
    return [(src,stats,joined)]
def run():
    data=load(IN/'missing_sessions.csv')
    items=[(r['side'],r['symbol'],r['date'],r['kind']) for r in data]
    got=jobs(items,info,workers=4)
    assert len(got)==len(items)
    write(HERE/'session_sources.csv',sorted([v for x,_,_ in got for v in x],key=lambda z:z['url']))
    daily=pd.DataFrame([v for _,v,_ in got]).sort_values(['side','kind','symbol','date'])
    store(daily,'missing_days')
    bars=pd.DataFrame([k for _,_,x in got for k in x]).sort_values(['kind','side','symbol','time','hour'])
    store(bars,'session_pairs')
    print(daily.groupby(['kind','date']).agg(n=('symbol','size'),minutes=('n1m','sum'),hours=('n1h','sum'),
          both=('joined','sum'),equal=('agree','sum')).to_string(),flush=True)
def raw_closures(arg):
    d,s=arg
    path=CACHE/'closed_checks'/(s+'_'+d+'.json')
    if path.exists():return [json.loads(path.read_text())]
    r=one((d,s),side='spot',minute_profile={})[0]
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix('.partial')
    tmp.write_text(json.dumps(r,default=lambda v:v.item(),allow_nan=False))
    tmp.replace(path)
    return [r]
def spot():
    days=[(r['date'],r['symbol']) for r in load(IN/'missing_sessions.csv') if r['side']=='spot']
    got=jobs(days,raw_closures,workers=2)
    assert len(got)==len(days)
    write(HERE/'session_trades_sources.csv',sorted([r[0] for r in got],key=lambda z:z['url']))
    z=pd.DataFrame([r[1] for r in got if r[1] is not None]).sort_values(['symbol','time'])
    store(z,'spot_closures')
    print(z.groupby('time')[['n','errors','v0','v1','v2']].sum().to_string(),flush=True)
def audit():
    from edges import read7
    a=read7('missing_days')
    a['time']=pd.to_datetime(a.date).astype('int64')//1000000
    idx=['side','kind','symbol','time']
    assert not a.duplicated(idx).any()
    b=read7('session_pairs')
    assert not b.duplicated(idx+['hour']).any()
    assert b.hour.between(0,23).all() and (b.h>=b.l).all() and (b.l>0.).all()
    counts=b.groupby(idx).size().reindex(pd.MultiIndex.from_frame(a[idx]),fill_value=0)
    np.testing.assert_array_equal(counts,a.joined)
    r=b[b.kind=='markPriceKlines']
    r[['symbol','time','hour','l','h','o']].to_csv(CF/'session_marks.csv',index=False)
    t=a[a.kind=='klines'].copy()
    old=pd.concat([pd.read_csv(CF/(s+'.csv'),keep_default_na=False,na_values=[''],
          usecols=['symbol','time','quote','taker','trades']).assign(side=s) for s in ('spot','perp')],ignore_index=True)
    t=t.merge(old,on=['side','symbol','time'],how='left',validate='one_to_one')
    assert t.quote.gt(0.).all()
    cols=['quote','taker','trades']
    agree=[np.isclose(t[k],t[k+'_'+h],atol=1.e-6,rtol=1.e-6) for k in cols for h in ('1m','1h')]
    t['day_verified']=np.logical_and.reduce(agree)
    if (IN/'spot_closures.csv.gz').exists():
        raw=read7('spot_closures')
        t=t.merge(raw[['symbol','side','time','n','v0','v1','v2','errors','unordered','quote','taker']],
           on=['symbol','side','time'],validate='one_to_one',how='left',suffixes=['','_raw'])
    else:
        for k in ('n','v0','v1','v2','errors','unordered','quote_raw','taker_raw'):t[k]=np.nan
    t['verified_halt']=((t.side=='spot')&t.day_verified&(t.v2==0)&t['1m_v2'].fillna(0.).eq(0.)&t['1h_v2'].fillna(0.).eq(0.)
           &(t.errors==0)&(t.unordered==0)&(t.trades==t.n)&np.isclose(t.quote,t.quote_raw,rtol=1.e-6,atol=1.e-6)
           &np.isclose(t.taker,t.taker_raw,rtol=1.e-6,atol=1.e-6))
    t['recover']=(t.day_verified&t.joined.eq(24)&t.agree.eq(24))
    need=t[t.recover|t.verified_halt][idx+['verified_halt']]
    cells=need.merge(b[(b.hour<3)&b.agree],on=idx,validate='one_to_many',how='left')
    for s in ['spot','perp']:
        rows=[]
        for (x,time),g in cells[cells.side==s].groupby(['symbol','time']):
            g=g.set_index('hour')
            # Only complete hours can be used. An independently verified closed
            # session carries zero capacity, never a manufactured execution price.
            assert 0 in g.index and (g.verified_halt.all() or len(g)==3)
            row=dict(symbol=x,time=time,slots=7)
            for h in (0,1,2):
                v=g.loc[h,'volume'] if h in g.index else 0.
                row['v'+str(h)]=v
                if h:row['px'+str(h)]=g.loc[h,'quote']/v if v>0 else 0.
            rows.append(row)
        pd.DataFrame(rows,columns='symbol time slots v0 v1 v2 px1 px2'.split()).to_csv(CF/('session_'+s+'.csv'),index=False)
    a=a.merge(t[idx+['day_verified','verified_halt','recover','n','v2']],on=idx,how='left',validate='one_to_one')
    a.rename(columns={'n':'raw_count','v2':'raw_units_02'})[['side','kind','symbol','date','n1m','n1h','partial_1m',
                   'partial_1h','joined','agree','day_verified','verified_halt','recover','raw_count','raw_units_02']].to_csv(
                   RESULT/'session_review.csv',index=False)
    print('independent pairs',len(r),'recovered days',sum(t.recover),'verified closures',sum(t.verified_halt))
if __name__=='__main__':
    for action in sys.argv[1:]:
        {'gaps':gaps,'bars':run,'trades':spot,'audit':audit}[action]()
