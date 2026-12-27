"""Signal-based mandate. A manager can scale strategies and cash. It cannot change their contracts."""
from screen import *
def spot_model(m):
    c=m.sc;q=m.sq;r=c.pct_change(fill_method=None)
    def change(n):return c/c.shift(n)-1.
    vol=r.rolling(21).std().clip(lower=.009)
    liq=q.rolling(30).median()
    ok=((c.rolling(90).count()==90)&(liq>=2.e6)&(q>=5.e5))
    top=liq.where(ok).rank(axis=1,ascending=False,method='first')<=40
    assert top.sum(axis=1)[m.idx >= '2021-01-01'].min() >= 30
    breadth=((c>c.rolling(50).mean())&top).sum(axis=1)/top.sum(axis=1).clip(lower=1)
    btc=c.BTC
    trend=btc>btc.rolling(100).mean()
    gate=trend&(breadth>=.50)
    def plan(score,num,iv,smooth,goal):
        values=score.where(top).values
        ids=np.argsort(-values,axis=1,kind='stable')[:,:num]
        w=(1./col(vol.values,ids)) if iv else np.ones(ids.shape)
        w=np.nan_to_num(w,nan=0.)
        w=w/w.sum(axis=1,keepdims=True).clip(min=1.e-9)
        w[~np.isfinite(col(values,ids)).all(axis=1)]=0.
        i,w=net((ids,w),smooth,m.n)
        if goal:
            z=np.zeros((len(w),21))
            for j in range(21):
                z[j:,j]=(np.nan_to_num(col(r.values[:m.t-j],i[j:]))*w[j:]).sum(axis=1)
            scale=np.minimum(1.,goal/np.maximum(np.std(z,axis=1,ddof=1)*np.sqrt(365),.12))
            w*=scale[:,None]
        return i,np.ascontiguousarray(w*gate.to_numpy()[:,None])
    def rk(x):return x.where(top).rank(axis=1,pct=True)
    quality=rk(change(60))+rk(m.flow.rolling(7).mean()-.5)-rk(vol)+rk(c/c.shift().rolling(55).max())
    lo=plan(-vol,3,False,7,.25)
    hot=plan(quality,6,True,7,.50)
    bt=(np.full((m.t,1),c.columns.get_loc('BTC'),dtype='i'),(btc>btc.shift(30)).to_numpy(float)[:,None])
    t=pd.DataFrame(dict(btc100=trend,btc30=btc>btc.shift(30),breadth=breadth,
        vol=vol.BTC,crash=change(3).BTC<-.10,relative=((change(30).gt(change(30).BTC,axis=0))&top).sum(axis=1)/top.sum(axis=1).clip(lower=1)),index=m.idx)
    t['stable']=pd.read_csv(IN/'stable.csv',index_col=0,parse_dates=True).score.reindex(m.idx)
    assert t.stable.notna().all()
    return [lo,hot,bt],t
def signals(m,u,market):
    t=market.copy()
    d=u.d
    def med(k):return pd.DataFrame(np.where(u.ok,d[k],np.nan),index=m.idx).median(axis=1).fillna(0.)
    t['fee']=med('fund')
    t['pressure']=med('f14')
    t['crowd']=(t.fee.abs()>.0009)|((t.pressure.abs()>.07)&(t.vol>.035))
    t['alert']=(t.vol>.05)|t.crash|t.crowd
    t['broad']=t.btc100&(t.breadth>=.5)
    t['run']=t.broad&(t.breadth>=.65)&(t.relative>=.50)&t.btc30
    t['winter']=(~t.btc100)&(t.breadth<.35)&(~t.btc30)
    t['state']=np.select([t.alert,t.run,t.broad,t.btc30,t.winter],['risk','rally','broad','btc','bear'],default='neutral')
    return t
def alloc(t):
    # Budget order: perpetual long-short, low-vol spot, strength spot, BTC, residual cash.
    def fixed(x):return np.tile(x,(len(t),1))
    static={'ls':[1.,0,0,0],'low':[0.,1,0,0],'strong':[0,0.,1,0],'btc':[0.,0,0,1.],
            'cash':[0.,0,0,0],'eq':[.5,.5,0,0],'half':[.5,.25,0,.25],'thirds':[1/3,1/3,0,1/3]}
    for f in [.6,.75,.9]:
        for tag,z in [('L',[1.,0,0]),('M',[.5,0,.5]),('H',[0.,1,0]),('B',[0.,0,1])]:
            static[tag+str(int(f*100))]=[f]+[(1-f)*x for x in z]
    a={k:fixed(v) for k,v in static.items()}
    trend=t.broad.values;hot=t.run.values;fall=t.winter.values;panic=t.alert.values;btc=t.btc30.values
    def ov(on,x,y):return np.where(on[:,None],x,y)
    def risk_scale(x,q):return ov(panic,q*x,x)
    for label,budget in [('protect',.75),('rotate',.5),('bold',.25)]:
        f=budget;r=1-f
        bull=ov(hot,[f,.2*r,.8*r,0],[f,r,0,0])
        modest=ov(btc,[.75,0,0,.20],[.9,0,0,0])
        z=ov(trend,bull,ov(fall,[.75,0,0,0],modest))
        a[label]=risk_scale(z,.35)
        a[label+'Low']=risk_scale(ov(trend,[f,r,0,0],modest),.5)
        a[label+'Fast']=risk_scale(ov(trend,bull,ov(btc,[f,0,0,r],[1.,0,0,0])),.6)
    a['switch']=ov(panic,[.25,0,0,0],ov(trend,ov(hot,[0.,0,1.,0],[0.,1,0,0]),ov(btc,[0.,0,0,1.],[1.,0,0,0])))
    a['brake']=risk_scale(ov(fall,[.65,0,0,0],[1.,0,0,0]),.35)
    a['riskOff']=ov(panic,[0.,0,0,0],ov(trend,[.65,.35,0,0],[1.,0,0,0]))
    a['small']=risk_scale(ov(trend,[.65,.35,0,0],ov(btc,[.7,0,0,.3],[1.,0,0,0])),.5)
    a['lean']=risk_scale(ov(trend,[.8,.2,0,0],[1.,0,0,0]),.7)
    a['broadOnly']=ov(trend,[.6,.4,0,0],[1.,0,0,0])
    a['trendOnly']=ov(btc,[.7,0,0,.3],[1.,0,0,0])
    x=(t.breadth.to_numpy()-.35).clip(0,.45)/.45
    for j in [.25,.5]:
        y=j*x*trend;z=.20*btc*(~trend)
        a['linear'+str(int(100*j))]=risk_scale(np.column_stack([1-y-z,y*(1-.5*hot),y*.5*hot,z]),.4)
    for key in ['rotate','lean','linear50']:
        a[key+'Smooth']=pd.DataFrame(a[key]).rolling(7,min_periods=1).mean().values
    for z in a.values():assert (z>=0).all() and (z.sum(axis=1)<=1.000001).all()
    return a,set(static)
def combine(m,legs,budget):
    ids=np.column_stack([leg[0] for leg in legs])
    w=np.column_stack([leg[1]*budget[:,i:i+1] for i,leg in enumerate(legs)])
    if not w.any():return np.full((m.t,1),-1,dtype='i'),np.zeros((m.t,1))
    return net((ids,w),1,m.n)
def specs():
    return {k:Plan(**v) for k,v in json.loads((OUT/'lock.json').read_text()).items()}
def select():
    m=Exchange('union',WINDOWS['val'][1]);d=common(m)
    sp,market=spot_model(m)
    plans=specs();rows=[]
    for name in ['baseline','winner']:
        p=plans[name];u=Universe(m,d,p.pool)
        legs=[u.plan(p)]+sp
        t=signals(m,u,market);a,fixed=alloc(t)
        for k,budget in a.items():
            pl=combine(m,legs,budget)
            dev,val=[m.run(pl,1,WINDOWS[tag]) for tag in ['dev','val']]
            ok,sc=score(dev,val)
            kind=('standalone' if k in ['ls','low','strong','btc','cash'] else 'fixed') if k in fixed else 'dynamic'
            rows.append(dict(source=name,name=k,kind=kind,eligible=ok,score=sc,dev=dev['cagr'],val=val['cagr'],
                 dd1=dev['dd'],dd2=val['dd'],prefix=fingerprint(pl,m.t)))
    df=pd.DataFrame(rows).sort_values(['eligible','score','name'],ascending=[False,False,True])
    df.to_csv(OUT/'allocation_screen.csv',index=False)
    z=df.drop_duplicates(['source','kind']);print(z.iloc[:,:9].round(4).to_string(index=False),flush=True)
    lock={}
    for name in ['baseline','winner']:
        p=plans[name];u=Universe(m,d,p.pool)
        t=signals(m,u,market);a,_=alloc(t)
        ky={r.kind:r['name'] for _,r in z[z.source==name].iterrows()}
        ky['average']=a[ky['dynamic']][(m.idx>='2021-01-01')&(m.idx<='2023-12-31')].mean(axis=0).tolist()
        lock[name]=ky
    (OUT/'manager.json').write_text(json.dumps(lock,indent=2))
if __name__=='__main__':select()
