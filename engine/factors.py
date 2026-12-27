"""Public historical signals, time-varying universes and independent long / short portfolios."""
from core import *
from dataclasses import dataclass,asdict,replace
from scipy.stats import rankdata

WINDOWS=dict(dev=('2021-01-01','2023-12-31'),val=('2024-01-01','2024-12-31'),
             late=('2025-01-01','2026-12-26'),whole=('2021-01-01','2026-12-26'),skip21=('2022-01-01','2026-12-26'))
POOLS={'top18':18,'top36':36,'top60':60,'mature':36,'stable':36}
def col(x,i):return np.take_along_axis(x,i,axis=1)
def rank(v):
    count=np.isfinite(v).sum(axis=1,keepdims=True)
    return (rankdata(np.where(np.isfinite(v),v,np.nan),axis=1,nan_policy='omit')-.5)*2/np.maximum(count,1)-1
def flow(t,q,n):
    return (2*t-q).rolling(n).sum()/q.rolling(n).sum()
def index_frame(path,fields,index,cols):
    f=pd.read_csv(IN/path,na_filter=False)
    if 'time' in f:f['date']=pd.to_datetime(f.time//86400000,unit='D')
    else:f['date']=pd.to_datetime(f.date)
    f=f[(f.date<=index[-1])&f.symbol.isin(cols)]
    return [f.pivot(index='date',columns='symbol',values=k).reindex(index=index,columns=cols) for k in fields]
def common(m):
    p=m.fc;q=m.fq;r=p.pct_change(fill_method=None)
    med=q.rolling(30).median()
    ok=(p.rolling(90).count()==90)&(med>=5.e6)&(q>=1.25e6)&(m.fr.rolling(7).count()==7)
    high=(m.h/p.shift()-1).rolling(30).max()
    fl=ok & (q.rolling(30).min()>=2.e6)&(high<.60)
    old=ok&(p.rolling(180).count()==180)&(med>=1.e7)
    gates=dict(regular=med.where(ok).values,stable=med.where(fl).values,mature=med.where(old).values)
    allow=(m.rules[m.s:,0]<=12.)&(m.fc.values*m.rules[m.s:,1]<=12.)
    t,v,n,quote=index_frame('flow.csv.gz',['taker','volume','trades','quote'],m.idx,p.columns)
    np.testing.assert_allclose(quote.where(p.notna()).values,q.values,rtol=1.e-7,atol=1.e-7)
    t=t.where((t>=0)&(t<=q+1.e-6))
    cv=flow(t,q,14);sd=r.rolling(21).std()
    def ret(k):return p/p.shift(k)-1
    def add(a,key,value):a[key]=value.replace([np.inf,-np.inf],np.nan).to_numpy(copy=True)
    a={}
    for k in [3,7,14,21,28,56,90]:add(a,'f'+str(k),flow(t,q,k))
    for k,x in [('acc',flow(t,q,5)-cv),('steady',(t/q-.5).rolling(14).mean()/(t/q).rolling(14).std()),
        ('persistence',(2*t>q).astype(float).where(t.notna()).rolling(14).sum()),
        ('rev',-ret(5)),('mom',ret(30)),('trend',ret(60)/sd),
        ('resid',ret(30)-r.rolling(45).cov(r.BTC).div(r.BTC.rolling(45).var(),axis=0).mul(ret(30).BTC,axis=0)),
        ('carry',-m.fr.rolling(7).sum()),('carry1',-m.fr),('mom10',ret(10)),('vol',sd),
        ('liq',q.rolling(3).mean()/med),('low',-sd),
        ('imbalance',cv-ret(14)),('eff',p.diff().rolling(20).sum()/p.diff().abs().rolling(20).sum()),
        ('vwap',p/(q.rolling(5).sum()/v.rolling(5).sum())-1),
        ('ticket',(q/n).rolling(3).mean()/(q/n).rolling(30).mean()-1),
        ('location',((2*p-m.l-m.h)/(m.h-m.l)).rolling(7).mean()),
        ('spike',high),('jump',r.rolling(14).max()),('fund',m.fr.rolling(3).mean()),
        ('stableVol',-(r.abs()*q).rolling(20).std()/(r.abs()*q).rolling(20).mean()),
        ('recent',p.rolling(20).apply(np.argmax,raw=True)-9.5),
        ('breakout',p/p.shift().rolling(55).max()),('impact',-(r.abs()/q).rolling(14).mean())]:
        add(a,k,x)
    # Only identical symbol conventions are aligned. Missing spot history never acts as a sell.
    sq,st=index_frame('spot/agg.csv.gz',['quote','taker'],m.idx,p.columns)
    st=st.where((st<=sq+1.e-6)&(st>=0))
    add(a,'spot',flow(st,sq,14))
    add(a,'basis',m.fc/m.sc.reindex(columns=p.columns)-1.)
    return gates,allow,a

@dataclass(frozen=True)
class Plan:
    pool:str='top36'
    long:str='f14'
    short:str='f14'
    limit:float=.14
    guard:str='off'
    number:int=3
    span:int=7
    @property
    def key(self):
        return '.'.join(map(str,asdict(self).values()))
    @property
    def kind(self):
        if self.long!=self.short:return 'split'
        if self.long in ('f3','f7','f14','f21','f28','f56','f90','steady','persistence','acc'):return 'flow'
        return 'multi'
def grid():
    for pool in POOLS:
        q=Plan(pool)
        for k in ['f3','f7','f14','f21','f28','f56','f90','steady','persistence','acc','mix','legacy',
                  'tech','fastSlow','order','economic','market','moment','contrary','balanced','spotMix','crowd']:
            for cap in [.14,.10]:yield replace(q,long=k,short=k,limit=cap)
        for f in ['eff','resid','rev','mom','low','carry','liq','vwap','location','recent','impact','ticket','breakout','basis','spike','trend','acc']:
            for sign in ['+','-']:yield replace(q,long=sign+f,short=sign+f)
        for l in ['f14','f7','f28','moment','economic','order','spotMix','tech']:
            for h in ['f14','f7','f28','contrary','crowd','market','economic','order']:
                if l!=h:
                    for cap in [.10,.14]:yield replace(q,long=l,short=h,limit=cap)
        for l,h in [('f14','f14'),('order','crowd'),('moment','f14'),('f14','economic')]:
            for guard in ['jump','panic','scaled','confirm']:
                for cap in [.10,.14]:yield replace(q,long=l,short=h,guard=guard,limit=cap)
        for k in [2,3,4,5]:
            for cap in [.06,.08,.10,.14]:
                for span in [3,7,14]:
                    if k==3 and span==7 and cap in [.10,.14]:continue
                    yield replace(q,number=k,limit=cap,span=span)
class Universe:
    def __init__(self,m,data,pool,subset=None,compact=False):
        gates,allow,raw=data
        liq=gates[pool if pool in gates else 'regular']
        if subset is not None:liq=np.where(subset[None,:],liq,np.nan)
        n=POOLS[pool];ids=np.argsort(-liq,axis=1,kind='stable')[:,:n]
        self.ids=ids;self.m=m
        self.ok=ok=np.isfinite(col(liq,ids)) & col(allow,ids)
        self.d=d={k:col(v,ids) for k,v in raw.items()}
        self.r={};self.s={};self.legs={}
        self.vol=np.maximum(.015,np.nan_to_num(d['vol'],nan=1.))
    def score(self,k):
        if k in self.s:return self.s[k]
        def x(name):
            if name not in self.r:
                self.r[name]=np.nan_to_num(rank(np.where(self.ok,self.d[name],np.nan)))
            return self.r[name]
        f=x('f14')
        if k in self.d:val=self.d[k]
        elif k[0] in '+-':val=f+(.4 if k[0]=='+' else -.4)*x(k[1:])
        elif k in ['legacy','mix']:
            # Re-rank within small-account eligible names for this edition.
            dec=lambda y:np.floor(5*(1+x(y)))-4.5
            old=.5*dec('carry1')-.2*dec('mom10')+.15*self.d['recent']
            val=.4*x('resid')+.3*np.nan_to_num(rank(np.where(self.ok,old,np.nan)))+.3*x('stableVol')
            if k=='mix':val=val+.5*f
        else:
            recipes={
             'tech':{'eff':.3,'recent':.2,'location':.15},
             'fastSlow':{'f7':.4,'f28':.4},
             'order':{'steady':.3,'acc':.2,'ticket':.1},
             'economic':{'carry':.4,'impact':.2},
             'market':{'resid':.3,'vwap':.2,'liq':.15},
             'moment':{'trend':.35,'eff':.25,'breakout':.15},
             'contrary':{'rev':.35,'carry':.25},
             'balanced':{'resid':.25,'eff':.15,'carry':.25,'low':.15},
             'spotMix':{'spot':.35,'basis':-.2},
             'crowd':{'carry':.35,'spike':.25,'basis':-.2}}
            val=f+sum(v*x(j) for j,v in recipes[k].items())
        self.s[k]=np.where(self.ok&np.isfinite(self.d['f14']),val,np.nan)
        return self.s[k]
    def plan(self,p):
        n=p.number
        x=self.score(p.long);y=self.score(p.short)
        good=np.isfinite(x)&np.isfinite(y)
        if p.guard=='confirm':
            good=good&~(np.isfinite(self.d['spot'])&(self.d['spot']*self.d['f14']<0))
        buy=np.argsort(np.where(good,x,-np.inf),axis=1,kind='stable')[:,-n:]
        mask=good.copy();np.put_along_axis(mask,buy,False,axis=1)
        if p.guard in ['jump','panic']:mask&=(self.d['jump']<.25)
        if p.guard=='panic':mask&=(self.d['fund']>=-.001)&(self.d['spike']<.55)
        sell=np.argsort(np.where(mask,y,np.inf),axis=1,kind='stable')[:,:n]
        active=(good.sum(axis=1)>=10)&(mask.sum(axis=1)>=n)
        def weights(ix,limit):
            w=1/col(self.vol,ix);w=np.minimum(limit,.4*w/w.sum(axis=1,keepdims=True))
            if p.guard=='scaled':
                w*=np.clip(.055/col(self.vol,ix),.25,1.)
            return w*active[:,None]
        ids=col(self.ids,np.column_stack([buy,sell]))+self.m.s
        w=np.column_stack([weights(buy,.22),-weights(sell,p.limit)])
        return net((ids,w),p.span,self.m.n)
