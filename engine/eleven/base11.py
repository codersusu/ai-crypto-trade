"""UTC portfolio calendar and observable inputs only. No labels or returns from the future."""
from pathlib import Path
from types import SimpleNamespace
import hashlib, json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
SRC=ROOT/'research/data11'
IN=SRC/'inputs'
CACHE=ROOT/'cache/round11'
OUT=ROOT/'results/round11'
for p in (CACHE,OUT):p.mkdir(exist_ok=True,parents=True)
PROTOCOL='18b52746032c0b9539170b7ccd09f94ec037a14c'
ANCHOR='9c1f44fc0f92ef8fa174c76b00e8ac259620d24f'
START='2021-01-01'
END='2026-12-26'
LATE='2025-01-01'
CAP=1000.
SEED=110729
TIERS=['front','outer','small','tail','thin','outside']
EVENTS=['flow','amount','absorb','rising','early','fade','weak','outside10']
CLOCKS=(24,8,4,1)
STAGES=dict(whole=(START,END),late=(LATE,END),early=(START,'2022-12-31'),middle=('2023-01-01','2024-12-31'))
def read(f,**kw):
    return pd.read_csv(f,keep_default_na=False,na_values=[''],float_precision='round_trip',**kw)
def put(f,x,folder=OUT):
    a=x if isinstance(x,pd.DataFrame) else pd.DataFrame(x)
    a.to_csv(folder/f,index=False,compression={'method':'gzip','mtime':0,'compresslevel':5} if f.endswith('.gz') else None)
def record(f,x,folder=OUT):
    (folder/f).write_text(json.dumps(x,ensure_ascii=False,allow_nan=False,indent=2,sort_keys=True)+'\n')
def sha(f):
    with open(f,'rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
def digest(*v):
    h=hashlib.sha256()
    for x in v:
        a=np.ascontiguousarray(x)
        h.update(str((a.dtype,a.shape)).encode())
        h.update(a)
    return h.hexdigest()
def history(a,k,op,required=None):
    return getattr(pd.DataFrame(a).rolling(k,min_periods=k if required is None else required),op)().to_numpy()
def lag(a,k=1,fill=np.nan):
    assert k>0
    out=np.empty_like(a)
    out[:k]=fill
    out[k:]=a[:-k]
    return out
def safe(x,y):
    with np.errstate(divide='ignore',invalid='ignore'):
        v=x/y
    return np.where(np.isfinite(v),v,np.nan)
def ranks(value,mask):
    """Stable order. Contract ID is the last tie-break, first for both directions."""
    assert value.shape==mask.shape
    ids=np.argsort(np.where(mask,-value,np.inf),axis=1,kind='stable')
    rank=np.empty_like(ids,dtype='i2')
    rank[np.arange(len(ids))[:,None],ids]=np.arange(1,value.shape[1]+1)
    return np.where(mask,rank,0).astype('i2')
def frac(mask,k=10):
    return ((mask.sum(1,keepdims=True)+k-1)//k).astype('i2')
def ymd(a):return str(pd.Timestamp(a).date())

class Day:
    def __init__(self,through=END):
        with np.load(IN/'calendar.npz',allow_pickle=False) as f:
            self.date=pd.DatetimeIndex(f['days'])
            self.t=self.date.get_loc(through)+1
            self.date=self.date[:self.t]
            self.n=len(f['symbols'])
            self.symbols=f['symbols']
            self.roots=np.char.rstrip(self.symbols,'@')
            self.rule=np.ascontiguousarray(f['rule'])
            self.start=self.date.get_loc(START)
            self.late=self.date.searchsorted(LATE)
            self.shape=self.t,self.n
            cells=f['cells']
            nc=np.searchsorted(cells,self.t*self.n)
            self.keys=cells[:nc]
            self.addr=np.full(self.shape,-1,dtype='i4')
            self.addr.ravel()[self.keys]=np.arange(nc,dtype='i4')
            self.ix,self.jx=np.divmod(self.keys,self.n)
            def full(k,fill):
                z=f[k][:nc]
                a=np.full(self.shape,fill,z.dtype)
                a.ravel()[self.keys]=z
                return a
            for key in ('open','mark','low','high','close','quote','taker','f14','adv'):
                setattr(self,key,full(key,np.nan))
            self.eligible=full('qualified',False)
            self.old=full('age',False)
            self.tape=f['tape'][:nc].copy()
            mask=f['day']<self.t
            self.pay=SimpleNamespace(**{k:f[k][mask] for k in ('day','hour','asset','settle','rate','estimate','interval')})
            self.core={z:(f['ids'+z][:self.t].copy(),f['weight'+z][:self.t].copy()) for z in ['C','E']}
            self.rank72=f['universe'][:self.t].copy()
        e=self.pay
        e.row=self.addr[e.day,e.asset]
        assert (e.row>=0).all() and (self.rule[:,1]>0.).all()
        self.valid=self.addr>=0
        self.funding=np.zeros(self.shape)
        np.add.at(self.funding,(e.day,e.asset),e.rate*e.settle)
        self.paid=np.zeros(self.shape,bool)
        self.paid[e.day,e.asset]=True
        self.negative=np.zeros(self.shape,bool)
        b=e.rate<=-.001*e.interval/8
        self.negative[e.day[b],e.asset[b]]=True
        self.negative=history(self.negative,7,'max',1)>0
    def span(self,period='whole'):
        if isinstance(period,str):period=STAGES[period]
        return tuple(self.date.get_loc(x) if isinstance(x,str) else x for x in period)
    def restart(self):
        for d in pd.date_range(START,LATE,freq='MS'):
            k=self.date.get_loc(d)
            yield k,k+719
    def datehour(self,hr):
        x=np.asarray(hr)
        return self.date[x//24]+pd.to_timedelta(x%24,unit='h')

class Signals:
    def __init__(self,m):
        self.m=m
        q=m.quote
        self.turn=med=history(q,30,'median')
        self.r7=safe(m.close,lag(m.close,7))-1
        self.r1=safe(m.close,lag(m.close))-1
        self.vol=history(self.r1,21,'std')
        self.accel=safe(history(q,3,'median'),lag(history(q,27,'median'),3))
        self.imb=x=np.where((m.taker>=0)&(m.taker<=q),safe(2*m.taker-q,q),np.nan)
        self.flow=f=history(x,14,'mean')
        np.testing.assert_allclose(f[m.old],m.f14[m.old],atol=2.e-12)
        age=history(m.valid,90,'sum')==90
        np.testing.assert_array_equal(m.old,age)
        base=age&(history(m.paid,7,'sum')==7)&np.isfinite(f)
        ok=base&(med>=5000000)&(q>=1250000)
        np.testing.assert_array_equal(ok,m.eligible&age)
        self.rank=p=ranks(med,ok)
        rows,cols=np.nonzero(m.rank72>=0)
        np.testing.assert_array_equal(p[rows,m.rank72[rows,cols]],cols+1)
        self.tiers=dict(front=(p>0)&(p<=36),outer=(p>36)&(p<=72),small=(p>72)&(p<=150),
            tail=p>150,thin=base&(q>=250000)&(med>=1e6)&(med<5e6),outside=p>72)
        self.today=a=ranks(q,m.valid&(q>0))
        self.cold=history(a>72,7,'sum')==7
        self.hot=(a>0)&(a<=36)
        self.moves=(safe(m.high,lag(m.mark))-1.)
        self.warn=m.negative|(self.moves>=.25)|~m.valid
        self.min3=history(x,3,'mean')
        before=lag(history(x,11,'mean'),3)
        self.decay=(self.min3<0)&(self.min3<before)
        mask=self.tiers['outside']
        A=ranks(f,mask)
        B=ranks(-f,mask)
        count=mask.sum(1,keepdims=True)
        enough=count>=10
        strong=mask&enough&(A<=frac(mask))&(f>0)
        weak=mask&enough&(B<=frac(mask))&(f<0)
        quiet=mask&self.cold&enough
        mild=self.r7<=.10
        rising=self.accel>=1.5
        pop=self.r7>=.20
        self.cases={
            'flow':(quiet,strong),'amount':(quiet&mild,rising),
            'absorb':(quiet&mild,strong),'rising':(quiet&rising,strong),
            'early':(quiet&mild&rising,strong),'fade':(mask&enough&pop,self.decay),
            'weak':(quiet,weak),'outside10':(mask&enough,strong)}
        self.events={k:ob&sig for k,(ob,sig) in self.cases.items()}
        assert not (self.events['early']&~self.cold).any()
    def features(self):
        return [self.rank,self.today,self.cold,self.warn,*self.tiers.values(),*self.events.values()]
