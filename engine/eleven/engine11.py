"""Shared account. Sparse targets and cash are distinct from the hourly outcome panel."""
import ctypes as ct
import subprocess,re,tempfile
from functools import lru_cache
from intraday11 import *

CPP=Path(__file__).with_name('trader11.cpp')
def labels(kind):
    match=re.search(r'enum '+kind+r' \{(.+?)\};',CPP.read_text(),re.S)
    return [s.strip().lower() for s in match[1].split(',')[:-1]]
D,H,S,X,A=[labels(k) for k in ['DayField','BarField','Stat','TradeField','AssetField']]
TESTS={'base':{},'none':dict(fund=1),'cap':dict(fund=2),'direct':dict(fund=3),
       'cashstress':dict(fund=4),'double':dict(mult=2.),'delay':dict(lag=1,extra=1),
       'joint':dict(lag=1,extra=1,mult=2.),'thin':dict(capacity=.1),'ten':dict(minimum=10.),
       'exit':dict(penalty=1.),'halt':dict(halt='2025-10-10')}
RISK={'normal':0,'slots':0,'capacity':1,'guard':2,'both':3}

@lru_cache(maxsize=1)
def kernel():
    with tempfile.TemporaryDirectory() as work:
        lib=Path(work)/'trader11.so'
        subprocess.run(['g++','-std=c++17','-O3','-Wall','-Wextra','-Werror','-shared','-fPIC',
                        str(CPP),'-o',str(lib)],check=True)
        fn=ct.CDLL(str(lib)).run11
    P,I=ct.c_void_p,ct.c_int
    fn.argtypes=[P,P,P,P,P,P,I,P,P,I,P,I,I,I,P,P,P,I,P]
    fn.restype=I
    return fn

def ptr(x):
    if x is None:return None
    assert x.dtype in [np.int32,np.float64] and x.flags.c_contiguous
    return x.ctypes.data

def bars(m,h):
    data=np.zeros((len(m.keys),24,len(H)),dtype='d')
    for k,v in zip(H,[h.px,h.cap,h.last,h.lo,h.hi,h.mc]):
        data[:,:,H.index(k)]=np.nan_to_num(v)
    e=m.pay
    d,u=e.row,e.hour
    f=e.rate*e.settle
    data[d,u,H.index('fund')]=f
    cap=.001*e.interval/8.
    data[d,u,H.index('limited')]=np.clip(e.rate,-cap,cap)*e.settle
    data[d,u,H.index('est')]=e.estimate>0.
    # Include the observed settlement in the adverse envelope, even out of its quoted range.
    ok=data[d,u,H.index('bottom')]>0
    data[d,u,H.index('bottom')]=np.where(ok,np.minimum(data[d,u,H.index('bottom')],e.settle),0.)
    data[d,u,H.index('top')]=np.where(ok,np.maximum(data[d,u,H.index('top')],e.settle),0.)
    assert np.isfinite(data).all()
    return data

def daily_state(m,s,bar):
    # Forecast complete UTC 01 exit units from the previous seven observations only.
    units=np.full(m.shape,np.nan)
    p=m.open[m.ix,m.jx]
    rules=m.rule[m.jx]
    quantity=np.minimum(.0001*bar[:,1,H.index('capacity')],rules[:,2])
    quantity=np.minimum(quantity,.0002*m.adv[m.ix,m.jx]/p)
    size=np.floor(quantity/rules[:,1]+1.e-8)*rules[:,1]*p
    units[m.ix,m.jx]=np.where(bar[:,1,H.index('price')]>=0,size,np.nan)
    prior=np.nan_to_num(lag(history(units,7,'median')))
    flag=lag(s.warn,fill=True)
    daily=np.ascontiguousarray(np.column_stack([a[m.ix,m.jx] for a in
                    [m.open,m.mark,m.adv,m.low,m.high,prior,flag]]))
    assert np.isfinite(daily).all() and (daily[:,0]>0).all() and daily.shape[1]==len(D)
    return daily

def packet(m,c,b,start):
    key=np.full(m.t*24,-1,dtype='i')
    if b is None:
        ids=np.zeros((1,1),dtype='i')
        return ids,np.zeros_like(ids,dtype='d'),key,True,False
    ids,w=targets(c,b,start*24)
    key[b.times]=np.arange(len(ids))
    return ids,w,key,b.daily,b.ttl>0

@dataclass
class Result:
    y:np.ndarray
    trades:np.ndarray|None
    asset:np.ndarray|None
    start:int
    end:int
    def series(self,key):return self.y[:,S.index(key)]
    def total(self,key):return self.series(key).sum()
    def daily(self,m):
        frame=pd.DataFrame(self.y,columns=S)
        frame.insert(0,'date',m.date[self.start:self.end+1])
        return frame

class Engine:
    def __init__(self,m,s,bars,books):
        self.m=m
        self.bars=bars
        self.day=daily_state(m,s,bars)
        self.books=books
        self.core={}
        for k,(i,w) in m.core.items():
            n=len(i)
            # Original signal at day D is executed on D+2.
            ids=np.ascontiguousarray(lag(i,2,-1),dtype='i')
            values=np.ascontiguousarray(lag(w,2,0.),dtype='d')
            self.core[k]=(ids,values)
        kernel()
    def prepare(self,c,first):
        b=self.books[name_for(c)] if c.satellite() else None
        return packet(self.m,c,b,first)
    def run(self,c,period='whole',test='base',trace=False,attr=True,request=None,**change):
        if isinstance(c,str):c=CASES_BY_ID[c]
        m=self.m
        start,end=m.span(period)
        ids,w=self.core[c.core]
        plan,ws,key,daily_book,evt=self.prepare(c,start) if request is None else request
        defaults=dict(fund=0,lag=0,extra=0,mult=1.,capacity=1.,minimum=5.,penalty=.05,halt=None,initial=CAP,restrike=False)
        defaults.update(TESTS[test])
        defaults.update(change)
        halt=defaults['halt']
        settings=np.array([defaults['initial'],defaults['mult'],defaults['capacity'],defaults['minimum'],
                            defaults['penalty'],c.weight,defaults['lag'],defaults['extra'],defaults['fund'],
                            RISK[c.risk],daily_book,evt,defaults['restrike'],0 if halt is None else m.date.get_loc(halt)],dtype='d')
        count=(end-start+1)*32 if trace else 0
        for _ in range(2):
            days=np.zeros((end-start+1,len(S)))
            trades=np.zeros((count,len(X))) if trace else None
            assets=np.zeros((m.n,len(A))) if attr else None
            nt=kernel()(ptr(m.addr),ptr(self.day),ptr(self.bars),ptr(m.rule),ptr(ids),ptr(w),w.shape[1],
                        ptr(plan),ptr(ws),ws.shape[1],ptr(key),m.n,start,end,ptr(settings),ptr(days),
                        ptr(trades),count,ptr(assets))
            if nt<0:raise ArithmeticError((nt,c.name,period,test,int((days[:,0]>0).sum())))
            if not trace or nt<=count:break
            count=nt
        assert nt==int(days[:,S.index('fills')].sum()+days[:,S.index('forced')].sum())
        if trace:assert nt<=count
        return Result(days,None if not trace else trades[:nt].copy(),assets,start,end)

def load_engine(check=True):
    m=Day();s=Signals(m)
    meta=json.loads((OUT/'signal_lock.json').read_text())
    if check:
        assert meta['protocol']==PROTOCOL and meta['cases']==sha(OUT/'cases.csv')
        assert meta['hourly']==sha(IN/'hours.npz') and meta['calendar']==sha(IN/'calendar.npz')
    b={k:fetch_book(CACHE/(k+'.npz')) for k in meta['books']}
    assert all(v.hash()==meta['books'][k] for k,v in b.items())
    h=Hours(m)
    return Engine(m,s,bars(m,h),b)

def original_fixture():
    # A fixture restricted to the pre-existing R10 execution window & daily panel.
    # Useful while new hourly data are still being verified. Never used for a new strategy.
    m=Day();s=Signals(m)
    x=SimpleNamespace()
    for k in ('last','lo','hi','mc','px','cap'):
        setattr(x,k,np.zeros((len(m.keys),24)))
    for p,z in [(x.last,m.close),(x.lo,m.low),(x.hi,m.high),(x.mc,m.mark)]:
        p[:]=z[m.ix,m.jx,None]
    for h in (1,2):
        x.px[:,h]=m.tape[:,2*h-2]
        x.cap[:,h]=m.tape[:,2*h-1]
    return Engine(m,s,bars(m,x),{})

def mday(m,r):return m.date[r.start:r.end+1].strftime('%Y-%m-%d').to_numpy()

def refcheck(engine):
    rows=[]
    nav=read(ROOT/'results/round10/nav.csv.gz')
    nav=nav.query("fund=='base' & test=='ordinary'")
    for name,key in [('C','replace_limit'),('E','sticky_limit')]:
        for period in ('whole','late'):
            r=engine.run(name,period,trace=True)
            ref=nav[(nav.name==key)&(nav.period==period)]
            np.testing.assert_array_equal(ref.date.values,mday(engine.m,r))
            errors=np.abs(r.series('nav')-ref.nav.to_numpy())
            assert errors.max()<1.e-6,(name,period,errors.max(),errors.argmax())
            rows.append(dict(name=name,period=period,orders=len(r.trades),max_nav_error=errors.max(),days=len(ref)))
            print('anchor',rows[-1])
            np.testing.assert_allclose(r.asset[:,0].sum(),r.series('nav')[-1]-CAP,atol=1.e-7)
            gain=sum((r.series(k)*sign for k,sign in [('lp',1),('sp',1),('income',1),('fees',-1),('damage',-1)]))
            np.testing.assert_allclose(gain,np.diff(np.r_[CAP,r.series('nav')]),atol=1.e-7)
    return rows

if __name__=='__main__':refcheck(original_fixture())
