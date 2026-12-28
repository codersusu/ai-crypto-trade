"""State-dependent controls around the unchanged, pinned round 8 settlement and fill engine."""
from state10 import *
from dataclasses import dataclass
from functools import lru_cache
import ctypes as ct
import subprocess
import tempfile
from execution8 import summary,FIELDS,COUNT

TRACE='gross_before largest pair short_before buffer eta corr margin exit crowd fund jump severity tier raw_budget outage'.split()
assert len(TRACE)==16
MODES=['open','limit','switch','two','defense','long','short','flat','calendar']
TESTS=dict(ordinary={},joint=dict(lag=3,mult=2.),late1=dict(lag=3),double=dict(mult=2.),
           thin=dict(part=.00002,participation=.00001),floor10=dict(minimum=10.),
           heavy=dict(penalty=1.),halt1=dict(halt=1),halt3=dict(halt=3),stale=dict(halt=-1))


def variant(name):
    key,rule=name.split('_')
    if rule.startswith(('only','omit')):
        bit=1<<FLAGS.index(rule[4:])
        return key,2,bit if rule.startswith('only') else 31-bit
    return key,MODES.index(rule),31


@lru_cache(maxsize=1)
def kernel10():
    # Keep one source of truth for the fills. No research code from earlier rounds is edited.
    path=ROOT/'engine/eight/portfolio.cpp'
    assert fhash(path)=='fb1e7308bc8a05112c6f8d6e33d2f564df1ca563d821cc86ef8826a15dd1576d'
    code=path.read_text()
    for before,after in [
        ('int run8(', 'int run10('),
        ('unsigned char *missing) {','''unsigned char *missing, const double *state,
        const double *corr, int mode, int mask, double baseRatio, double limitedRatio,
        const double *calendar, const unsigned char *outage, double *trace) {'''),
        ('const bool active=i>=start+lag-2;',Path(__file__).with_name('control10.inc').read_text()),
        ('const double w=weights[sig*K+k];\n        if (j<0 || fabs(w)<1.e-10) continue;\n        if (j>=N',
         'const double w=adjust(weights[sig*K+k]);\n        if (j<0 || fabs(w)<1.e-10) continue;\n        if (j>=N')
    ]:
        assert code.count(before)==1,before
        code=code.replace(before,after)
    with tempfile.TemporaryDirectory() as work:
        lib=Path(work)/'ten.so'
        subprocess.run(['g++','-std=c++17','-O3','-Wall','-Werror','-shared','-fPIC','-x','c++',
                        '-','-o',str(lib)],input=code.encode(),check=True)
        s=ct.CDLL(str(lib)).run10
    P,I,D=ct.c_void_p,ct.c_int,ct.c_double
    s.argtypes=[P,P,I,I,P,P,I,I,I,I,D,D,D,D,I,D,P,P,I,P,D,P,P,P,I,I,D,D,P,P,P]
    s.restype=I
    return s


@dataclass
class Result:
    stats: dict
    y: pd.DataFrame
    state: pd.DataFrame
    trades: pd.DataFrame|None
    plan: tuple|None


def policy(m):
    # 1 means no order window, 2 means stale signal, permit close-only.
    schedule={}
    days=m.idx.get_indexer(HALTS)
    assert (days>=0).all()
    for i in (0,-1,1,3):
        q=np.zeros(m.t,dtype='u1')
        for d in days:
            q[d:d+abs(i)]=1 if i>0 else 2
        schedule[i]=q
    return schedule


def realized_plan(raw,selection,rule,lo,hi,lag,flat):
    ids,w=raw
    ix=slice(lo-lag,hi-lag+1)
    original=w[ix]
    limited=np.minimum(.10,original*(5./6.))
    u=np.zeros_like(w)
    k=selection.tier.to_numpy()[:,None]
    if rule=='long': a=np.where(original>0.,limited,original)
    elif rule=='short': a=np.where(original<0.,limited,original)
    elif rule=='flat': a=flat[0]*original+flat[1]*limited
    else: a=np.where(k==0.,original,np.where(k==1.,limited,limited*.5))
    u[ix]=np.where(selection.outage.to_numpy()[:,None]>0.,0.,a)
    return ids,u


class Lab:
    def __init__(self):
        m,r,g,raw,days=load()
        self.m=m;self.r=r;self.g=g;self.raw=raw;self.days=days
        self.tape=hours(m)
        self.feat=conditions(m,r,self.tape)
        lock=json.loads((OUT/'lock.json').read_text())
        assert fingerprint(self.feat)==lock['risk']
        # A stranded long in the 1/10-capacity stress survived beyond the
        # prefetch horizon. Fill execution windows only, after signal lock.
        tail=csv(IN/'tail.csv.gz')
        assert len(tail)==14 and (tail.symbol=='ASR').all()
        day=m.idx.get_indexer(pd.to_datetime(tail.time,unit='ms'))
        j=m.symbol.index('p.ASR')
        assert not (self.r.ids[day[0]-7:day[-1]+8]==j-m.s).any()
        assert (self.tape[0,day,j]<0.).all()
        assign(self.tape,m,tail,'')
        assert (self.tape[0,day,j]>0.).all()
        self.corr={(k,lag):correlation(m,p,lag) for k,p in raw.items() for lag in (2,3)}
        for (k,lag),values in self.corr.items():
            assert fingerprint(values)==lock['correlation'][k+str(lag)]
        self.schedule=policy(m)
        self.calendar=np.zeros(m.t)
        self.flat=(0.,1.)
        self.missing=np.zeros((m.t,m.n),dtype='u1')
        assert m.rules.flags.c_contiguous and m.buf.flags.c_contiguous
        assert self.feat.flags.c_contiguous and self.tape.flags.c_contiguous
        for ids,w in raw.values():
            assert ids.flags.c_contiguous and w.flags.c_contiguous and ids.dtype==np.int32 and w.dtype==np.float64
        kernel10()

    def run(self,name,period,*,mode='days',lag=2,mult=1.,part=.0002,participation=.0001,
            minimum=5.,penalty=.05,halt=0,cap=1000.):
        # Caller sets the funding scenario. Each call starts flat and estimates
        # liquidity and margin again from this account's own current inventory.
        m=self.m
        assert getattr(m,'insession',False) and cap>0 and lag in (2,3)
        key,pol,bits=variant(name)
        if pol in (7,8):
            assert getattr(self,'calibrated',False)
        ids,w=self.raw[key]
        a,b=span(m,period)
        assert 0<lag<=a<=b<m.t
        s=b-a+1
        v=np.zeros((s,COUNT))
        full=mode=='full'
        orders=np.zeros(((s*200+32) if full else 0,10))
        trace=np.zeros((s,len(TRACE))) if mode!='array' else None
        n=kernel10()(m.buf.ctypes.data,m.rules.ctypes.data,m.t,m.n,
            ids.ctypes.data,w.ctypes.data,ids.shape[1],a,b,lag,cap,mult,part,minimum,0,penalty,
            v.ctypes.data,orders.ctypes.data,len(orders),self.tape.ctypes.data,participation,
            self.missing.ctypes.data,self.feat.ctypes.data,self.corr[key,lag].ctypes.data,
            pol,bits,*self.flat,self.calendar.ctypes.data,self.schedule[halt].ctypes.data,
            trace.ctypes.data if trace is not None else None)
        assert n>=0 and np.isfinite(v).all()
        if mode=='array':return v
        assert np.isfinite(trace).all()
        y=pd.DataFrame(v,index=m.idx[a:b+1],columns=m.names+FIELDS).rename_axis('date')
        risk=pd.DataFrame(trace,index=y.index,columns=TRACE)
        stats=summary(v,cap)
        plan=trades=None
        if full:
            assert n<=len(orders)
            trades=pd.DataFrame(orders[:n],columns='time id units price cost position kind cash signal session'.split())
            trades.id=trades.id.astype('i')
            for field in ('time','signal'):
                trades[field]=m.idx[trades[field].astype(int)]
            trades.loc[trades.kind==2,'signal']=pd.NaT
            trades['symbol']=np.array(m.symbol)[trades.id]
            plan=realized_plan((ids,w),risk,name.split('_')[1],a,b,lag,self.flat)
        return Result(stats,y,risk,trades,plan)

    def calibrate(self):
        # We consume only the three decisions, never P&L, and close the training
        # book at the last day of 2022. All evaluated mixtures start in 2023+.
        assert not getattr(self.m,'insession',False)
        with scenario(self.m,self.tape,'base'):
            v=self.run('replace_switch','pair1')
        assert v.y.index[-1]==pd.Timestamp('2022-12-31')
        t=v.state.tier.to_numpy()
        assert len(t)==730
        freq=np.bincount(t.astype(int),minlength=3)/len(t)
        self.flat=(float(freq[0]),float(freq[1]+.5*freq[2]))
        self.tiers=t.copy()
        self.calibrated=True
        return freq
