"""Translate historical observations into sparse portfolios without observing a future price."""
from dataclasses import dataclass
from base11 import *
from collections import defaultdict

@dataclass(frozen=True)
class Case:
    name:str
    book:str='cash'
    core:str='C'
    weight:float=0.
    side:str='B'
    risk:str='normal'
    family:str='control'
    focus:bool=False
    def satellite(self):return self.book!='cash'

def cases():
    x=[Case('C',weight=1.),Case('E',core='E',weight=1.),Case('cash80',weight=.8)]
    def add(key,side='B',mix=False,fam='daily',risk='normal',focus=False):
        name=('_'.join([key,side]+([risk] if risk!='normal' else [])))
        x.append(Case(('mix_' if mix else '')+name,key,'C',.8 if mix else 0.,side,risk,fam,focus))
    for k in TIERS:
        for side in 'LSB':add(k,side)
    for k in ['flow','amount','absorb','rising','early','fade','weak','outside10']:
        add(k,'S' if k in ['fade','weak'] else 'L',fam='event')
    for s in 'LSB':
        add('outside',s,True,'mix',focus=s=='B')
        add('outside',s,True,'mix','slots')
    for k in ['early','rising','fade']:
        s='S' if k=='fade' else 'L'
        add(k,s,True,'mix',focus=k=='early')
        add(k,s,True,'mix','slots')
    for style in ('capacity','guard','both'):
        for mix in (False,True):add('outside','B',mix,'risk',style)
    # Early execution at midnight, with the original daily bar and identical clock to the fast experiments.
    for k in ('fast','slow'):
        for n in CLOCKS:
            key=k+str(n)
            for s in 'LSB':
                add(key,s,False,k)
                add(key,s,True,'mix_'+k,focus=k=='fast' and n==1 and s in 'LB')
            if n==1:
                add(key,'B',True,'mix_'+k,'slots')
    for n in CLOCKS:
        for s in 'LS':
            add('vol'+str(n),s,False,'pulse_control')
    for mix in (False,True):add('earlyNow','L',mix,'time_control')
    for s in 'LSB':add('fast1',s,True,'risk','both')
    for n in CLOCKS[:-1]:
        for phase in range(1,n):add(f'fast{n}p{phase}','B',False,'phase')
    assert len({c.name for c in x})==len(x)
    assert sum(c.focus for c in x)==4
    return x
CASES=cases()
CASES_BY_ID={c.name:c for c in CASES}
PRIMARY=[c.name for c in CASES if c.focus]
SCANS=('slow','fast','vol')

def code(key):
    if key=='earlyNow':return 'earlyNow',24,0
    for style in SCANS:
        if key.startswith(style):
            part=key[len(style):].split('p')
            return style,int(part[0]),int(part[1]) if len(part)>1 else 0
    return key,24,0

def leaders(sig,mask):
    # Rank tests use the same breadth at entry and exit on both sides.
    ok=mask&(mask.sum(1,keepdims=True)>=10)
    r=ranks(sig,ok)
    return (ok&(r<=frac(ok,10))), (ok&(r<=frac(ok,5)))

def stop_repeat(events,days=14):
    keep=np.zeros_like(events)
    last=np.full(events.shape[1],-10000)
    for t,x in enumerate(events):
        j=np.flatnonzero(x&(last<=t-days))
        keep[t,j]=True
        last[j]=t
    return keep

def daily_obs(s,key):
    if key in TIERS:
        mask=s.tiers[key]
        a,b=leaders(s.flow,mask)
        c,d=leaders(-s.flow,mask)
        return a,b,c,d,s.flow
    if key=='earlyNow':key='early'
    # No intraday population information or heat labels here.
    v=s.events[key]
    empty=np.zeros_like(v)
    score=s.accel if key=='amount' else (s.min3 if key=='fade' else s.flow)
    if key in ('fade','weak'):return empty,None,v,None,score
    return v,None,empty,None,score

@dataclass
class ListBook:
    # Hours of the decision (UTC) and unscaled integer contract IDs separated by side.
    # Actions use complete information at this time. The account delays and sizes separately.
    times:np.ndarray
    long:np.ndarray
    short:np.ndarray
    daily:bool
    starts:np.ndarray
    ttl:int
    def hash(self):return digest(self.times,self.long,self.short,self.starts)
    def clipped(self,end):
        k=np.searchsorted(self.times,end)
        return ListBook(self.times[:k],self.long[:k],self.short[:k],self.daily,self.starts[:k],self.ttl)
    def matrix(self,side):
        if side=='L':return self.long
        if side=='S':return self.short
        return np.hstack((self.long,self.short))

def select(times,changes,ttl,daily,nl=6,ns=12):
    """Retain first. Fill vacancies by a deterministic strength sort.
    For a timed event the original clock never extends on repeated signals.
    """
    inside=[{},{}]
    total=len(times)
    arrays=[np.full((total,k),-1,dtype='i2') for k in (nl,ns)]
    begins=np.full((total,nl+ns),-1,dtype='i4')
    assert len(changes)==total
    for row,(t,obs) in enumerate(zip(times,changes)):
        for side,held in enumerate(inside):
            if ttl:
                for j,first in list(held.items()):
                    if first+ttl<=t:del held[j]
            else:
                keep=obs[2*side+1]
                for j in list(held):
                    if j not in keep:del held[j]
        for side,held in enumerate(inside):
            cap=arrays[side].shape[1]
            for j in obs[side*2]:
                if len(held)>=cap:break
                if j not in held and j not in inside[1-side]:held[j]=int(t)
            ix=nl if side else 0
            if len(held):
                arrays[side][row,:len(held)]=list(held.keys())
                begins[row,ix:ix+len(held)]=list(held.values())
    return ListBook(np.asarray(times,dtype='i4'),*arrays,daily,begins,ttl)

def event_row(pos,persist,neg,weak,scores):
    def order(mask,flip):
        ix=np.flatnonzero(mask)
        if len(ix)<2:return ix.tolist()
        return ix[np.argsort(scores[ix]*flip,kind='stable')].tolist()
    return (order(pos,-1),set() if persist is None else set(np.flatnonzero(persist).tolist()),
            order(neg,1),set() if weak is None else set(np.flatnonzero(weak).tolist()))

def daily(m,s):
    data={}
    for key in TIERS+EVENTS+['earlyNow']:
        a,b,c,d,v=daily_obs(s,key)
        lag=1 if key=='earlyNow' else 2
        eligible=np.arange(m.start-lag,m.t-lag)
        times=(eligible+lag)*24
        changes=[event_row(a[i],None if b is None else b[i],c[i],None if d is None else d[i],v[i]) for i in eligible]
        for slots in (False,True) if key in ('outside','early','rising','fade') else (False,):
            group=key+('!' if slots else '')
            data[group]=select(times,changes,0 if b is not None else 168,key!='earlyNow',*[(6,12),(2,3)][slots])
    return data

def name_for(c):
    return c.book+('!' if c.risk=='slots' else '')+('_'+c.side if c.book.startswith(('vol','fast')) and c.side!='B' else '')

def targets(c,book,initial):
    """Matrix of signed regime weights, constructed without cash or fill information."""
    ids=np.column_stack([book.long,book.short]).astype('i',order='C')
    nl=book.long.shape[1]
    weight=np.zeros_like(ids,dtype='d')
    for side,sel,size in [('L',slice(None,nl),.30/nl),('S',slice(nl,None),-.30/book.short.shape[1])]:
        if c.side in (side,'B'):weight[:,sel]=(1.-c.weight)*size
        else:ids[:,sel]=-1
    # Fresh starts have no entitlement to fill pre-start pulses.
    if book.ttl:ids[book.starts<initial]=-1
    weight[ids<0]=0.
    return ids,weight

def store_book(path,b):
    np.savez_compressed(path,t=b.times,l=b.long,s=b.short,d=np.int8(b.daily),a=b.starts,w=np.int32(b.ttl))
def fetch_book(path):
    with np.load(path) as a:return ListBook(a['t'],a['l'],a['s'],bool(a['d']),a['a'],int(a['w']))
def verify_book(m,key,b):
    assert (np.diff(b.times)>0).all() and (b.times>=m.start*24).all() and b.times.max()<m.t*24
    ids=b.matrix('B')
    ix=np.nonzero(ids>=0)
    seq=np.sort(ids,axis=1)
    assert not ((seq[:,1:]>=0)&(seq[:,1:]==seq[:,:-1])).any()
    assert ids.max()<m.n
    age=b.times[ix[0]]-b.starts[ix]
    assert (age>=0).all()
    if b.ttl:assert (age<b.ttl).all()
    return dict(book=key,checks=len(ids),long=int((b.long>=0).sum()),short=int((b.short>=0).sum()),
                new_long=int((b.starts[:,:b.long.shape[1]]==b.times[:,None]).sum()),
                new_short=int((b.starts[:,b.long.shape[1]:]==b.times[:,None]).sum()),digest=b.hash())

def daily_counts(m,s):
    rows=[]
    for yr in [0,*range(2021,2027)]:
        day=m.date[m.start:]-pd.Timedelta(days=2)
        d=m.date.get_indexer(day[(day+pd.Timedelta(days=2)).year==yr]) if yr else np.arange(m.start-2,m.t-2)
        for k,z in {**s.tiers,**s.events}.items():
            mask=z[d]
            # Cooldown starts on the first observation of this research calendar.
            cooldown=stop_repeat(z[m.start-2:m.t-2])[d-m.start+2]
            rows.append(dict(year=yr,key=k,days=len(d),active=mask.any(1).sum(),coin_days=mask.sum(),
                         median=np.median(mask.sum(1)),unique=mask.any(0).sum(),cooldown=cooldown.sum(),
                         turnover_median=np.median(s.turn[d][mask]) if mask.any() else np.nan))
    return rows

if __name__=='__main__':
    m=Day();s=Signals(m)
    put('universe.csv',daily_counts(m,s))
    books=daily(m,s)
    put('cases.csv',[c.__dict__ for c in CASES])
    put('daily_books.csv',[verify_book(m,k,b) for k,b in books.items()])
    record('daily_lock.json',dict(protocol=PROTOCOL,anchor=ANCHOR,
        plans={k:b.hash() for k,b in books.items()},features=digest(*s.features()),
        cases=sha(OUT/'cases.csv'),calendar=sha(IN/'calendar.npz')))
    print('Locked daily schedules',len(books),len(CASES),PRIMARY)
