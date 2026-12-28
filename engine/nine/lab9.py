"""Round 9: fixed 14-day equal-day order flow. Only admission and short protection vary."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'engine/eight'))
from flow8 import (Book, SPANS, DATA, Lab, csv, elapsed, CUTOFF, MAIN, FOUR,
                   Plan, Universe, col, weak_order, book)
from book import DAY,HOUR,export
from extra8 import wide_sessions
from execution8 import run,scenario,kernel,replay
from ledger8 import compare

OUT=ROOT/'results/round9'
EIGHT=ROOT/'results/round8'
CACHE=ROOT/'cache/round9'
IN=ROOT/'research/data9/inputs'
for p in (CACHE,OUT):
    p.mkdir(parents=True,exist_ok=True)
PREREG='b233514202837c708c00f5e6142e5903c8ddfc7e'
CAP=1000
BASE='core'
DYNAMIC='hot'
MATCH='matched'
POOL=('core','matched','hot','positive','negative','replace','liquid42','wide72','middle',
      'fast','young','history','both')
PROTECT=('open','limit','veto','guard')
PRIMARY='hot_guard'
MAIN_TRIO=('core_guard','matched_guard',PRIMARY)
NAMES=tuple(a+'_'+b for a in POOL for b in PROTECT)
BRIDGE=('r8','restored','no_size','restored_no_size','all_size','no_peg')
BRIDGES=tuple(k+'_'+v for k in BRIDGE for v in ('open','guard'))
ALL=NAMES+BRIDGES
TRACK=MAIN_TRIO+('core_open','matched_open','hot_open','hot_veto','hot_limit','r8_open')
STAGES=('whole','dev','pair1','pair2','val','post','late')
TREASURY=frozenset(('PAXG','XAUT','USDC','USTC'))
HOT=0.001


def write(filename,table):
    export(filename,table,folder=OUT)


def record(filename,details):
    (OUT/filename).write_text(json.dumps(details,ensure_ascii=False,allow_nan=False,sort_keys=True,indent=2)+'\n')


def fhash(p):
    with open(p,'rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def indices(m,period):
    a,b=SPANS[period] if isinstance(period,str) else period
    return np.arange(m.idx.get_loc(a),m.idx.get_loc(b)+1)


class Market(Book):
    """Include all old listings and the COIN series missing from round 8.

    Keep all segments separate in trading and join their roots only for concentration.
    No listing end, membership at the cutoff, or static rule enters the new pools.
    """
    def __init__(self,through=CUTOFF):
        super().__init__(through=through,expanded=True)
        old=self.n
        self.extra_start=old-self.s
        rules=csv(DATA/'rules.csv').query("side=='perp' and kind=='COIN'").set_index('symbol')
        added=csv(IN/'new_days.csv.gz')
        names=sorted(added.symbol.unique())
        assert len(names)==9 and set(names).isdisjoint(self.fc.columns)
        # Resolve only channel conflicts independently confirmed by the raw trade audit.
        for r in csv(IN.parent/'trade_review.csv').itertuples():
            if r.confirmed:
                loc=(added.symbol==r.symbol)&(added.time==r.time)
                assert loc.sum()==1
                added.loc[loc,['quote','taker']]=[r.quote,r.taker]
        added['date']=pd.to_datetime(added.time,unit='ms')
        added=added[added.date<=through]
        features=['fo','fc','fq','taker','l','h','mark','open_mark']
        keys=['o','c','quote','taker','l','h','closing','opening','lo','hi']
        new=[added.pivot(index='date',columns='symbol',values=k).reindex(index=self.idx,columns=names) for k in keys]
        for field,df in zip(features,new):
            setattr(self,field,pd.concat([getattr(self,field),df],axis=1))
        self.symbol+=['p.'+x for x in names]
        self.n+=len(names)
        extra=rules.loc[names,['minimum','step','max_market_qty']].copy()
        extra['kind']=1.
        assert (extra.to_numpy()>0).all()
        self.rules=np.ascontiguousarray(np.vstack([self.rules,extra.to_numpy()]),dtype='d')
        liq=new[2].rolling(30,min_periods=15).median().clip(upper=new[2],axis=None).shift()
        self.buf=np.pad(self.buf,((0,0),(0,0),(0,len(names))))
        for k,r in enumerate((new[0],new[6],liq,new[8],new[9])):
            self.buf[k,:,old:]=r.fillna(0.).to_numpy()
        f=csv(IN/'new_funding.csv.gz')
        f['date']=pd.to_datetime(f.time//DAY,unit='D')
        f=f[f.date<=through].sort_values(['symbol','time'])
        d=self.idx.get_indexer(f.date)
        j=self.fc.columns.get_indexer(f.symbol)
        assert (j>=self.extra_start).all() and (d>=0).all()
        for attr,values in [('dates',d),('hours',f.time//HOUR%24),('fee',f.rate),
                            ('settle',f.mark),('contracts',j),('est',f.estimate)]:
            v=getattr(self,attr)
            setattr(self,attr,np.r_[v,np.asarray(values,dtype=v.dtype)])
        self.legs=self.dates.astype('i8')*(self.n-self.s)+self.contracts
        self.opening=self.fo.to_numpy()[self.dates,self.contracts]
        assert np.isfinite(self.opening).all()
        def daily(x):
            return pd.DataFrame(self.sum_event(x),index=self.idx,columns=self.fc.columns)
        self.fr=daily(self.fee).where(daily(np.ones(len(self.fee)))>0)
        self.fallback=daily(self.est>0)
        self.ft=daily(self.fee*self.settle)
        self.set_funding()
        self.root_codes=self.fc.columns.str.rstrip('@').to_numpy()
        self.old=self.fc.columns.str.endswith('@')
        self.original=(np.arange(self.n-self.s)<self.extra_start)&~self.old
        assert np.isfinite(self.buf).all() and not self.fc.columns.duplicated().any()
        assert self.fc.shape==(self.t,self.n-self.s)
        assert (self.buf[1][self.buf[0]>0.]>0).all()
        for j in np.flatnonzero(self.old):
            x=self.root_codes[j]
            if x in self.fc:
                assert not (self.fc.iloc[:,j].notna()&self.fc[x].notna()).any()


def high_flags(m):
    # This operation is causal, including at a change in settlement frequency.
    length=elapsed(m)
    limit=HOT*length/8.
    pos,neg=m.fee>=limit,m.fee<=-limit
    def past(ev):
        return pd.DataFrame(m.sum_event(ev)).rolling(7,min_periods=1).max().to_numpy()>0
    return past(pos),past(neg)


def ordered(liq,threshold=72):
    safe=np.where(np.isfinite(liq),-liq,np.inf)
    ids=np.argsort(safe,axis=1,kind='stable')[:,:threshold]
    return np.ascontiguousarray(np.where(np.isfinite(col(safe,ids)),ids,-1),dtype='i')


def pick(ids,ok,n,score=None):
    """Compact a masked shortlist, retaining the original liquidity order on ties."""
    inside=(ids>=0)&ok
    rank=np.where(inside,0. if score is None else -score,np.inf)
    slots=np.argsort(rank,axis=1,kind='stable')[:,:n]
    return np.ascontiguousarray(np.where(col(inside,slots),col(ids,slots),-1),dtype='i')


def dense_select(n,ids):
    z=np.zeros((len(ids),n+1),bool)
    z[np.arange(len(ids))[:,None],ids]=True
    return z[:,:-1]


def past_success(m,ids,signal):
    """Payoff of directional flow relative to same-day peers. Ends at T open, used T close."""
    # The first eligible contribution in this panel is written THREE days after the signal.
    i=ids[:-3]
    side=col(signal[:-3],i)
    ok=(i>=0)&np.isfinite(side)
    assert len(ok)==len(m.idx)-3
    med=np.full(len(ok),np.nan)
    active=ok.any(1)
    med[active]=np.nanmedian(np.where(ok,side,np.nan)[active],axis=1)
    sign=np.sign(side-med[:,None])
    a=col(m.fo.to_numpy()[2:-1],i)
    b=col(m.fo.to_numpy()[3:],i)
    c=col(m.mark.to_numpy()[2:-1],i)
    gone=np.isfinite(a)&~np.isfinite(b)
    value=np.where(gone,c,b)
    delta=np.divide(value,a,out=np.ones_like(a),where=np.isfinite(a)&ok)-1.
    assert np.isfinite(delta).all()
    market=delta.sum(axis=1)/np.maximum(1,ok.sum(axis=1))
    pnl=sign*(delta-market[:,None])-np.where(gone,.05*(1.+delta),0.)
    # Unenterable or tied observations contribute zero. They are never removed as future losers.
    pnl=np.where(np.isfinite(a)&(sign!=0),pnl,0.)
    hist=np.full(signal.shape,np.nan)
    t,k=np.nonzero(ok)
    hist[t+3,i[t,k]]=pnl[t,k]
    avg=pd.DataFrame(hist).rolling(365,min_periods=90).mean().to_numpy()
    return np.round(avg,12),hist


class Candidates(Universe):
    def __init__(self,m,ids,flow14,vol,allow=None):
        self.m=m
        self.ids=ids.copy()
        self.ok=ids>=0
        # A padding column cannot overwrite a valid rank in weak_order's scatter.
        rows=(~self.ok).any(1)
        if rows.any():
            blank=(~dense_select(m.n-m.s,ids[rows])).argmax(axis=1)
            self.ids[rows]=np.where(self.ok[rows],ids[rows],blank[:,None])
        if allow is not None:
            self.ok&=col(allow,self.ids)
        self.d={'f14':col(flow14,self.ids)}
        self.s={};self.r={};self.legs={}
        self.vol=np.maximum(.015,np.nan_to_num(col(vol,self.ids),nan=1.))


def old_plan(m,u):
    score=np.round(weak_order(m,u),12)
    first=u.plan(Plan())
    dummy=np.full((m.t,1),-1,dtype='i'),np.zeros((m.t,1))
    return book(m,u,score,first,dummy,np.ones(m.t),np.zeros(m.t),buffer=False)


def protect(m,plan,negative,kind,lag=2):
    """Array indexed by signal date D; the veto is executed at D+lag open only."""
    ids,w=plan
    assert kind in PROTECT
    if kind=='open':
        return plan
    x=w.copy()
    if kind in ('guard','limit'):
        x=np.minimum(.10,x*(5./6.))
    if kind in ('guard','veto'):
        offset=lag-1
        check=np.zeros_like(x,dtype=bool)
        check[:-offset]=col(negative[offset:],(ids[:-offset]-m.s).clip(min=0))
        total=(x<0.).sum(1)
        x[(x<0.)&check]=0.
        remaining=(x<0.).sum(1)
        ratio=remaining/np.maximum(total,1)
        x=np.where(x>0.,x*ratio[:,None],x)
    return ids,np.ascontiguousarray(x,dtype='d')


class Research:
    def __init__(self,m):
        self.m=m
        q,b=m.fq,m.taker
        signed=((2.*b-q)/q).where(q.gt(0)&b.ge(0)&b.le(q))
        self.flow=signed.rolling(14).mean().to_numpy()
        self.vol=m.fc.pct_change(fill_method=None).rolling(21).std().to_numpy()
        self.turn=q.rolling(30).median().to_numpy()
        self.fast=q.rolling(7).median().to_numpy()
        self.old=(m.fc.rolling(90).count()==90).to_numpy()
        gate=(q>=1250000.)&(m.fr.rolling(7).count()==7)&(m.fc.rolling(30).count()==30)
        self.eligible=gate.to_numpy()&(self.turn>=5000000.)&np.isfinite(self.flow)
        self.pos,self.neg=high_flags(m)
        self.hot=self.pos|self.neg
        self.sizes=(m.rules[m.s:,0]<=12.)&(m.fc.to_numpy()*m.rules[m.s:,1]<=12.)
        self.all=np.ones(m.n-m.s,bool)

    def opportunity(self,include=None):
        m=self.m
        mask=self.all if include is None else include
        eligible=self.eligible&mask
        ok=self.old&eligible
        self.ids=ordered(np.where(ok,self.turn,np.nan))
        self.ilist=self.ids[:,36:]
        self.prior,self.returns=past_success(m,self.ids,self.flow)
        return self.ids

    def choose(self,include=None,bridges=True):
        m=self.m
        mask=self.all if include is None else include
        ids=self.opportunity(mask)
        spine=ids[:,:36]
        outer=ids[:,36:]
        def expand(check,score=None):
            new=pick(outer,col(check,outer),6,None if score is None else col(score,outer))
            return np.column_stack([spine,new])
        results={'core':spine, 'liquid42':ids[:,:42],'wide72':ids,'middle':ids[:,6:42]}
        results['hot']=expand(self.hot)
        results['matched']=np.column_stack([spine,np.where(results['hot'][:,36:]>=0,outer[:,:6],-1)])
        results['positive']=expand(self.pos)
        results['negative']=expand(self.neg)
        results['history']=expand(self.prior>0.,self.prior)
        results['both']=expand((self.prior>0.)&self.hot,self.prior)
        tail=ids[:,30:]
        results['replace']=np.column_stack([ids[:,:30],pick(tail,tail>=0,6,col(self.hot,tail).astype(float))])
        results['fast']=ordered(np.where(self.old&self.eligible&mask,self.fast,np.nan),36)
        young=(~self.old)&self.eligible&self.hot&mask
        results['young']=np.column_stack([spine,ordered(np.where(young,self.turn,np.nan),6)])
        if bridges:
            for key,valid in [('r8',m.original),('restored',np.arange(len(mask))<m.extra_start),
                              ('no_size',m.original),('restored_no_size',np.arange(len(mask))<m.extra_start),
                              ('all_size',self.all),('no_peg',~np.isin(m.root_codes,list(TREASURY)))]:
                results[key]=ordered(np.where(self.old&self.eligible&mask&valid,self.turn,np.nan),36)
        return results

    def plan(self,k,ids):
        allow=self.sizes if k in ('r8','restored','all_size') else None
        return old_plan(self.m,Candidates(self.m,ids,self.flow,self.vol,allow))

    def plans(self,pools,lag=2):
        result={}
        for key,ids in pools.items():
            raw=self.plan(key,ids)
            for style in (PROTECT if key in POOL else ('open','guard')):
                result[key+'_'+style]=protect(self.m,raw,self.neg,style,lag)
        return result


def delayed(r,plans):
    return {name:protect(r.m,plans[name.rsplit('_',1)[0]+'_open'],r.neg,name.rsplit('_',1)[1],3)
            for name in plans}


def fingerprint(a):
    if np.issubdtype(a.dtype,np.floating):
        a=np.round(a,12)
        a=np.where(a==0.,0.,a)
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def plan_hash(m,plan,end=None):
    i,w=plan
    i,w=i[:end],w[:end]
    # Hash sparse target coordinates, not padding columns at the end of each run.
    row,k=np.nonzero(abs(w)>1.e-10)
    a=np.column_stack([row,i[row,k],np.round(w[row,k],12)])
    return fingerprint(a)


def load_locked():
    m=Market()
    r=Research(m)
    pools=r.choose()
    plans=r.plans(pools)
    stamp=json.loads((OUT/'lock.json').read_text())
    assert set(plans)==set(ALL) and stamp['preregistration']==PREREG
    assert stamp['target']=={k:plan_hash(m,v) for k,v in plans.items()}
    assert stamp['pools']=={k:fingerprint(v) for k,v in pools.items()}
    return m,r,pools,plans
