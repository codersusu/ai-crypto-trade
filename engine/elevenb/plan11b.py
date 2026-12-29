"""Round 11B. Old signals in point-in-time liquidity bands. No forward labels."""
from pathlib import Path
import sys
import json

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'engine/eleven'))
from base11 import Day, Signals, sha, digest, read, put, IN, lag
DEST=ROOT/'results/round11b'
DEST.mkdir(exist_ok=True,parents=True)
BEAR=ROOT/'results/round7/signals.csv.gz'
FROZEN=DEST/'plan.json'
PROTOCOL='c8da765addec3e78aa1387747d2e4ec88fc9dab1'
CODES=('momentum','reversal','funding','relative','trend','bear','residual','legacy','lowvol','breakout','impact')
POOLS=('front','outer','outside','equal36','small','tail','thin')
CONTROLS=('C','E','cash80')
PAIR3={'funding','relative','reversal','bear'}


def factors(m,s):
    p=pd.DataFrame(m.close)
    q=pd.DataFrame(m.quote)
    r=p.pct_change(fill_method=None)
    btc=p.columns[m.symbols=='BTC'].item()
    assert p[btc].notna().iloc[m.start-100:].all()
    beta=r.rolling(45).cov(r[btc]).div(r[btc].rolling(45).var(),axis=0)
    ret=p/p.shift(30)-1
    fee=np.zeros(m.shape)
    np.add.at(fee,(m.pay.day,m.pay.asset),m.pay.rate)
    fee[~m.paid]=np.nan
    flow=-pd.DataFrame(fee).rolling(7).mean().to_numpy().round(12)
    z=(r.abs()*q).rolling(20)
    old=read(BEAR,parse_dates=['date']).set_index('date')
    regime=old.bear.reindex(m.date,fill_value=False)
    assert regime.dtype==bool and not regime.isna().any()
    assert m.date[m.start-10:].isin(old.index).all()
    return dict(momentum=(p.shift(2)/p.shift(32)-1).to_numpy(),reversal=(1-p/p.shift(5)).to_numpy(),
        funding=flow,relative=flow,trend=np.sign((p/p.shift(60)-1).to_numpy()),bear=regime.to_numpy(),
        residual=(ret-beta.mul(ret[btc],axis=0)).to_numpy(),lowvol=-s.vol,
        breakout=(p/p.shift().rolling(55).max()).to_numpy(),impact=-(r.abs()/q).rolling(14).mean().to_numpy(),
        carry1=-fee,mom10=(p/p.shift(10)-1).to_numpy(),recent=p.rolling(20).apply(np.argmax,raw=True).to_numpy()-9.5,
        stability=-(z.std()/z.mean()).to_numpy())


def legacy(v):
    def rank(a):
        order=pd.DataFrame(a).rank(axis=1,method='average').to_numpy()
        return np.nan_to_num((order-.5)*2/np.maximum(np.isfinite(order).sum(1,keepdims=True),1)-1)
    def dec(a):return np.floor(5*(1+rank(a)))-4.5
    component=.5*dec(v['carry1'])-.2*dec(v['mom10'])+.15*v['recent']
    return .4*rank(v['residual'])+.3*rank(component)+.3*rank(v['stability'])


def signals(m,s,score,band):
    eligible=(s.rank>72)&(s.rank<=108) if band=='equal36' else s.tiers[band]
    # Stable liquidity order inside each band, before any factor selection.
    size=eligible.sum(1)
    width=max(12,size.max())
    ids=np.argsort(np.where(eligible,-s.turn,np.inf),axis=1,kind='stable')[:,:width]
    row=np.arange(m.t)[:,None]
    valid=np.arange(width)<size[:,None]
    v={k:np.where(valid,x[row,ids],np.nan) for k,x in score.items() if k!='bear'}
    v['legacy']=np.where(valid,legacy(v),np.nan)
    for code in CODES:
        raw=v['momentum' if code=='bear' else code]
        ok=np.isfinite(raw)
        n=ok.sum(1)
        if code=='trend':
            ix=np.argsort(~ok,axis=1,kind='stable')[:,:10]
            good=n>=10
            qty=np.where(good[:,None],raw[row,ix]*.06,0.)
        elif code=='bear':
            ix=np.argsort(np.where(ok,raw,np.inf),axis=1,kind='stable')[:,:6]
            good=n>=10
            qty=-.06*((raw[row,ix]<0)&good[:,None]&score['bear'][:,None])
        else:
            count={'residual':2,'legacy':3}.get(code,6)
            a=np.argsort(np.where(ok,-raw,np.inf),axis=1,kind='stable')[:,:count]
            b=np.argsort(np.where(ok,raw,np.inf),axis=1,kind='stable')[:,:count]
            top=raw[row,a]
            bottom=raw[row,b]
            full=count==6
            good=n>=(12 if full else 10)
            pick=(top>bottom)&good[:,None]
            if code=='funding':
                pick&=(top>0)&(bottom<0)
            else:
                pick&=top[:,[-1]]>bottom[:,[-1]]
            ix=np.column_stack([a,b])
            if full:qty=np.column_stack([.06*pick,-.06*pick])
            else:
                def risk(i,cap):
                    inverse=1/np.maximum(np.nan_to_num(-v['lowvol'][row,i],nan=1.),.015)
                    return np.minimum(cap,.4*inverse/inverse.sum(axis=1,keepdims=True))*pick
                qty=np.column_stack([risk(a,.22),-risk(b,.14)])
        target=np.zeros(m.shape)
        np.add.at(target,(row,ids[row,ix]),qty)
        assert np.isfinite(target).all() and (abs(target).sum(1)<=.80000001).all()
        assert (eligible[target!=0]).all()
        yield code,target,good,size


def batches(x,k):
    # Include the current batch and the preceding k-1 batches. No future membership filter.
    y=x.copy()
    for i in range(1,k):
        y[i:]+=x[:-i]
    y[abs(y)<1.e-12]=0.
    return y/k


def compact(w):
    # All selected days include warmup. Keep a single slot if the programme stays in cash.
    width=max(1,(w!=0).sum(axis=1).max())
    ids=np.full((len(w),width),-1,dtype='i')
    val=np.zeros_like(ids,dtype='d')
    row,col=np.nonzero(w)
    k=np.arange(len(row))-np.searchsorted(row,row)
    ids[row,k]=col
    val[row,k]=w[row,col]
    assert np.isfinite(val).all() and (np.abs(val).sum(axis=1)<=1.00000001).all()
    return ids,val


def generate(m):
    s=Signals(m)
    features=factors(m,s)
    core=np.zeros(m.shape)
    i,w=m.core['C']
    np.add.at(core,(np.arange(m.t)[:,None],i),w)
    assert (w[i<0]==0).all()
    plans={}
    stats=[]
    front={}
    first=slice(m.start-2,m.t-2)
    def add(code,pool,target,side='B',mix=False):
        name=('_'.join([code,pool,side]))
        if mix:name='mix_'+name
        assert name not in plans
        x=target if side=='B' else np.maximum(target,0) if side=='L' else np.minimum(target,0)
        if mix:x=core*.8+x*.2
        plans[name]=compact(x)
    for pool in POOLS:
        for code,raw,eligible,size in signals(m,s,features,pool):
            span=3 if code in PAIR3 else 7
            y=batches(raw,span)
            stats.append(dict(pool=pool,code=code,eligible=eligible[first].sum(),
                active=(raw[first]!=0).any(1).sum(),median=np.median(size[first]),
                long=np.maximum(y[first],0).sum(1).mean(),short=-np.minimum(y[first],0).sum(1).mean()))
            add(code,pool,y)
            if pool=='front':front[code]=(raw,eligible)
            if pool=='outside':
                old,big=front[code]
                use=(big&eligible)[:,None]
                for label,a in [('samefront',old),('sameoutside',raw)]:
                    add(code,label,batches(a*use,span))
                add(code,pool,y,mix=True)
                if code!='bear':
                    for side in ('L','S'):
                        add(code,pool,y,side)
                        add(code,pool,y,side,True)
    assert len(plans)==150
    return plans,pd.DataFrame(stats)


def inventory(m,plans):
    return dict(protocol=PROTOCOL,calendar=sha(IN/'calendar.npz'),hours=sha(IN/'hours.npz'),
                market=sha(BEAR),plans={k:digest(*p) for k,p in plans.items()})


def prefix(plans,m):
    earlier=Day('2024-12-31')
    part,_=generate(earlier)
    assert np.array_equal(earlier.date,m.date[:earlier.t])
    for name,(i,w) in part.items():
        ids,wt=plans[name]
        assert (ids[:len(i),i.shape[1]:]==-1).all()
        np.testing.assert_array_equal(i,ids[:len(i),:i.shape[1]])
        np.testing.assert_array_equal(w,wt[:len(i),:i.shape[1]])
    print('Truncated through 2024-12-31, all targets identical',len(part))


def main():
    m=Day()
    plans,stats=generate(m)
    prefix(plans,m)
    data=inventory(m,plans)
    if '--freeze' in sys.argv and not FROZEN.exists():
        FROZEN.write_text(json.dumps(data,sort_keys=True,indent=2)+'\n')
        put('pools.csv',stats,DEST)
    assert data==json.loads(FROZEN.read_text())
    pd.testing.assert_frame_equal(stats,read(DEST/'pools.csv'))
    print('Plans frozen',len(plans),'plus',CONTROLS)


if __name__=='__main__':main()
