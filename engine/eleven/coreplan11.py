"""Additional timing control. No P&L or future label is loaded in the signal generator."""
from intraday11 import *
from math import fsum
from collections import defaultdict,deque
import sys
EXTRA_PROTOCOL='2b84cd56c2850d6b105d1eb693c3e7cb4f81d285'
FRESH=['clock24','clock8','clock4','clock1','one_alert']
CORE_NAMES=['C','sooner',*FRESH]
def universe(m):
    p=m.pay
    hot=np.zeros(m.shape,bool)
    large=abs(p.rate)>=.001*p.interval/8
    hot[p.day[large],p.asset[large]]=True
    hot=history(hot,7,'max',1)>0
    groups=[]
    for d,row in enumerate(m.rank72):
        candidates=row[row>=0].tolist()
        group=candidates[:30]+sorted(candidates[30:],key=lambda j:not hot[d,j])[:6]
        groups.append(group)
    return groups

def one_batch(names,imbalance,vol):
    ids=sorted((j for j in names if np.isfinite(imbalance[j])),key=imbalance.__getitem__)
    n=len(ids)
    position={}
    values={}
    if n<10:return position,values
    start=0
    while start<n:
        end=start+1
        while end<n and imbalance[ids[end]]==imbalance[ids[start]]:end+=1
        for j in ids[start:end]:values[j]=(start+end)/n-1.
        start=end
    for side,cap,sub in [(1,.22,ids[-3:]),(-1,.14,ids[:3])]:
        total=fsum(1./vol[j] for j in sub)
        for j in sub:position[j]=side*min(cap,.4/vol[j]/total)
    return position,values

def integrate(window,names):
    weights=defaultdict(float)
    for position,_ in window:
        for j,w in position.items():weights[j]+=w
    longs={j:min(.10,w/7.*(5./6.)) for j,w in weights.items() if w>1.e-12}
    eligible={j:np.round(fsum(rank[j] for _,rank in window)/7.,12) for j in names
                if j not in longs and all(j in rank for _,rank in window)}
    order=sorted(eligible,key=eligible.__getitem__)[:6]
    return longs|{j:-.05 for j in order}

def pulse_match(m,h,ratio,t,w,opening):
    for j,value in w.items():
        if opening.get(j,0.)*value>0.:continue
        row=m.addr[(t-1)//24,j]
        slot=(t-1)%24
        if row<0:continue
        q=h.quote[row,slot]
        if q>=100000. and ratio[row,slot]>=3. and np.sign(value)*(2.*h.buy[row,slot]-q)/q>=.10:
            return True
    return False

def verify_sample(m,h,t,w,candidates,midnight,trigger):
    # Rebuild from contiguous historical slices without the rolling clock, ranking
    # or basket helper. Never read hours at or after t. No outcome-dependent sample.
    positions=defaultdict(float)
    ranks=defaultdict(list)
    for k in range(6,-1,-1):
        a=t-24*k
        d=a//24-1
        top=m.rank72[d]
        select=top[top>=0]
        names=select[:30].tolist()+[j for j in select[30:] if candidates[d,j]][:6]
        names.extend([j for j in select[30:] if not candidates[d,j]][:36-len(names)])
        names=np.array(names,dtype=int)
        times=np.arange(a-336,a)[:,None]
        rows=m.addr[times//24,names]
        def vals(x):
            z=np.where(rows>=0,x[rows,times%24],np.nan)
            return z.reshape(14,24,-1).sum(axis=1)
        q=vals(h.quote)
        flow=np.mean(safe(2.*vals(h.buy)-q,q),axis=0)
        order=np.argsort(flow,kind='stable')
        order=order[np.isfinite(flow[order])]
        recent=m.close[d-21:d+1,names]
        sigma=np.maximum(.015,np.std(recent[1:]/recent[:-1]-1.,axis=0,ddof=1))
        if len(order)<10:continue
        for i in order:
            value=((flow<flow[i]).sum()-(flow>flow[i]).sum())/len(order)
            ranks[names[i]].append(value)
        for a1,b1,c1 in [(order[:3],-1,.14),(order[-3:],1,.22)]:
            weights=.4*(1./sigma[a1])/(1./sigma[a1]).sum()
            for u,raw in zip(a1,weights):positions[names[u]]+=b1*min(c1,raw)
    pos={j:min(.1,amt*5./42.) for j,amt in positions.items() if amt>1.e-12}
    pool=[j for j in names if len(ranks[j])==7 and j not in pos]
    pool.sort(key=lambda j:round(sum(ranks[j])/7.,12))
    pos.update({j:-.05 for j in pool[:6]})
    assert w.keys()==pos.keys(),(t,w,pos)
    assert max([abs(w[j]-pos[j]) for j in pos]+[0.])<1.e-9
    test=False
    for j in pos:
        if pos[j]*midnight.get(j,0.)>0:continue
        a=np.arange(t-169,t)
        ix=m.addr[a//24,j]
        if ix.min()<0:continue
        qty=h.quote[ix,a%24]
        base=np.median(qty[:-1])
        if qty[-1]>=1.e5 and base>0 and qty[-1]>=3*base:
            impulse=(2*h.buy[ix[-1],a[-1]%24]-qty[-1])/qty[-1]
            test|=bool(np.sign(pos[j])*impulse>=.10)
    assert test==trigger,(t,test,trigger)

def schedules_core(m,s,h):
    flow,ratio,median=history14(m,h)
    groups=universe(m)
    base=m.start*24
    size=m.t*24-base
    ids=np.full((size,27),-1,dtype='i')
    weights=np.zeros_like(ids,dtype='d')
    alerted=np.zeros(size,dtype=bool)
    missing=0;worst=0.;verified=0
    vol=np.maximum(.015,s.vol)
    ex,wc=m.core['C']
    p=m.pay
    flag=np.zeros(m.shape,bool)
    big=abs(p.rate)>=.001*p.interval/8
    for k in range(7):
        a=big&(p.day+k<m.t)
        flag[p.day[a]+k,p.asset[a]]=True
    rng=np.random.default_rng(SEED)
    sample=set(rng.choice(np.flatnonzero(np.arange(size)%24!=0),size=384,replace=False).tolist())
    for hour in range(24):
        window=deque(maxlen=7)
        for d in range(m.start-6,m.t):
            t=24*d+hour;idx=t-base
            names=groups[d-1]
            if hour:
                reference=m.addr[d,names]
                score={j:flow[row,hour-1] if row>=0 else np.nan for j,row in zip(names,reference)}
                missing+=sum(not np.isfinite(v) for v in score.values())
            else:score=s.flow[d-1]
            window.append(one_batch(names,score,vol[d-1]))
            if d<m.start:continue
            target=integrate(window,names)
            if not hour:
                original={int(j):v for j,v in zip(ex[d-1],wc[d-1]) if j>=0}
                assert original.keys()==target.keys(),(m.date[d],original,target)
                worst=max(worst,max([abs(v-target[j]) for j,v in original.items()]+[0.]))
                assert worst<1.e-9
                target=original
            else:
                midnight={j:v for j,v in zip(ids[idx-hour],weights[idx-hour]) if j>=0}
                alerted[idx]=pulse_match(m,h,ratio,t,target,midnight)
                if idx in sample:
                    verify_sample(m,h,t,target,flag,midnight,alerted[idx])
                    verified+=1
            assert len(target)<=27
            ids[idx,:len(target)]=list(target)
            weights[idx,:len(target)]=list(target.values())
    assert verified==384
    arr=alerted.reshape(-1,24)
    chosen=np.zeros_like(arr)
    which=np.flatnonzero(arr.any(1))
    chosen[which,arr[which].argmax(1)]=True
    chosen[:,0]=True
    plan={}
    log=dict(controls=CORE_NAMES,protocol=EXTRA_PROTOCOL,discrepancy=float(worst),daily=m.t-m.start,
             checks=verified,missing=missing,pulses=int(arr.sum()),extra_days=len(which),schedules={})
    assert (np.abs(weights[weights<0])<=.050000001).all() and weights.max()<=.10
    for k in FRESH:
        index=np.arange(size)
        mask=(chosen.ravel() if k=='one_alert' else index%int(k[5:])==0)
        t=index[mask]+base
        seq=np.full(m.t*24,-1,dtype='i')
        seq[t]=np.arange(len(t))
        plan[k]=(ids[mask],weights[mask],seq,False,False)
        log['schedules'][k]=dict(count=len(t),root=digest(*plan[k][:3]))
    return plan,log

def save():
    m=Day()
    plans,log=schedules_core(m,Signals(m),Hours(m))
    payload={k+'_'+str(i):arr for k,v in plans.items() for i,arr in enumerate(v[:3])}
    np.savez_compressed(CACHE/'core_schedules.npz',**payload)
    if '--lock' in sys.argv:record('core_lock.json',log)
    else:assert log==json.loads((OUT/'core_lock.json').read_text())
    print(log)
def load():
    log=json.loads((OUT/'core_lock.json').read_text())
    assert log['protocol']==EXTRA_PROTOCOL
    plans={}
    with np.load(CACHE/'core_schedules.npz') as data:
        for key in FRESH:
            plan=tuple(data[key+'_'+str(i)] for i in range(3))
            assert digest(*plan)==log['schedules'][key]['root']
            plans[key]=plan+(False,False)
    return plans
if __name__=='__main__':save()
