"""Second, calendar-day implementation of membership, orders and strength.
Uses rolling slices of the original daily arrays, not the saved pool, beta or ranks.
No performance fields or hourly data are read here.
"""
from collections import deque,defaultdict
from math import fsum
from plan12 import *


def batch(names,flow,vol):
    ids=sorted((j for j in names if np.isfinite(flow[j])),key=lambda j:flow[j])
    n=len(ids)
    # A thin day still contributes ranks. New tranches start at ten names.
    z=np.array([flow[j] for j in ids])
    rank={j:(int((z<flow[j]).sum())+int((z<=flow[j]).sum()))/n-1 for j in ids}
    pos=tranche(ids[-3:],ids[:3],vol) if n>=10 else {}
    return pos,rank


def tranche(top,bottom,vol):
    order={}
    for side,cap,ids in [(1,.22,top),(-1,.14,bottom)]:
        w={i:1./max(.015,vol[i]) for i in ids}
        den=fsum(w.values())
        for j,r in w.items():order[j]=side*min(cap,.4*r/den)
    return order


def combine(q):
    w=defaultdict(float)
    for row in q:
        for j,t in row.items():w[j]+=t
    return {j:a/7 for j,a in w.items() if abs(a)>1.e-12}


def core(q,names):
    picked=combine(x[0] for x in q)
    out={j:min(.10,w*5./6) for j,w in picked.items() if w>0}
    if len(names)<10:return out
    ranks={j:float(np.round(fsum(x[1][j] for x in q)/7,12))
        for j in names if j not in out and all(j in x[1] for x in q)}
    return {**out,**{j:-.05 for j in sorted(ranks,key=ranks.get)[:6]}}


def score(w,z):
    def one(sign):
        side=[j for j,v in w.items() if sign*v>0.]
        if not side:return np.nan
        return fsum(w[j]*z[j] for j in side)/fsum(w[j] for j in side)
    return one(1)-one(-1)


def run():
    m=Day()
    schedules,obs=load(m)
    btc=np.flatnonzero(m.symbols=='BTC').item()
    states={b:deque(maxlen=7) for b in ('C','E','F')}
    past={b:deque(maxlen=365) for b in ('C','E','F','vol')}
    last=set()
    hot=np.zeros(m.shape,bool)
    f=m.pay
    # Quote a rate per eight hours before applying the absolute threshold.
    ok=(abs(f.rate)>=.001*f.interval/8.)
    hot[f.day[ok],f.asset[ok]]=True
    errors=defaultdict(float)
    checks=defaultdict(int)
    for d in range(90,m.t-2):
        aday=d+2
        # Rebuild the pool from the inputs observable on d.
        daily=m.quote[d]
        valid=(m.valid[d-89:d+1].all(0)&m.paid[d-6:d+1].all(0)&(daily>=1250000))
        q=m.quote[d-13:d+1]
        buyer=m.taker[d-13:d+1]
        flow=((2.*buyer-q)/q).mean(axis=0)
        valid&=np.isfinite(flow)&(buyer>=0.).all(0)&(buyer<=q).all(0)
        ids=np.flatnonzero(valid)
        liquid=np.median(m.quote[d-29:d+1,ids],axis=0)
        ranked=ids[np.argsort(-liquid,kind='stable')[:int((liquid>=5.e6).sum())]].tolist()
        np.testing.assert_array_equal(ranked[:72],m.rank72[d,m.rank72[d]>=0])
        pr=m.close[d-45:d+1]
        dailyret=pr[1:]/pr[:-1]-1.
        vol=np.std(dailyret[-21:],axis=0,ddof=1)
        # Centred OLS slope. Use only those 45 observations with no gaps.
        x=dailyret[:,btc]-np.mean(dailyret[:,btc])
        beta=(x[:,None]*dailyret).sum(0)/(x@x) if x@x>0 else np.full(m.n,np.nan)
        move=pr[-1]/pr[-31]-1.
        residual=move-beta*move[btc]
        previous=hot[d-6:d+1].any(0)
        targets={}
        for b in ('C','E'):
            tail=sorted(ranked[30:72],key=lambda j:(not previous[j],b=='E' and j not in last))
            names=ranked[:30]+tail[:6]
            states[b].append(batch(names,flow,vol))
            targets[b]=core(states[b],names)
            if b=='E':last=set(names)
        outside=[j for j in ranked[72:] if np.isfinite(residual[j])]
        top=sorted(outside,key=lambda j:-residual[j])[:2]
        bottom=sorted(outside,key=lambda j:residual[j])[:2]
        good=len(outside)>=10 and residual[top[-1]]>residual[bottom[-1]]
        states['F'].append(tranche(top,bottom,vol) if good else {})
        targets['F']=combine(states['F'])
        targets['L']={j:v for j,v in targets['F'].items() if v>0}
        for b in ('F','L'):
            u=targets['C'];v=targets[b]
            targets['C'+b]={j:.8*u.get(j,0.)+.2*v.get(j,0.) for j in set(u)|set(v)}
        for b,w in targets.items():
            if d<m.start-2-365:continue
            i,v=schedules[b+'_base']
            fact={j:t for j,t in zip(i[aday],v[aday]) if j>=0}
            if w.keys()!=fact.keys():
                raise AssertionError((str(m.date[d]),b,len(w),len(fact),str(set(w)^set(fact))[:130]))
            errors[b]=max([errors[b]]+[abs(w[j]-fact[j]) for j in w])
            assert errors[b]<2.e-10,(b,d,errors[b])
            checks[b]+=1
        for b,buf in past.items():
            val=vol[btc] if b=='vol' else score(targets[b],residual if b=='F' else flow)
            if aday>=m.start:
                vals=[t for t in buf if np.isfinite(t)]
                ref=np.median(vals) if len(vals)>=90 else np.nan
                np.testing.assert_allclose([val,ref],[obs[b].iloc[d],obs[b+'_prior'].iloc[d]],atol=2.e-10,rtol=0.)
                toggle=val<ref if b=='vol' else val>ref and val>0.
                key='calm' if b=='vol' else b+'_strong'
                assert toggle==obs[key].iloc[d],(key,d)
                checks[key]+=1
            buf.append(val)
    assert min(checks.values())==2186 and len(checks)==10
    # A historical audit trail only. Outcomes follow the order date in a separate
    # column. The plan generator never imports this file or reads the saved tape.
    tape=obs.iloc[m.start-2:m.t-2].reset_index(names='decision_day')
    tape.insert(0,'day',np.arange(m.start,m.t))
    tape.insert(1,'execution_day',m.date[m.start:])
    for k in ('C_base','C_guard','E_base','E_guard','E_long150','F_base','L_base','CF_guard','CL_guard'):
        wt=schedules[k][1][m.start:]
        tape[k+'_long_target']=np.maximum(wt,0.).sum(1)
        tape[k+'_short_target']=-np.minimum(wt,0.).sum(1)
    tape['btc_return_observed_after_trading']=m.close[m.start:,btc]/m.close[m.start-1:-1,btc]-1.
    put('switches.csv.gz',tape,DEST)
    print('Independent rebuild',dict(checks),'maximum target error',max(errors.values()))


if __name__=='__main__':run()
