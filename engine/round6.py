"""Small-account short diversification. No capital-dependent selection and no learned state."""
from manager import *
from dataclasses import replace
MAIN=('flow_cap','flow_spread','mix_cap','mix_spread')
REFERENCES=('flow_ref','mix_ref','mix10_ref')
def trim(m,plan):
    i,w=plan
    collateral=1-np.where(i<m.s,w,0).sum(axis=1)
    return i,np.ascontiguousarray(np.maximum(w,-.06*collateral[:,None]))
def normalize(m,d):
    gates,allow,values=d
    q=m.fq.shift(14).rolling(90).sum()
    prior=pd.DataFrame(values['f90'],index=m.idx).shift(14).values
    adj=values['f14']-np.where(q.values>0,prior,np.nan)
    return gates,allow,{**values,'f14':adj}
def weak_order(m,u):
    flow=u.d['f14']
    ok=u.ok&np.isfinite(flow)
    z=rank(np.where(ok,flow,np.nan))
    full=np.full(m.fc.shape,np.nan)
    np.put_along_axis(full,u.ids,z,axis=1)
    prior=col(pd.DataFrame(full).rolling(7).mean().values,u.ids)
    eligible=ok&np.isfinite(prior)&(ok.sum(axis=1)>=10)[:,None]
    return np.where(eligible,prior,np.nan)
def weak_targets(m,u,score,positive,k,buffer):
    idx,wt=positive
    # The same code can occupy a different liquidity rank each day.
    ban=np.zeros((m.t,m.n+1),dtype=bool)
    np.put_along_axis(ban,idx,wt>1.e-10,axis=1)
    ids=u.ids+m.s
    masked=np.where(col(ban,ids),np.nan,score)
    order=np.argsort(masked,axis=1,kind='stable')
    weak=col(ids,order)
    weak[~np.isfinite(col(masked,order))]=-1
    if not buffer:
        return np.where(np.arange(6)<k[:,None],weak[:,:6],-1)
    result=np.full((m.t,6),-1,dtype='i')
    kept=[]
    for day,n in enumerate(k.tolist()):
        queue=weak[day,:2*n].tolist()
        if -1 in queue:queue=queue[:queue.index(-1)]
        keep=[x for x in queue if x in kept][:n]
        if len(keep)<n:
            keep.extend([x for x in queue if x not in keep][:n-len(keep)])
        result[day,:len(keep)]=keep
        kept=keep
    return result
def book(m,u,score,leg,spot,ls_fraction,spot_fraction,buffer=True,shorts=True):
    ids,wt=leg
    si,sw=spot
    positive=np.maximum(wt,0.)
    sw=sw*spot_fraction[:,None]
    if not shorts:
        return net((np.column_stack([ids,si]),np.column_stack([positive*ls_fraction[:,None],sw])),1,m.n)
    num=np.where(ls_fraction>.60,6,4)
    selected=weak_targets(m,u,score,(ids,positive),num,buffer)
    amount=np.minimum(.36*ls_fraction/num,.06*(1-sw.sum(axis=1)))
    i=np.column_stack([ids,selected,si])
    w=np.column_stack([positive*ls_fraction[:,None],-amount[:,None]*(selected>=0),sw])
    ii,v=net((i,w),1,m.n)
    assert (abs(v).sum(axis=1)<=1.0000001).all()
    assert ((-v).max(axis=1)<=.06*(1-sw.sum(axis=1))+1.e-8).all()
    return ii,v
def target_plans(m,d,sp,market,subset=None,extended=True):
    u=Universe(m,d,'top36',subset)
    gate=market.btc100.values&(market.breadth.values>=.50)
    spot=np.where(gate,.4,0.)
    split=1.-spot
    panic=(market.vol>.05).values|market.crash.values
    score=weak_order(m,u)
    ones=np.ones(m.t)
    plans={}
    for family,p in [('flow',Plan()),('mix',Plan(long='spotMix')),('mix10',Plan(long='spotMix',limit=.10))]:
        leg=u.plan(p)
        ref=net((np.column_stack([leg[0],sp[0][0]]),np.column_stack([leg[1]*split[:,None],sp[0][1]*spot[:,None]])),1,m.n)
        plans[family+'_ref']=ref
        if family=='mix10':continue
        plans[family+'_cap']=trim(m,ref)
        base=book(m,u,score,leg,sp[0],split,spot)
        plans[family+'_spread']=base
        if extended:
            plans[family+'_fast']=book(m,u,score,leg,sp[0],split,spot,buffer=False)
            plans[family+'_fixed']=book(m,u,score,leg,sp[0],ones*.60,ones*.40)
            plans[family+'_alone']=book(m,u,score,leg,sp[0],ones,ones*0.)
            plans[family+'_cash']=(base[0],np.ascontiguousarray(base[1]*np.where(panic,.5,1.)[:,None]))
            plans[family+'_long']=book(m,u,score,leg,sp[0],split,spot,shorts=False)
    if extended:
        b=Universe(m,normalize(m,d),'top36',subset)
        plans['surprise']=book(m,b,weak_order(m,b),b.plan(Plan()),sp[0],split,spot)
    return plans
def hourly_plans(m,d,sp,market):
    v=target_plans(m,d,sp,market,extended=False)
    return {k:v[k] for k in MAIN}
