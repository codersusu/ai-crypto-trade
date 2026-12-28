"""An informational matching check. This control cannot enter the simulated lineup."""
from pools10 import *


def duration(m,r,g):
    # Hold the exact surviving top-36 and match today's number of entrants whenever
    # ordinary substitutes permit it. Retention uses only yesterday's two lists.
    back=set(); old=set()
    ids=np.full_like(g['replace'],-1)
    for d,ranked in enumerate(r.ids):
        kept=set(ranked[:36]) - {-1}
        selected=[k for k in g['replace'][d] if k>=0]
        real=set(selected)
        outer=[k for k in selected if k not in kept]
        fixed=real&kept
        choices=[j for j in ranked[36:] if j>=0]
        n=len(outer)
        match={}
        if n:
            desired_kept=len(real&old)-len(back&fixed)
            fresh=[j for j in choices if not r.hot[d,j]]
            if len(fresh)>=n:
                choices=fresh
            keepable=sum(j in back for j in choices)
            target=int(np.clip(desired_kept,max(0,n+keepable-len(choices)),min(n,keepable)))
            for k,j in enumerate(outer):
                def loss(x):
                    # Only enforce staying in/out when the quota binds.
                    allowed=(x in back and target>0) or (x not in back and target<n-k)
                    return (not allowed, r.hot[d,x], x in real, abs(np.log(r.turn[d,x]/r.turn[d,j])))
                chosen=min(choices,key=loss)
                choices.remove(chosen)
                target-=int(chosen in back)
                match[j]=chosen
            assert target==0
        new=[match.get(j,j) for j in selected]
        assert len(new)==len(set(new)) and set(new)&kept==fixed
        ids[d,:len(new)]=new
        back=set(new);old=real
    return ids


def shuffle(m,r,g,seed):
    # Condition on the exact number of entrants from every 6-rank liquidity
    # band, preserving which of the top 36 remain. Priorities stay fixed.
    def code(x):
        return int.from_bytes(hashlib.sha256(f'r10.20261228.{seed}.{x}'.encode()).digest()[:8],'big')
    order=np.array([code(x) for x in m.root_codes]+[2**64-1],dtype=np.uint64)
    outer=r.ids[:,36:].reshape(m.t,6,6)
    priorities=order[outer]
    inv=np.argsort(np.argsort(priorities,axis=-1,kind='stable'),axis=-1,kind='stable')
    valid=dense_select(m.n-m.s,g['replace'])
    actual=col(valid,r.ids[:,36:]).reshape(m.t,6,6)&(outer>=0)
    pick=(inv<actual.sum(2,keepdims=True))&(outer>=0)
    assert np.array_equal(pick.sum(2),actual.sum(2))
    real=g['replace']
    outer_mask=np.pad(dense_select(m.n-m.s,outer.reshape(m.t,-1)),((0,0),(0,1)))
    mask=col(outer_mask,real)
    assert np.array_equal(mask.sum(1),pick.sum((1,2)))
    result=real.copy()
    result[mask]=outer[pick]
    return result


def describe(m,r,g,ids):
    z=indices(m,'whole')-2
    valid=dense_select(m.n-m.s,ids[z])
    base=dense_select(m.n-m.s,g['core'][z])
    main=dense_select(m.n-m.s,g['replace'][z])
    extra=valid&~base
    assert np.array_equal(valid&base,main&base)
    assert np.array_equal(valid.sum(1),main.sum(1))
    prev=(valid[1:]&~valid[:-1]).sum(1)
    ref=(main[1:]&~main[:-1]).sum(1)
    senior=pd.DataFrame(valid).rolling(7).sum().to_numpy()==7
    return dict(joins=prev.mean(),equal_days=int((ref==prev).sum()),
                gap=float(abs(prev-ref).mean()),count=int(extra.sum()),mature=int((extra&senior).sum()),
                overlap=int((extra&main).sum()),marked=int((extra&r.hot[z]).sum()),
                log_size=float(np.log(r.turn[z][extra]).mean()))


def verify():
    m,r,g,raw,days=load()
    ids=duration(m,r,g)
    checks={k:describe(m,r,g,v) for k,v in [('replace',g['replace']),('paired',g['paired']),('duration',ids)]}
    for seed in [0,99,198]:
        checks['seed'+str(seed)]=describe(m,r,g,shuffle(m,r,g,seed))
    for k in ('replace','paired','duration'):
        print(k,checks[k])
    record('control_lock.json',dict(basket=fingerprint(ids),weights=plan_hash(m,r.plan('duration',ids)),checks=checks))


if __name__=='__main__':
    verify()
