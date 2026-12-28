"""Freeze and independently check opportunity sets before computing P&L."""
from lab9 import *
import gc

SEEDS=199
RANDOM=901723


def r8_check(m,plans):
    ref=Book()
    i,v=Lab(ref).make(methods=['day'],scopes=['all'],legacy=True)[0]['day_all_old']
    j,w=plans['r8_open']
    assert np.array_equal(v,w)
    assert np.array_equal(np.where(j>=0,np.array(m.symbol)[j],''),
                          np.where(i>=0,np.array(ref.symbol)[i],''))
    return int(np.count_nonzero(v))


def cut(m,r,pools,plans,late,date):
    """Truncate the source records, preserve the ordering of historical names only."""
    a=Market(through=date)
    z=Research(a)
    q=z.choose()
    targets=z.plans(q)
    slower=delayed(z,targets)
    remap=m.fc.columns.get_indexer(a.fc.columns)
    assert remap.min()>=0 and np.all(np.diff(remap)>=1)
    n=a.t
    missing=~m.fc.columns.isin(a.fc.columns)
    assert m.fc.iloc[:n,missing].isna().all().all()
    for k in ('pos','neg','old','eligible','turn','fast','flow','prior','returns','vol'):
        before=getattr(z,k)
        full=getattr(r,k)[:n,remap]
        if before.dtype==bool:
            assert np.array_equal(before,full)
        else:
            np.testing.assert_allclose(before,full,atol=1.e-12,rtol=0.)
    for k,u in q.items():
        assert np.array_equal(np.r_[remap,-1][u],pools[k][:n]),(date,k)
    def test(two,expected,offset):
        for k,(i,v) in two.items():
            stop=n-offset if k.endswith(('_guard','_veto')) else n
            ii=np.where(i>=0,remap[(i-a.s).clip(min=0)]+m.s,-1)
            assert plan_hash(m,(ii,v),stop)==plan_hash(m,expected[k],stop),(date,k)
    test(targets,plans,1)
    test(slower,late,2)
    assert np.all(a.dates<a.t)
    print(date,'names',len(remap),'pools',len(q),'targets',len(targets)*2,flush=True)
    return dict(cut=date,days=n,names=len(remap),fees=len(a.dates),pool_checks=len(q),
                raw_targets=n,protected_targets=n-1,delayed_protected=n-2,plans=len(targets)*2)


def independent(m,r,pools):
    """Direct calendar reconstruction on sample days, event scan independent of rolling sums."""
    times=m.dates.astype('i8')*24+m.hours
    order=np.lexsort((times,m.contracts))
    j=m.contracts[order]
    t=times[order]
    dt=np.where(np.diff(j,prepend=-1)!=0,1,np.minimum(8,np.diff(t,prepend=-1)))
    np.testing.assert_array_equal(dt,elapsed(m)[order])
    assert np.all(dt>=1)
    for sign,original in [(1,r.pos),(-1,r.neg)]:
        selected=m.fee[order]*sign>=HOT*dt/8.
        state=np.zeros((m.t+6,m.n-m.s),bool)
        for k in range(7):
            state[t[selected]//24+k,j[selected]]=True
        assert np.array_equal(original,state[:m.t])
    flow=(m.taker.to_numpy()*2-m.fq.to_numpy())/m.fq.to_numpy()
    days=np.unique(np.r_[indices(m,'whole')[::17]-2,m.idx.get_indexer(['2020-12-30','2024-12-30','2026-12-24'])])
    for d in days:
        q=m.fq.to_numpy()
        c=m.fc.to_numpy()
        vol=np.median(q[d-29:d+1],axis=0)
        allowed=np.isfinite(c[d-89:d+1]).all(0)&(vol>=5e6)&(q[d]>=1.25e6)
        allowed&=np.isfinite(m.fr.to_numpy()[d-6:d+1]).all(0)
        avg=flow[d-13:d+1].mean(axis=0)
        allowed&=np.isfinite(avg)
        expected=sorted(np.flatnonzero(allowed),key=lambda j:-vol[j])[:72]
        assert expected==[v for v in pools['wide72'][d] if v>=0]
        np.testing.assert_allclose(r.flow[d,expected],avg[expected],atol=1.e-13,rtol=0.)
        extra=[v for v in expected[36:] if r.pos[d,v] or r.neg[d,v]][:6]
        assert expected[:36]+extra==[v for v in pools['hot'][d] if v>=0]
        assert expected[:36+len(extra)]==[v for v in pools['matched'][d] if v>=0]
        seen=r.returns[d-364:d+1]
        have=np.isfinite(seen).sum(0)>=90
        np.testing.assert_array_equal(have,np.isfinite(r.prior[d]))
        np.testing.assert_allclose(r.prior[d,have],np.nanmean(seen[:,have],axis=0),atol=1.e-12,rtol=0.)
    return len(days)


def controls(m,r,pools,plans):
    z=indices(m,'whole')-2
    table=[]
    for k,ids in pools.items():
        ok=dense_select(m.n-m.s,ids)
        assert np.array_equal(ok.sum(1),(ids>=0).sum(1))
        assert not np.any(ok&~r.eligible)
        if k!='young':
            assert not np.any(ok&~r.old)
        if k in ('core','matched','hot','history','both','negative','positive','young'):
            assert np.array_equal(ids[:,:36],pools['core'])
        before=plans[k+'_open'][1]
        i,w=plans[k+'_guard']
        assert np.all(np.abs(w)<=np.abs(before)+1.e-12)
        assert np.max(w)<=.10000001 and np.min(w)>=-.05000001
        veto=col(r.neg[1:],(i[:-1]-m.s).clip(min=0))
        assert not np.any((w[:-1]<0)&veto)
        assert np.array_equal(w[:-1]<0,(before[:-1]<0)&~veto)
        for label,days in [('whole',z),('late',indices(m,'late')-2)]:
            active=ok[days]
            valid=active if k not in ('r8','restored','all_size') else active&r.sizes[days]
            core=dense_select(m.n-m.s,pools['core'][days])
            added=valid&~core
            cur=valid.sum(1)
            table.append(dict(pool=k,period=label,days=len(active),mean=cur.mean(),smallest=cur.min(),
                  unique=int(valid.any(0).sum()),avg_new=(valid[1:]&~valid[:-1]).sum(1).mean(),
                  extra=added.sum(),extra_names=int(added.any(0).sum()),avg_extra=added.sum(1).mean(),
                  high=(valid&r.hot[days]).sum(),extra_positive=(added&r.pos[days]).sum(),
                  extra_negative=(added&r.neg[days]).sum(),extra_both=(added&r.pos[days]&r.neg[days]).sum(),
                  legacy=valid[:,m.old].sum(),supplements=valid[:,m.extra_start:].sum(),
                  shorts=(before[days]<0.).sum(),removed=((before[days]<0.)&(w[days]==0.)).sum(),
                  gross_open=abs(before[days]).sum(1).mean(),gross_guard=abs(w[days]).sum(1).mean()))
    write('pool_info.csv',table)
    # Reconstruct the entire main selection from an independently legible table.
    names=r.ids[z]
    row,slot=np.nonzero(names>=0)
    d=z[row];j=names[row,slot]
    info=pd.DataFrame(dict(signal=m.idx[d],execution=m.idx[d+2],rank=slot+1,symbol=m.fc.columns[j],
                 median30=r.turn[d,j],flow14=r.flow[d,j],positive=r.pos[d,j],negative=r.neg[d,j],
                 prior=r.prior[d,j]))
    for k in ('hot','matched','positive','negative','history','both','replace'):
        info['in_'+k]=dense_select(m.n-m.s,pools[k])[d,j]
    assert (info.groupby('signal').in_hot.sum()==info.groupby('signal').in_matched.sum()).all()
    write('admissions.csv.gz',info)


def main():
    m=Market()
    r=Research(m)
    pools=r.choose()
    plans=r.plans(pools)
    late=delayed(r,plans)
    assert set(plans)==set(ALL) and set(pools)==set(POOL+BRIDGE)
    print('full',m.fc.shape,len(m.fee),len(plans),flush=True)
    n=r8_check(m,plans)
    direct=independent(m,r,pools)
    controls(m,r,pools,plans)
    print('R8 targets checked',n,'sampled dates',direct,flush=True)
    cuts=[]
    for date in ['2023-12-31','2024-12-31','2025-12-31']:
        gc.collect()
        cuts.append(cut(m,r,pools,plans,late,date))
    record('lock.json',dict(preregistration=PREREG,days=m.t,contracts=m.n-m.s,
           with_history=int(m.fc.notna().any().sum()),contract_days=int(m.fc.notna().sum().sum()),
           funding_events=len(m.fee),reference_units=n,manual_days=direct,cut_checks=cuts,
           placebo=dict(seed=RANDOM,draws=SEEDS,description='One persistent random priority per contract root, retain daily count and guard.'),
           target={k:plan_hash(m,v) for k,v in plans.items()},
           delay={k:plan_hash(m,v) for k,v in late.items()},
           pools={k:fingerprint(v) for k,v in pools.items()}))


if __name__=='__main__':
    main()
