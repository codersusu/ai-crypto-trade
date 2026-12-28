"""Inputs to the risk decision. Index T contains completed observations through T-1."""
from pools10 import *


def conditions(m,r,tape):
    # All quantities for the single UTC 01 reduction window on past trading days.
    p=m.buf[0,:,m.s:]
    adv=m.buf[2,:,m.s:]
    lots=m.rules[m.s:,1]
    units=np.minimum(.0001*tape[1,:,m.s:],m.rules[m.s:,2])
    units=np.minimum(units,np.divide(.0002*adv,p,out=np.zeros_like(p),where=p>0.))
    size=np.floor(units/lots+1.e-8)*lots*p
    size[(tape[0,:,m.s:]<0.)|(p<=0.)]=np.nan
    median=pd.DataFrame(size).rolling(7,min_periods=7).median().shift().fillna(0.).to_numpy()
    f=np.zeros((3,m.t,m.n),float)
    f[0,:,m.s:]=median
    f[1,1:,m.s:]=r.neg[:-1]
    move=np.divide(m.buf[4,1:,m.s:],m.buf[1,:-1,m.s:],out=np.zeros_like(p[1:]),
                   where=m.buf[1,:-1,m.s:]>0.)-1.
    stress=(move>=.25).astype('d')+(move>=.50)
    bad=(p[1:]<=0.)|(m.buf[1,1:,m.s:]<=0.)|(m.buf[1,:-1,m.s:]<=0.)|~(m.fq.to_numpy()[1:]>0.)
    stress[bad]=2.
    f[2,2:,m.s:]=stress[:-1]
    assert np.isfinite(f).all() and (f[0]>=0).all()
    return f


def correlation(m,raw,lag=2):
    # Recalculate on T-1 history for exactly the proposed short names of D.
    ids,w=raw
    d,k=np.nonzero(w<0)
    n=(w<0.).sum(1)
    assert n.max()<=6
    group=np.full((m.t,6),-1,dtype='i')
    index=np.arange(len(d))-np.repeat(n.cumsum()-n,n)
    group[d,index]=ids[d,k]-m.s
    g=np.arange(22,m.t)
    short=group[g-lag]
    c=m.fc.to_numpy()[g[:,None,None]-np.arange(22,0,-1)[None,None,:],short[:,:,None]]
    with np.errstate(divide='ignore',invalid='ignore'):
        delta=c[:,:,1:]/c[:,:,:-1]-1.
    good=np.isfinite(delta).all(axis=2)&(short>=0)
    x=np.where(good[:,:,None],delta,0.)
    x-=x.mean(axis=2,keepdims=True)
    norm=np.linalg.norm(x,axis=2,keepdims=True)
    unit=np.divide(x,norm,out=np.zeros_like(x),where=norm>1.e-14)
    # sum of pairwise dot products, removing the self terms
    ok=(norm[:,:,0]>1.e-14)&good
    count=ok.sum(1)
    v=((unit.sum(axis=1)**2).sum(1)-count)/np.maximum(1,count*(count-1))
    out=np.zeros(m.t)
    out[g]=np.where(count>=2,v,0.)
    assert np.isfinite(out).all() and abs(out).max()<=1.00001
    return np.ascontiguousarray(out.round(12))


def check_prefix(m,r,g,raw,days,features,tape,date):
    import gc
    u,q,gg,rr,dd=load(verify=False,through=date)
    z=u.t
    jm=m.fc.columns.get_indexer(u.fc.columns)
    jm2=pd.Index(m.symbol).get_indexer(u.symbol)
    assert (jm>=0).all() and (jm2>=0).all()
    np.testing.assert_array_equal(days[:z,jm],dd)
    # Build risk input only from historical execution sessions. The master pack
    # stores all dates so slice by time and historical symbol explicitly.
    old=conditions(u,q,np.ascontiguousarray(tape[:,:z,jm2]))
    np.testing.assert_allclose(old,features[:,:z,jm2],atol=1.e-9,rtol=0.)
    for k in g:
        np.testing.assert_array_equal(np.r_[jm,-1][gg[k]],g[k][:z])
        a,x=rr[k];b,y=raw[k]
        da,ka=np.nonzero(x)
        db,kb=np.nonzero(y[:z])
        np.testing.assert_array_equal(da,db)
        np.testing.assert_array_equal(jm2[a[da,ka]],b[db,kb])
        np.testing.assert_allclose(x[da,ka],y[db,kb],atol=1.e-12,rtol=0.)
        for lag in (2,3):
            np.testing.assert_allclose(correlation(u,rr[k],lag),correlation(m,raw[k],lag)[:z],
                                       atol=1.e-12,rtol=0.)
    gc.collect()
    return dict(cut=date,days=z,contracts=len(jm),pools=len(gg),plans=len(rr))


def members(m,r,g,days):
    z=indices(m,'whole')-2
    table=[];state={}
    core=dense_select(m.n-m.s,g['core'][z])
    for key,ids in g.items():
        valid=dense_select(m.n-m.s,ids[z])
        assert (valid.sum(1)==(ids[z]>=0).sum(1)).all()
        assert not (valid&~(r.eligible[z]&r.old[z])).any()
        x=valid&~core
        joins=valid[1:]&~valid[:-1]
        state[key]=valid
        for period in ('whole','late'):
            start=0 if period=='whole' else np.flatnonzero(m.idx[z+2]>=SPANS['late'][0])[0]
            vals=valid[start:]
            size=vals.sum(1)
            off=x[start:]
            n=vals.sum()
            table.append(dict(pool=key,period=period,mean=size.mean(),low=size.min(),high=size.max(),
                              unique=vals.any(0).sum(),outer=off.sum(),outer_mean=off.sum(1).mean(),
                              marked=(off&r.hot[z[start:]]).sum(),multi=(off&(days[z[start:]]>=2)).sum(),
                              entries=joins[start:].sum(1).mean(),changed=joins[start:].any(1).sum(),
                              mean_turnover=joins[start:].sum()/n))
    put('pools.csv',table)
    assert (state['paired']&core==state['replace']&core).all()
    assert (state['depth'].sum(1)==state['elastic'].sum(1)).all()
    assert (state['paired'].sum(1)==state['replace'].sum(1)).all()
    idx=r.ids[z]
    row,k=np.nonzero(idx>=0)
    d=z[row];j=idx[row,k]
    log=pd.DataFrame(dict(signal=m.idx[d],trade=m.idx[d+2],rank=k+1,symbol=m.fc.columns[j],
                          days=days[d,j],today=(days[d,j]>0),turn=r.turn[d,j]))
    log['today']=(m.sum_event(abs(m.fee)>=.001*elapsed(m)/8.)[d,j]>0)
    for name in g:
        log[name]=state[name][row,j]
    put('selection.csv.gz',log)
    return sum(len(x) for x in state.values())


def verify_state(m,r,tape,features,raw):
    # Direct name-by-name calculation on historical monthly boundaries and 3 other days.
    checks=0
    z=indices(m,'whole')
    check=z[(m.idx[z].day==1)|(m.idx[z].day==17)]
    for pool in raw:
        i,w=raw[pool]
        for lag in (2,3):
            value=correlation(m,raw[pool],lag)
            for t in check:
                ids=i[t-lag,w[t-lag]<0]
                close=m.fc.to_numpy()[t-22:t,ids-m.s]
                r1=close[1:]/close[:-1]-1.
                valid=np.isfinite(r1).all(0)&(np.std(r1,axis=0)>1.e-13)
                expected=0.
                if valid.sum()>1:
                    a=np.corrcoef(r1[:,valid].T)
                    expected=a[np.triu_indices(len(a),k=1)].mean()
                assert np.isclose(value[t],expected,atol=1.e-10,rtol=0.)
                checks+=1
                if pool!='replace' or lag!=2:continue
                for j in ids:
                    series=[]
                    for d in range(t-7,t):
                        if tape[0,d,j]<0. or m.buf[0,d,j]<=0.:break
                        p=m.buf[0,d,j]
                        lot=m.rules[j,1]
                        units=min(m.rules[j,2],.0001*tape[1,d,j],.0002*m.buf[2,d,j]/p)
                        series.append(np.floor(units/lot+1.e-8)*lot*p)
                    actual=sorted(series)[3] if len(series)==7 else 0.
                    assert abs(features[0,t,j]-actual)<1.e-8
    return checks


def lock():
    m,r,g,raw,days=load(verify=False)
    tape=hours(m)
    needs(m,r,tape)
    f=conditions(m,r,tape)
    check=verify_state(m,r,tape,f,raw)
    log=members(m,r,g,days)
    print('independent cases',check,'basket dates',log)
    cuts=[]
    for date in ['2023-12-31','2024-12-31','2025-12-31']:
        cuts.append(check_prefix(m,r,g,raw,days,f,tape,date))
        print(cuts[-1])
    record('lock.json',dict(protocol=PREREG,anchor=ANCHOR,
           members={k:fingerprint(v) for k,v in g.items()},
           raw={k:plan_hash(m,v) for k,v in raw.items()},
           risk=fingerprint(f),cuts=cuts,correlation_checks=check,
           correlation={k+str(lag):fingerprint(correlation(m,raw[k],lag)) for k,lag in product(POOLS,(2,3))},
           cases=ALL,random_salt='r10.20261228',cohorts=49,random_runs=SEEDS))
    print('locked',len(ALL),'cases')


if __name__=='__main__':
    lock()
