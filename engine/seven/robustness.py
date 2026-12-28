"""Audit stress tests only. Never refit scores or ranks to the test account's returns."""
from suite import *
from simulate import risk,exact_exit
from functools import lru_cache
@lru_cache(maxsize=3)
def terminal_model(case):
    source=exact_exit((ROOT7/'engine/sim.cpp').read_text())
    old='fee=fut(j)?.05*fabs(dd)*p:0'
    assert source.count(old)==1
    # Delisting, data outage or inability to exit. No advance exit based on future coverage.
    penalty={'standard':'.05','notional':'1.','squeeze':'(q[j]<0?5.:1.)'}[case]
    code=source.replace(old,'fee=fut(j)?'+penalty+'*fabs(dd)*p:0')
    with tempfile.TemporaryDirectory() as temp:
        path=temp+'/engine.so'
        subprocess.run(['g++','-std=c++17','-O3','-fPIC','-shared','-x','c++','-','-o',path],input=code.encode(),check=True)
        s=ct.CDLL(path).sim;s.argtypes=engine.argtypes;s.restype=ct.c_int
    return s
def fail(m,p,case):
    assert m.phase=='base' and np.array_equal(m.buf[5:7],m.buf[7:9])
    ops=terminal_model(case)
    out=[]
    for k in BASIC+('positioning','cash_only','core_14broad','lowvol','funding'):
        i,w=p[k]
        for cap in CAPS:
            for period in SAMPLE:
                a,b=[m.idx.get_loc(t) for t in SPANS[period]]
                day=np.zeros((b-a+1,17))
                count=ops(m.buf.ctypes.data,m.rules.ctypes.data,m.t,m.n,i.ctypes.data,w.ctypes.data,i.shape[1],a,b,a,1,2,
                   cap,1.,.0002,5.,0.,None,None,day.ctypes.data,None,0,0,None,.0001)
                assert count>=0
                z=measure(day,cap)
                if case=='standard':
                    base=simulate(m,p[k],period,cap)
                    for key in z:np.testing.assert_allclose(z[key],base[key],rtol=1.e-10,atol=1.e-7)
                out.append(dict(name=k,cap=cap,period=period,case=case,**z))
    return out
def controls(r):
    a=Allocator(r)
    f=fixed_table()
    return dict(**{k:r.plans[k] for k in ('core','core_broad','flow','flow_broad')},
                focus=combine(r,a.allocate()),fixed=combine(r,f['focus']))
def perturb(m,p,case):
    return scenarios(m,p,BASIC).assign(case=case)
def mask_conflicts(m,what):
    # A missing signal stays out of its rolling window. It does not imply a forced exit.
    plans=[]
    for side,field in [('spot',m.st),('perp',m.taker)]:
        path=OUT7/(side+'_resolution.csv')
        if not path.exists():continue
        d=csv(path,parse_dates=['date'])
        if what=='unresolved':d=d[d.source=='uncertain']
        d=d[d.symbol.isin(field.columns)]
        i=m.idx.get_indexer(d.date)
        j=field.columns.get_indexer(d.symbol)
        if not len(i):continue
        assert np.min(i)>=0
        values=field.to_numpy(copy=True);values[i,j]=np.nan
        frame=pd.DataFrame(values,index=field.index,columns=field.columns)
        plans.append((side,frame))
    return plans
def checks(m,p):
    out=[perturb(m,p,'standard')]
    for proc in ['unresolved','all_challenged']:
        orig=(m.st,m.taker)
        try:
            for side,f in mask_conflicts(m,proc):
                if side=='perp':m.taker=f
                else:m.st=f
            out.append(perturb(m,controls(Research(m)),proc))
        finally:m.st,m.taker=orig
    # Give ordered raw fills priority even when a gap in venue IDs prevented agreement.
    # This stress is not part of the reconciliation rule. Keep the official trade prices.
    reads=[csv(DATA/(k+'.csv.gz')) for k in ('raw_checks','extension')]
    z=pd.concat([d for d in reads if len(d)],ignore_index=True)
    fills=z[(z.kind=='raw')&(z.unordered==0)&z.symbol.isin(m.fc.columns)].drop_duplicates(['symbol','time'])
    old=csv(ROOT7/'inputs/flow.csv.gz',usecols=['symbol','time','taker','quote'])
    old=old[(old.time==1730073600000)&(old.quote>0)&old.symbol.isin(m.fc.columns)]
    assert old.symbol.is_unique and not old.empty
    original=m.fq,m.taker,m.buf[2,:,m.s:].copy()
    for label,z in [('all_ordered_trades',fills),('undo_20241028',old)]:
        i=m.idx.get_indexer(pd.to_datetime(z.time,unit='ms'));j=m.fc.columns.get_indexer(z.symbol)
        ok=(i>=0)&np.isfinite(m.fq.values[i,j])
        i=i[ok];j=j[ok];z=z.loc[ok]
        try:
            assert (z.taker>=0).all() and (z.quote>=z.taker).all()
            def overlay(v,k):
                x=v.values.copy();x[i,j]=z[k]
                return pd.DataFrame(x,index=m.idx,columns=v.columns)
            m.fq=overlay(m.fq,'quote')
            m.taker=overlay(m.taker,'taker')
            liq=m.fq.rolling(30,min_periods=15).median().clip(upper=m.fq,axis=None).shift()
            m.buf[2,:,m.s:]=liq.fillna(0.).to_numpy()
            out.append(perturb(m,controls(Research(m)),label))
        finally:m.fq,m.taker,m.buf[2,:,m.s:]=original
    del original,liq
    # Alternative verified opening and closing trade quotes. Derivatives still mark at the official mark.
    old=m.buf[:2].copy();prior=m.sc,m.fc
    try:
        for side,field in [('spot',prior[0]),('perp',prior[1])]:
            d=csv(CACHE/('prices_'+side+'.csv'))
            d=d[d.symbol.isin(field.columns)]
            if not len(d):continue
            i=m.idx.get_indexer(pd.to_datetime(d.time,unit='ms'));j=field.columns.get_indexer(d.symbol)
            ok=field.notna().values[i,j]&(i>=0)
            i=i[ok];j=j[ok];d=d.loc[ok]
            values=field.to_numpy(copy=True);values[i,j]=d.c
            frame=pd.DataFrame(values,index=m.idx,columns=field.columns)
            if side=='spot':
                m.sc=frame
                m.buf[0,i,j]=d.o;m.buf[1,i,j]=d.c
            else:
                m.fc=frame
                m.buf[0,i,j+m.s]=d.o
        out.append(perturb(m,controls(Research(m)),'alternate_exchange_prices'))
    finally:m.sc,m.fc=prior;m.buf[:2]=old
    del old;gc.collect()
    # Use hour opens instead of venue settlement marks wherever present. A proxy error test only.
    tab=csv(CACHE/'fund.csv',usecols=['symbol','time','restored'])
    with np.load(DATA/'event_hours.npz') as raw:
        v=raw['price'][tab.restored.values==0]
    del tab
    assert len(v)==len(m.fee)
    old=m.settle
    try:
        m.settle=np.where(v>0,v,m.settle)
        m.set_funding()
        out.append(perturb(m,p,'hour_instead_of_direct'))
    finally:m.settle=old;m.set_funding()
    export('data_stress.csv',pd.concat(out,ignore_index=True))
def reference(m):
    # Descriptive comparisons only. Place a single spot order on start day and never reset its units.
    rows=[]
    for tickers in [('BTC',),('ETH',),('BTC','ETH')]:
        ids=m.sc.columns.get_indexer(tickers)
        assert ids.min()>=0
        orders=np.tile(ids,(m.t,1)).astype('i')
        plan=orders,np.full(orders.shape,1./len(ids))
        for cap in CAPS:
            for period in SAMPLE:
                z=m.run(plan,m.t,SPANS[period],cap=cap)
                assert z['fund']==0 and z['trades']==len(ids)
                rows.append(dict(name='+'.join(tickers),period=period,cap=cap,**z))
    export('reference.csv',rows)
def main():
    m,r,a,p=setup()
    reference(m)
    z=[]
    for case in ['standard','notional','squeeze']:z.extend(fail(m,p,case))
    export('terminal.csv',z)
    checks(m,p)
if __name__=='__main__':main()
