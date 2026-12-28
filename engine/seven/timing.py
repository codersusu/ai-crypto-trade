"""Unequal investability and false timing skill: weekly phase, exact cyclic shifts and paired intervals."""
from suite import *
PAIRS=(('focus','fixed'),('focus','core'),('focus','core_broad'),('positioning','focus'),
       ('positioning','fixed_positioning'),('spread','fixed_spread'),('switch','fixed_switch'),
       ('timing_only','fixed_timing_only'),('cash_only','fixed_cash_only'),('focus_flow','fixed_flow'),
       ('core','flow'),('core_broad','core'),('focus','timing_only'))
def sample_block_returns(logrets,size,n,seed):
    """Circular moving blocks with a final partial block, same offsets for every column."""
    length=logrets.shape[0]
    assert length>size and np.isfinite(logrets).all()
    aug=np.concatenate([logrets,logrets[:size]])
    sums=np.cumsum(np.vstack([np.zeros((1,aug.shape[1])),aug]),axis=0)
    rng=np.random.default_rng(seed)
    q,r=divmod(length,size)
    ids=rng.integers(0,length,(n,q))
    chunks=sums[size:size+length]-sums[:length]
    obs=chunks[ids].sum(axis=1)
    if r:
        j=rng.integers(0,length,n)
        obs+=sums[j+r]-sums[j]
    return np.expm1(obs*365./length)
def bootstrap(m,p):
    names=sorted({x for pair in PAIRS for x in pair})
    rows=[]
    for period in SAMPLE:
        for cap in CAPS:
            daily={k:simulate(m,p[k],period,cap,mode='array') for k in names}
            alive=[k for k in names if daily[k][-1,0]>0]
            rr=np.column_stack([np.log1p(growth(daily[k][:,0],cap)) for k in alive])
            for size in (30,90):
                samples=sample_block_returns(rr,size,4000,711920+size)
                for k,ref in PAIRS:
                    if k not in alive or ref not in alive:continue
                    a=measure(daily[k],cap);b=measure(daily[ref],cap)
                    diff=samples[:,alive.index(k)]-samples[:,alive.index(ref)]
                    lo,mid,hi=np.quantile(diff,[.025,.50,.975])
                    rows.append(dict(name=k,reference=ref,cap=cap,period=period,block=size,n=len(diff),delta=a['cagr']-b['cagr'],
                      dd_delta=a['dd']-b['dd'],point=a['cagr'],baseline=b['cagr'],low=lo,median=mid,high=hi,positive=(diff>0.).mean()))
    export('paired.csv',rows)
def shift_test(m,r,a):
    rows=[]
    for period in ('post','late'):
        start,stop=[m.idx.get_loc(t)-2 for t in SPANS[period]]
        days=np.arange(start,stop+1)
        mondays=days-m.idx.dayofweek.to_numpy()[days]
        weeks,index=np.unique(mondays,return_inverse=True)
        for k in ['focus','positioning','switch']:
            b=a.allocate(k).values
            for shift in range(len(weeks)):
                v=b.copy()
                v[days]=np.roll(b[weeks],shift,axis=0)[index]
                if not shift:np.testing.assert_array_equal(v,b)
                plan=combine(r,v)
                for cap in CAPS if k=='focus' else (100,):
                    out=simulate(m,plan,period,cap)
                    rows.append(dict(name=k,period=period,cap=cap,shift=shift,**out))
            print('shift',k,period,len(weeks),flush=True)
    t=pd.DataFrame(rows)
    export('shifts.csv.gz',t)
    stats=[]
    for (name,per,cap),g in t.groupby(['name','period','cap']):
        main=g[g['shift']==0].iloc[0];other=g[g['shift']>0]
        stats.append(dict(name=name,period=per,cap=cap,n=len(other),cagr=main.cagr,dd=main.dd,median=other.cagr.median(),
                    minimum=other.cagr.min(),p05=other.cagr.quantile(.05),p95=other.cagr.quantile(.95),maximum=other.cagr.max(),
                    beats=int((main.cagr>other.cagr).sum()),better_risk_and_return=int(((main.cagr>other.cagr)&(main.dd<other.dd)).sum()),
                    dominated=int(((main.cagr<other.cagr)&(main.dd>other.dd)).sum())))
    export('shift_summary.csv',stats)
def phases(m,r,a):
    out=[]
    for day in range(7):
        p={}
        for rule in DYNAMIC:
            w=a.allocate(rule,day)
            p[rule]=combine(r,w);p['fixed' if rule=='focus' else 'fixed_'+rule]=combine(r,dev_mean(w))
        t=scenarios(m,p,p.keys())
        out.append(t.assign(weekday=day))
    export('weekdays.csv.gz',pd.concat(out,ignore_index=True))
def main():
    m,r,a,p=setup()
    bootstrap(m,p)
    phases(m,r,a)
    shift_test(m,r,a)
if __name__=='__main__':main()
