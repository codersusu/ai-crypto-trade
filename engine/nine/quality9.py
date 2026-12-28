"""Known data conflicts: freeze decisions first, then bound the effect of using a different feed."""
from lab9 import *
from tape9 import hours
from accounts9 import product


def difference(m,a,b):
    def dense(plan):
        v=np.zeros(m.fc.shape)
        i,w=plan
        r,k=np.nonzero(w)
        v[r,i[r,k]-m.s]=w[r,k]
        return v
    return (abs(dense(a)-dense(b))>1.e-10).any(1)


def apply(m,tape,panel):
    t=m.idx.get_indexer(pd.to_datetime(panel.time,unit='ms'))
    j=m.fc.columns.get_indexer(panel.symbol)
    assert t.min()>=0 and j.min()>=0 and not panel.duplicated(['time','symbol']).any()
    assert m.fc.to_numpy()[t,j].min()>0.
    # Do not silently drop previously restored names or replace rows in other segments.
    for field,key in [('fq','quote'),('taker','taker')]:
        u=getattr(m,field)
        w=u.to_numpy(copy=True)
        w[t,j]=panel[key]
        setattr(m,field,pd.DataFrame(w,index=m.idx,columns=m.fc.columns))
    if 'px1' in panel:
        for h in (1,2):
            tape[2*h-2,t,j+m.s]=panel['px'+str(h)]
            tape[2*h-1,t,j+m.s]=np.minimum(panel['v'+str(h-1)],panel['v'+str(h)])
    m.buf[2,:,m.s:]=m.fq.rolling(30,min_periods=15).median().clip(upper=m.fq,axis=None).shift().fillna(0.)


def main():
    m,r,pools,plans=load_locked()
    tape=hours(m)
    original=m.fq,m.taker,m.buf[2].copy(),tape[:4].copy()
    old=csv(ROOT/'inputs/flow.csv.gz',usecols=['symbol','time','quote','taker'])
    new=csv(IN/'new_days.csv.gz',usecols=list(old.columns))
    a=pd.concat([old[old.quote>0.],new],ignore_index=True)
    t=m.idx.get_indexer(pd.to_datetime(a.time,unit='ms'))
    j=m.fc.columns.get_indexer(a.symbol)
    valid=(t>=0)&(j>=0)&np.isfinite(m.fc.to_numpy()[t,j])
    mask=valid&((~np.isclose(m.fq.to_numpy()[t,j],a.quote,rtol=1.e-8,atol=1.e-6))|
             (~np.isclose(m.taker.to_numpy()[t,j],a.taker,rtol=1.e-8,atol=1.e-6)))
    official=a[mask].copy()
    minute=csv(EIGHT/'tape_review.csv.gz')
    minute=minute[minute.filter(regex='gap').gt(.0001).any(axis=1)].copy()
    raw=csv(ROOT/'research/data8/print_checks.csv')
    assert set(zip(minute.symbol,minute.date))==set(zip(raw.symbol,raw.date))
    for f in (minute,raw):
        f['time']=pd.to_datetime(f.date).astype('int64')//10**6
    rows=[]
    for label,feed in [('official_orderflow',official),('r8_minute',minute),('r8_raw',raw)]:
        m.fq,m.taker=original[:2]
        m.buf[2]=original[2]
        tape[:4]=original[3]
        apply(m,tape,feed)
        fresh=Research(m)
        tmp=fresh.choose()
        generated=fresh.plans(tmp)
        affected={name:difference(m,plans[name],generated[name]) for name in ALL}
        for fund in ('base','none'):
            with scenario(m,tape,fund):
                for name,period in product(ALL,['whole','late']):
                    z=indices(m,period)-2
                    s=run(m,generated,name,period,tape=tape,gate=False)
                    assert s['miss']==0
                    key=name.rsplit('_',1)[0]
                    rows.append(dict(name=name,period=period,fund=fund,source=label,affected_inputs=len(feed),
                              pool_changes=(tmp[key][z]!=pools[key][z]).any(1).sum(),
                              target_changes=affected[name][z].sum(),cagr=s['cagr'],dd=s['dd'],ruin=s['ruin']))
        print('alternative source',label,len(feed),'total',len(rows),flush=True)
    ref=csv(OUT/'accounts.csv.gz').query('path=="hourly" and test=="ordinary"')
    keys=['name','period','fund']
    frame=pd.DataFrame(rows).merge(ref[keys+['cagr','dd']],on=keys,validate='many_to_one',suffixes=['','_base'])
    frame['difference']=frame.cagr-frame.cagr_base
    write('feed_checks.csv.gz',frame)


if __name__=='__main__':
    main()
