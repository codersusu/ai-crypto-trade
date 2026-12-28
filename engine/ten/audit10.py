"""Second, fill-based construction of cash, actual used capital and hourly bounds."""
from itertools import groupby
from trials10 import *
from coverage10 import marks
from ledger8 import prepare,audit
from margin8 import margin
from attribution8 import decompose
from audit9 import calculate_roots

KEEP=tuple(dict.fromkeys(MON+('sticky_open','sticky_switch','elastic_open','elastic_switch','replace_flat')))


def independent(l,v,fund,test):
    conf=TESTS[test].copy()
    calendar=l.schedule[conf.get('halt',0)]
    index=l.m.idx.get_indexer(v.y.index)
    np.testing.assert_array_equal(calendar[index],v.state.outage)
    closed=calendar==1
    # In a trading halt, the only allowed booking is terminal settlement.
    # A missing signal may close existing positions but cannot increase one.
    if conf.get('halt'):
        trades=v.trades
        modes=calendar[l.m.idx.get_indexer(trades.time)]
        assert (trades.session.to_numpy()[modes==1]==0.).all()
        assert (trades.session.to_numpy()[modes==2]<=1.).all()
        assert (v.y.target[calendar[index]!=0]==0.).all()
    return audit(l.m,v.plan,CAP,v.y,v.trades,l.tape,fund,gate=False,halt_days=closed,**conf)


def process(group):
    risk=[];execs=[];paths=[];attrib=[];levels=[];legs=[];annual=[]
    for fund,test,name,period in group:
        tag=dict(name=name,fund=fund,test=test,period=period)
        v=l.run(name,period,mode='full',**TESTS[test])
        old=ref.loc[(fund,test,name,period)]
        fields=['final','cagr','dd','net_funding','cost','trades','miss','ruin','forced']
        compare([v.stats[k] for k in fields],old[fields].astype(float),'same account',1.e-7)
        assert not v.stats['ruin'] and not v.stats['miss']
        h=independent(l,v,fund,test)
        execs.append(dict(**tag,**h.info))
        if test=='thin' and name=='elastic_open' and period=='whole':
            asr=v.trades[v.trades.symbol=='p.ASR'].copy()
            put('extended_exit.csv',asr)
            print('ASR terminal',asr.iloc[-1].time,asr.iloc[-1].position)
            assert asr.iloc[-1].position==0.
        keep=test=='ordinary' and fund=='base' and name in KEEP and (period in STARTS or name in AB)
        res,f=margin(m,h,CAP,v.y,prices,capture=keep)
        assert not res['uncovered']
        risk.append(dict(**tag,**res))
        if keep:paths.append(f.assign(**tag))
        if test!='ordinary':continue
        info,_,band,_,_=decompose(m,v.y,h,tag)
        coins,summary,yr=calculate_roots(m,h,v.y)
        attrib.append(dict(**info,**summary))
        levels.extend(band)
        if fund=='base':
            legs.append(coins.assign(**tag))
            if period in ('whole','forward'):
                annual.extend(dict(**a,**tag) for a in yr)
    return risk,execs,paths,attrib,levels,legs,annual


def main():
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp
    global l,m,prices,ref
    l=lab10()
    m=l.m
    setup(l)
    prepare(m)
    prices=marks(m)
    ref=csv(OUT/'accounts.csv.gz').set_index(['fund','test','name','period'])
    collected=[[] for _ in range(7)]
    jobs=max(1,int(os.environ.get('LAB_JOBS','2')))
    for fund,group in groupby(series(),key=lambda z:z[0]):
        work=[args for args in group if audit_case(*args)]
        with scenario(m,l.tape,fund):
            with ProcessPoolExecutor(jobs,mp_context=mp.get_context('fork')) as workers:
                batches=[work[i:i+10] for i in range(0,len(work),10)]
                for i,chunk in enumerate(workers.map(process,batches)):
                    for out,rows in zip(collected,chunk):
                        out.extend(rows)
                    if i%10==0:print('checked',fund,len(collected[0]))
    risk,execs,paths,attrib,levels,legs,annual=collected
    z=pd.DataFrame(risk)
    assert not z.duplicated(['name','test','fund','period']).any()
    assert len(z)==sum(audit_case(*args) for args in series())
    put('risk.csv.gz',z)
    put('execution.csv.gz',execs)
    put('margin_paths.csv.gz',pd.concat(paths,ignore_index=True))
    put('attribution.csv.gz',attrib)
    put('by_asset.csv.gz',pd.concat(legs,ignore_index=True))
    put('by_year.csv',annual)
    put('fee_bands.csv.gz',levels)
    print('ledger checks',len(execs),'hourly bounds',z.bound_cells.sum(),'uncovered',z.uncovered.sum())


if __name__=='__main__':main()
