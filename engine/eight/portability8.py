"""Re-rank each pool from scratch. Draws overlap and are not independent replications."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import copy
import json
import multiprocessing as mp
import gc

from flow8 import np, pd, ROOT, PRIMARY, BASE, MAIN, SPANS, CACHE, FOUR, Book, Lab, csv, write
from execution8 import scenario, run, kernel
from extra8 import wide_sessions
from accounts8 import ALL, JOINT
from restarts8 import starts

MEMBERS = json.loads((ROOT/'inputs/members.json').read_text())
NOMINEES = tuple(k for k in ALL if k!='core7')
TRACK = (BASE,'clock_all_full','day_all_full','clock_quiet_full',PRIMARY,
         'volume_all_old','clock_all_old','day_all_old','day_quiet_old')
SCENARIOS = (('raw',False,'base'),('price',False,'none'),('combined',True,'cap'),('drop_price',True,'none'))


def snapshot(v, cap=1000):
    nav = v[:,0]
    prev = np.maximum(1.e-9, np.r_[cap,nav[:-1]])
    peak = np.maximum.accumulate(np.r_[cap,nav])[1:]
    return dict(cagr=(nav[-1]/cap)**(365./len(nav))-1.,dd=(1.-nav/peak).max(),ruin=int(v[:,11].sum()),
          hit500=int(((v[:,17]>0)&(5.25*v[:,17]>=v[:,19])).sum()),
          joint500=int(((v[:,18]>0)&(5.25*v[:,18]>=v[:,19])).sum()),miss=int(v[:,23].sum()),
          both=int(((v[:,2]>0)&(v[:,3]>0)).sum()),trades=int(v[:,6].sum()),forced=int(v[:,22].sum()),
          fee_year=(v[:,4]/prev).mean()*365,fund_year=(v[:,5]/prev).mean()*365,
          price_year=((nav-v[:,5]+v[:,4]+v[:,9])/prev-1.).mean()*365)


def prepare_scenarios(stack, m):
    # All markets share read-only panels. Only fee planes and the tape vary.
    kernel()
    raw = wide_sessions(m)
    m.missing = np.zeros((m.t,m.n), dtype='u1')
    result = {}
    for fee in ('base','none','cap'):
        clone = copy.copy(m)
        clone.buf = m.buf.copy()
        clone.rules = m.rules.copy()
        bar = raw.copy()
        stack.enter_context(scenario(clone, bar, fee))
        result[fee] = clone,bar
    return result


def reruns(m, plans, k, tape):
    v = [run(m,plans,k,(i,i+719),1000,tape=tape,mode='array') for i in starts(m,'monthly')]
    growth = np.array([(a[-1,0]/1000.)**(365./720.)-1. for a in v])
    return dict(monthly=np.median(growth),low=growth.min(),high=growth.max(),reach=(growth>=.50).mean(),
                failed=sum(a[:,11].sum()>0. for a in v),gaps=max(int(a[:,23].sum()) for a in v))


def check(pool, **settings):
    rows, restarts, metadata = [], [], []
    lab.m.missing.fill(0)
    for dropped in (False,True):
        plans, grid = lab.make(**settings, legacy=True, exclude=FOUR if dropped else ())
        for key, x in grid.items():
            for window in ('whole','late'):
                lo, hi = [lab.m.idx.get_loc(t)-2 for t in SPANS[window]]
                part = slice(lo,hi+1)
                n = np.isfinite(x.score[part]).sum(1)
                metadata.append(dict(pool=pool, drop=dropped, period=window, signal=key,
                           min_n=n.min(), median_n=np.median(n),active=x.active[part].sum(),
                           selected=np.unique(plans[key+'_full'][0][part][plans[key+'_full'][0][part]>=0]).size,
                           scale=x.fixed))
        for mode, drop, fee in SCENARIOS:
            if drop != dropped:
                continue
            market, bars = ready[fee]
            for name in NOMINEES:
                tags = dict(pool=pool,mode=mode,name=name)
                for period in MAIN:
                    z = run(market,plans,name,period,tape=bars,mode='array')
                    rows.append(dict(**tags,test='ordinary',period=period,**snapshot(z)))
                    if mode in ('raw','combined') and name in TRACK and period!='post':
                        hard = run(market,plans,name,period,tape=bars,mode='array',**JOINT)
                        rows.append(dict(**tags,test='joint',period=period,**snapshot(hard)))
                if name in TRACK and mode in ('raw','combined'):
                    restarts.append(dict(**tags,**reruns(market,plans,name,bars)))
    t, j = np.nonzero(lab.m.missing)
    pd.DataFrame(dict(pool=pool,symbol=np.asarray(lab.m.symbol)[j],date=lab.m.idx[t])).to_csv(
        CACHE/('missing_'+pool+'.csv'),index=False)
    return rows, restarts, metadata


def sample(key):
    return check(key,members=MEMBERS[key])


def summarize(rows, restarts):
    d = pd.DataFrame(rows)
    d = d[d.pool.str.startswith('draw')]
    restart = pd.DataFrame(restarts)
    group = ['mode','name','pool']
    wide = d.pivot(index=group,columns=['test','period'],values='cagr')
    wide.columns = ['_'.join(k) for k in wide.columns]
    meta = d.groupby(group).agg(ruin=('ruin','max'), max_miss=('miss','max'))
    whole = d[(d.test=='ordinary')&(d.period=='whole')].set_index(group)
    combined = restart[restart.pool.str.startswith('draw')].set_index(group).join(wide).join(meta).join(whole[['dd','hit500']])
    combined['reaches'] = combined[['ordinary_whole','ordinary_late','monthly']].min(axis=1)>=.5
    combined['clears'] = (combined.reaches & (combined.dd<=.35)&(combined.ruin==0)&(combined.hit500==0)&
             (combined.joint_whole>0)&(combined.joint_late>0)&(combined.failed==0)&
             (combined.max_miss==0)&(combined.gaps==0))
    write('draw_checks.csv.gz',combined.reset_index())
    result = d.groupby(['mode','test','name','period']).agg(
        n=('pool','size'),minimum=('cagr','min'),p05=('cagr',lambda v:v.quantile(.05)),
        median=('cagr','median'),p95=('cagr',lambda v:v.quantile(.95)),maximum=('cagr','max'),
        reached=('cagr',lambda v:(v>=.50).sum()),positive=('cagr',lambda v:(v>0).sum()),
        median_dd=('dd','median'),worst_dd=('dd','max'),gaps=('miss',lambda v:(v>0).sum()),
        defaults=('ruin','sum'),breaches=('hit500',lambda v:(v>0).sum()))
    assert result.n.eq(100).all()
    write('draw_summary.csv',result.reset_index())


def fixed_and_draws():
    global lab, ready
    market = Book()
    lab = Lab(market)
    keys = [k for k in MEMBERS if k.startswith('draw')]
    assert len(keys)==100 and all(len(set(MEMBERS[k]))==259 for k in keys)
    rows, restarts, meta = [], [], []
    with ExitStack() as stack:
        ready = prepare_scenarios(stack,market)
        jobs = [('main',{}),('mature',dict(mature=True)),('no_size_filter',dict(unrestricted=True))]
        jobs += [('prior_'+k,dict(members=MEMBERS[k])) for k in ('base','third','fourth','fresh')]
        for k, options in jobs:
            a,b,c = check(k,**options)
            rows.extend(a); restarts.extend(b); meta.extend(c)
            print(k,len(rows),flush=True)
        with ProcessPoolExecutor(2, mp_context=mp.get_context('fork')) as workers:
            for i, (a,b,c) in enumerate(workers.map(sample,keys),1):
                rows.extend(a); restarts.extend(b); meta.extend(c)
                if i%10 == 0:
                    print('draws',i,len(rows),flush=True)
        del ready
    del lab,market
    gc.collect()
    lab = Lab(Book(expanded=True))
    with ExitStack() as stack:
        ready = prepare_scenarios(stack,lab.m)
        a,b,c = check('restored')
        rows.extend(a); restarts.extend(b); meta.extend(c)
    write('pool_missing.csv',pd.concat([csv(CACHE/('missing_'+k+'.csv'))
             for k in sorted({q['pool'] for q in rows})],ignore_index=True))
    write('pool_runs.csv.gz',rows)
    write('pool_restarts.csv.gz',restarts)
    write('pool_meta.csv.gz',meta)
    d = pd.DataFrame(rows)
    write('fixed_pools.csv',d[~d.pool.str.startswith('draw')])
    summarize(rows,restarts)


if __name__ == '__main__':
    fixed_and_draws()
