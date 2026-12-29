"""Forward accounting for prespecified treatments, without survivorship filtering."""
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from margin12 import *
import accounts11 as ledger

BALANCES=(100.,CAP,10000.)
PANEL=('whole','late')
RISKS=['partial','breach10','shock','pair','all_short','miss','gaps','stale']
SPOTLIGHT=('base','x125','x150','x200','x300','strong','guard','guard2')


def start():
    global engine
    engine=Engine()
    ledger.root_names,ledger.array_codes=engine.roots,engine.codes


def first(x):
    return int(np.min(x[x>0])) if np.any(x>0) else 0


def stats(r,detail=False):
    m=engine.m
    # qstats uses a module constant, hence workers are separate processes, never threads.
    if r.stop:
        q=dict(days=r.end-r.start+1,partial=r.total('breach'),breach10=r.total('breach10'),
               shock=r.total('shock'),pair=r.total('pair'),all_short=r.total('all'),outsize=r.total('danger'),
               slack=r.series('minslack').min(),miss=r.total('missing'),gaps=r.total('boundgap'),
               stale=r.total('stale'),trades=r.total('fills'),forced=r.total('forced'))
        reason=r.custom('code')[-1]
        assert reason in (3,4,5,6)
        k=int(r.custom('leader')[-1])
        q.update(reason=int(reason),stop_utc=str(m.datehour(r.stop)),stop_short=m.symbols[k] if k>=0 else '')
    else:
        ledger.CAP=r.initial
        try:
            q=ledger.qstats(r,detail)
        finally:
            ledger.CAP=CAP
    q.update(failed=bool(r.stop),stopped_at=r.stop,first10=first(r.custom('first10')))
    for key in ('im_days','im_blocked','mark_days','mark_blocked','over_k','add_over_k','long50',
                'joint100','flat_l','flat_s','incomplete_l','incomplete_s'):
        q[key]=r.custom(key).sum()
    for key in ('room10','pair_room','broad_room','long_room','combined_room'):
        q[key]=r.custom(key).min()
    at=np.argmin(np.minimum(r.custom('pair_room'),r.custom('broad_room')))
    j=int(r.custom('worst_asset')[at])
    q['stress_hr']=int(r.custom('worst_hour')[at])
    q['stress_short']=m.symbols[j] if j>=0 else ''
    return q


def simulate(name):
    m=engine.m
    c=CASES[name]
    rows=[];path=[];annual=[]
    def compute(period,label,test='base',capital=CAP):
        restart=test=='restart'
        detail=(label in PANEL and test=='base' and capital==CAP)
        r=engine.run(name,period,'base' if restart else test,capital,attr=detail)
        tag=dict(name=name,period=label,test=test,capital=capital)
        rows.append(dict(**tag,**stats(r,detail)))
        if detail:
            days=np.arange(r.start,r.start+len(r.y)-int(r.stop>0))
            fields={v:r.series(v)[:len(days)] for v in ('nav','income','fees','exposure','netmean','minslack')}
            path.append(pd.DataFrame(dict(day=days,**fields)).assign(name=name,period=label))
            if label=='whole' and not r.stop:
                annual.extend([dict(name=name,**y) for y in ledger.yearly(m,r)])
    for p in STAGES:
        for t in (TESTS if p in PANEL else ['base']):
            compute(p,p,t)
        if p in PANEL:
            for dollars in (100.,10000.):compute(p,p,capital=dollars)
    for a,b in m.restart():
        compute((a,b),ymd(m.date[a]),'restart')
    return rows,path,annual


def restarts(batch):
    name,offset,count=batch
    lo=engine.m.start
    output=[]
    for d in range(lo+offset,lo+offset+count):
        r=engine.run(name,(d,d+719))
        q=stats(r)
        output.append(dict(name=name,day=d,**{k:q.get(k,np.nan) for k in [
            'failed','stopped_at','cagr','dd','hourdd','intraday','peak_gross','slack','room10',
            'pair_room','broad_room','joint100','long50','outsize','hours_over',*RISKS]}))
    return output


def compare(rows,nav):
    # All prior tests and restarts must survive the engine refactor identically.
    a=rows[(rows.capital==CAP)&~rows.test.isin(['loose','latest'])].copy()
    a=a[a.name.str.endswith('_base')].copy()
    a['name']=a.name.str.split('_').str[0].map(PREVIOUS)
    keys=['name','period','test']
    ref=read(PRIOR/'accounts.csv.gz')
    ref=ref[ref.name.isin(PREVIOUS.values())]
    assert len(a)==len(ref)==450
    cols=['cagr','dd','hourdd','slack','intraday','ratio','peak_gross','trades','forced','fund','price',
          'cost','turnover','requested','done','hours_over','outsize',*RISKS]
    pd.testing.assert_frame_equal(a.set_index(keys)[cols].sort_index(),ref.set_index(keys)[cols].sort_index(),
        check_dtype=False,check_exact=True)
    b=nav[nav.name.str.endswith('_base')].copy()
    b['name']=b.name.str.split('_').str[0].map(PREVIOUS)
    refnav=read(PRIOR/'nav.csv.gz')
    f=lambda t:t.set_index(['name','period','day']).nav.sort_index()
    pd.testing.assert_series_equal(f(b),f(refnav[refnav.name.isin(PREVIOUS.values())]),check_exact=True)
    return len(a),len(b)


def run(mode):
    start()
    aux=mode=='--other-starts'
    with ProcessPoolExecutor(3,mp_context=mp.get_context('fork')) as pool:
        if mode in ('--all-starts','--other-starts'):
            total=engine.m.t-engine.m.start-719
            assert total==1467
            # Only EVERY was predefined. The remaining 82 programmes are a
            # descriptive follow-up after the 50% DD screen. Do not select on them.
            selected=[n for n,c in CASES.items() if (c.rule in EVERY)!=aux]
            jobs=[(n,i,min(60,total-i)) for n in selected
                  for i in range(0,total,60)]
            records=[]
            for j,chunk in enumerate(pool.map(restarts,jobs),1):
                records.extend(chunk)
                if j%25==0:print('Daily starts',j,len(jobs),jobs[j-1][0],flush=True)
            assert len(records)==len(selected)*total
            put('other_starts.csv.gz' if aux else 'starts.csv.gz',records,DEST)
            return
        assert mode=='--accounts'
        items=[]
        for i,k in enumerate(pool.map(simulate,CASES),1):
            items.append(k)
            if i%5==0 or i==len(CASES):print('Completed',i,'of',len(CASES),list(CASES)[i-1],flush=True)
    accounts,path,annual=map(ledger.section,zip(*items))
    a=pd.DataFrame(accounts)
    nav=pd.concat(path,ignore_index=True)
    print('Exact matches to previous accounts and daily balances',compare(a,nav))
    print(len(a),'accounts',int(a.failed.sum()),'stops')
    put('accounts.csv.gz',a,DEST)
    put('nav.csv.gz',nav,DEST)
    put('years.csv',annual,DEST)


if __name__=='__main__':run(sys.argv[1])
