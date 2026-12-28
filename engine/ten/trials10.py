"""All predefined accounts. New starts never inherit positions or account history."""
from engine10 import *
from controlpool10 import duration
from keys8 import relevant
from restarts8 import starts, stats, COLUMNS
from tape9 import listing
from execution8 import run as legacy
from ledger8 import compare
import os

NAMES=ALL+('duration_limit',)
PAIR=('pair2','late','forward')
AB=MAIN+('replace_flat',)
MON=FOCUS+('duration_limit','replace_defense','replace_two','replace_short','replace_long')
ALLTESTS=('ordinary','joint','thin','double','late1','floor10','heavy','halt1','halt3','stale')


def lab10():
    lab=Lab()
    ids=duration(lab.m,lab.r,lab.g)
    p=lab.r.plan('duration',ids)
    lock=json.loads((OUT/'control_lock.json').read_text())
    assert fingerprint(ids)==lock['basket'] and plan_hash(lab.m,p)==lock['weights']
    lab.g['duration']=ids
    lab.raw['duration']=p
    for lag in (2,3):lab.corr['duration',lag]=correlation(lab.m,p,lag)
    return lab


def verify_previous(lab):
    # Both the original and the new hook must reproduce the published daily balances.
    v=csv(OLD/'nav.csv.gz',float_precision='round_trip')
    ref=csv(OLD/'decision.csv').set_index('name')
    for fund in FUNDS:
        with scenario(lab.m,lab.tape,fund):
            for name,period in product(('core_open','core_limit','replace_open','replace_limit'),STARTS):
                raw=lab.raw[name.split('_')[0]]
                target=protect(lab.m,raw,lab.r.neg,name.split('_')[1])
                got=lab.run(name,period)
                prior=legacy(lab.m,{name:target},name,period,tape=lab.tape,gate=False,mode='array')
                compare(prior,got.y.to_numpy(),'legacy daily ledger',1.e-7)
                old=v[(v.fund==fund)&(v.name==name)&(v.period==period)]
                assert list(old.date)==list(got.y.index.strftime('%Y-%m-%d'))
                compare(old.nav,got.y.nav,'round 9',1.e-7)
                if fund=='base':
                    compare(ref.at[name,period],got.stats['cagr'],'round 9 CAGR',1.e-11)
        print('round 9 reproduced',fund)


def setup(lab,write=False):
    freq=lab.calibrate()
    config=dict(through='2022-12-31',freq=freq.tolist(),mixture=list(lab.flat),sha=fingerprint(lab.tiers))
    if write:
        record('calibration.json',config)
        print('trained mix',config)
    elif (OUT/'calibration.json').exists():
        assert config==json.loads((OUT/'calibration.json').read_text())


def series():
    # Keep fixed comparators out of the calibration interval.
    for fund in ('base','none','cap','debit','stress','direct'):
        tests=ALLTESTS if fund=='base' else (('ordinary','joint') if fund in ('none','cap') else ('ordinary',))
        for test in tests:
            if test=='ordinary' and fund in FUNDS:
                names=NAMES; periods=PERIODS
            elif test in ('halt1','halt3','stale') or fund not in FUNDS:
                names=MON;periods=STARTS
            else:
                names=NAMES;periods=STARTS
            names=list(names)
            for name in names+['replace_flat']:
                for period in (PAIR if name=='replace_flat' and test=='ordinary' and fund in FUNDS else
                               ['late'] if name=='replace_flat' else periods):
                    yield fund,test,name,period


def audit_case(fund,test,name,period):
    if test=='ordinary':
        return (fund in FUNDS and (period in STARTS or name in AB)) or (name in MAIN and period in STARTS)
    if test in ('joint','thin') and fund=='base':return True
    return (fund=='base' and name in AB) or (fund in FUNDS and name in MAIN and test=='joint')


def collect():
    from itertools import groupby
    l=lab10()
    m=l.m
    verify_previous(l)
    setup(l,True)
    held=np.zeros(m.n*m.t,bool)
    report=[];curves=[];logs=[]
    for fund,group in groupby(series(),key=lambda z:z[0]):
        with scenario(m,l.tape,fund):
            for _,test,name,period in group:
                tag=dict(name=name,fund=fund,test=test,period=period)
                full=audit_case(fund,test,name,period)
                v=l.run(name,period,mode='full' if full else 'days',**TESTS[test])
                s=v.stats;y=v.y;x=v.state
                if full:
                    assert not s['ruin'],tag
                    held[relevant(m,v.trades,m.idx.get_loc(y.index[-1]))]=True
                s.update(tag)
                s.update(normal=(x.tier==0).mean(),amber=(x.tier==1).mean(),red=(x.tier==2).mean(),
                         raw_avg=x.raw_budget.mean(),loss_window=(x.eta>3.).mean(),
                         flips=x.tier.diff().iloc[1:].ne(0.).sum(),days_out=(x.outage>0).sum(),
                         final_exposure=(y.perp_long.iloc[-1]+y.perp_short.iloc[-1]),
                         mean_used=((y.perp_long+y.perp_short)/y.nav).mean())
                report.append(s)
                if fund in FUNDS and test=='ordinary' and (period in STARTS or name in AB):
                    curves.append(y[['nav']].reset_index().assign(**tag))
                if test=='ordinary' and fund=='base' and (name in MAIN or name in ('replace_flat','replace_defense','replace_two')):
                    fields=['nav','perp_long','perp_short','equity_before','target','fee','funding','turnover','fills','skips','limited']
                    logs.append(pd.concat([y[fields],x.rename(columns={'fund':'rate_flag'})],axis=1).reset_index().assign(**tag))
        print('accounts',fund,len(report),held.sum(),'gaps',l.missing.sum())
    frame=pd.DataFrame(report)
    assert not frame.duplicated(['name','test','period','fund']).any()
    if frame.miss.sum():
        listing(m,np.flatnonzero(l.missing)).to_csv(CACHE/'gaps.csv',index=False)
        raise ValueError('Uncovered execution hours')
    np.save(CACHE/'held.npy',np.flatnonzero(held))
    put('accounts.csv.gz',frame)
    put('nav.csv.gz',pd.concat(curves,ignore_index=True))
    put('daily.csv.gz',pd.concat(logs,ignore_index=True))
    print(frame.query("fund=='base' and period=='whole' and test=='ordinary' and name in @MON")[
          ['name','cagr','dd','mean_used','normal','amber','red','turn_year']].round(4).to_string(index=False))


def batch(name):
    offsets=starts(lab.m,'daily')
    held=np.zeros(lab.m.n*lab.m.t,bool)
    values=[]
    monthly=lab.m.idx[offsets].is_month_start & (lab.m.idx[offsets]<='2025-01-01')
    for i,yes in zip(offsets,monthly):
        if yes and lab.m.phase=='base':
            v=lab.run(name,(i,i+719),mode='full')
            y=v.y.to_numpy()
            held[relevant(lab.m,v.trades,i+719)]=True
        else:y=lab.run(name,(i,i+719),mode='array')
        values.append(stats(y,CAP))
    frame=pd.DataFrame(values,columns=COLUMNS)
    assert frame.miss.sum()==0 and frame.ruin.sum()==0
    return frame.assign(start=lab.m.idx[offsets],end=lab.m.idx[offsets+719],monthly=monthly,
                        name=name,fund=lab.m.phase),np.flatnonzero(held)


def reentry():
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp
    global lab
    lab=lab10();m=lab.m
    workers=max(1,int(os.environ.get('LAB_JOBS','2')))
    total=[];held=np.zeros(m.n*m.t,bool)
    for fund in FUNDS:
        with scenario(m,lab.tape,fund):
            with ProcessPoolExecutor(workers,mp_context=mp.get_context('fork')) as pool:
                for i,(piece,keys) in enumerate(pool.map(batch,NAMES),1):
                    held[keys]=True
                    total.append(piece)
                    if i%6==0:print('restart',fund,i,held.sum())
        if fund=='base':
            np.save(CACHE/'months.npy',np.flatnonzero(held))
    a=pd.concat(total,ignore_index=True)
    ref=csv(OLD/'restarts.csv.gz')
    same=a[a.name.isin(['replace_limit','core_open','replace_open','core_limit'])].copy()
    same.start=same.start.dt.strftime('%Y-%m-%d')
    q=same.merge(ref,on=['start','name','fund'],suffixes=['','_old'],validate='one_to_one')
    assert len(q)==len(same)
    for k in ('cagr','dd','fills'):
        compare(q[k],q[k+'_old'],k,1.e-9)
    put('restarts.csv.gz',a)
    print('rolls',len(a),a.monthly.sum(),'legacy matched',len(q))


if __name__=='__main__':
    if '--restarts' in sys.argv: reentry()
    else: collect()
