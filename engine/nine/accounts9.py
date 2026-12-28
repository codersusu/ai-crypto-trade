"""Frozen comparisons. Counterfactuals always replay the account from cash."""
from itertools import product
from lab9 import *
from tape9 import hours,listing
from keys8 import relevant
from accounts8 import STRESS
from hourly import pack_risk

FUNDS=('base','cap','none','debit','half','direct','stress')
MAIN_FUNDS=FUNDS[:3]
TESTS={k:v for k,v in STRESS.items() if k!='no_gate'}
TESTS.update(dict(lots={},floor5={},legacy20={},floor20={}))
SPEC=dict(lots={},floor5=dict(minimum=5.),legacy20=dict(leq=20.),floor20=dict(minimum=20.))
TESTS['lots']=dict(minorder=10.)
EXPANDED=TRACK+('positive_guard','negative_guard','history_guard','both_guard',
                'young_guard','replace_guard','wide72_guard','liquid42_guard')


def checked_delay(r,plans):
    later=delayed(r,plans)
    assert json.loads((OUT/'lock.json').read_text())['delay']=={k:plan_hash(r.m,v) for k,v in later.items()}
    return later


def cases():
    for fund in FUNDS:
        for path in (('hourly','daily') if fund=='base' else ('hourly',)):
            for test in TESTS:
                if path=='daily' and test!='ordinary':
                    continue
                if test=='joint' and fund not in MAIN_FUNDS:
                    continue
                if test not in ('ordinary','joint') and fund!='base':
                    continue
                if test in ('ordinary','joint'):
                    periods=STAGES if test=='ordinary' and fund in MAIN_FUNDS and path=='hourly' else MAIN
                    names=ALL
                else:
                    periods=MAIN
                    names=ALL if test in ('thin','double','delay','min10','heavy_exit') else EXPANDED
                yield fund,path,test,periods,names


def audit_case(fund,test,name,period):
    if period not in MAIN:
        return False
    if test=='ordinary':
        return fund in MAIN_FUNDS or name in TRACK
    if test=='joint':
        return (fund=='base' or (fund in ('cap','none') and name in EXPANDED))
    return test in ('thin','double','delay') and name in EXPANDED


def program(m,r,plans,tape):
    later=checked_delay(r,plans)
    stats=[];curves=[];full=[];seen=0
    m.missing=np.zeros((m.t,m.n),dtype='u1')
    held=np.zeros(m.n*m.t,bool)
    for fund,path,test,periods,names in cases():
        actual=tape if path=='hourly' else None
        picks=later if 'lag' in TESTS[test] else plans
        with scenario(m,actual,fund,**SPEC.get(test,{})):
            if test=='lots':
                # Historical steps unknown. Coarser tickets for all contracts and
                # a smaller market-order limit for every name.
                m.rules[m.s:,1]*=10.
                m.rules[m.s:,2]*=.1
            for name,period in product(names,periods):
                tags=dict(fund=fund,path=path,test=test,name=name,period=period)
                audit=actual is not None and audit_case(fund,test,name,period)
                result=run(m,picks,name,period,CAP,tape=actual,gate=False,
                           mode='full' if audit else 'days',**TESTS[test])
                s,y=result[:2]
                if audit and not s['ruin']:
                    j=result[2]
                    keys=relevant(m,j,m.idx.get_loc(y.index[-1]))
                    if seen%47==0:
                        np.testing.assert_array_equal(np.unique(keys),
                            np.array(sorted(day*m.n+col for day,col in pack_risk(m,y,j))))
                    held[keys]=True
                    seen+=1
                assert not set(tags)&set(s)
                stats.append(dict(**tags,**s))
                if test=='ordinary' and path=='hourly' and fund in MAIN_FUNDS:
                    if period in MAIN:
                        curves.append(y[['nav']].reset_index().assign(**tags))
                        if name in TRACK and fund=='base' and period in ('whole','late'):
                            full.append(y.reset_index().assign(**tags))
        print(fund,path,test,len(stats),'reconcile',seen,'gaps',m.missing.sum(),flush=True)
    gaps=listing(m,np.flatnonzero(m.missing))
    write('execution_gaps.csv',gaps)
    assert len(gaps)==0
    listing(m,np.flatnonzero(held)).to_csv(CACHE/'held.csv',index=False)
    np.save(CACHE/'symbols.npy',np.array(m.symbol))
    frame=pd.DataFrame(stats)
    assert not frame.duplicated(['name','path','fund','period','test']).any()
    assert frame.miss.sum()==0
    write('accounts.csv.gz',frame)
    write('nav.csv.gz',pd.concat(curves,ignore_index=True))
    write('paths.csv.gz',pd.concat(full,ignore_index=True))
    print('held union',held.sum(),flush=True)


def required(m):
    from tape9 import bounds
    raw=csv(CACHE/'held.csv')
    keys,_,_=bounds(m,more=False)
    need=raw[~raw.code.isin(keys)]
    need.to_csv(CACHE/'required_marks.csv',index=False)
    print('hourly marks needed',len(need),'rows',need.symbol.nunique(),'listings',flush=True)


if __name__=='__main__':
    m,r,pools,plans=load_locked()
    if '--marks' not in sys.argv:
        program(m,r,plans,hours(m))
    required(m)
