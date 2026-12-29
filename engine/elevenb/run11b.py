"""Shared R11 execution. Lock the target weights before any P&L is computed."""
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from plan11b import *
import accounts11 as ledger
from accounts11 import qstats, yearly, Case, Hours, STAGES, TESTS, ymd
from coreclock11 import configure
from audit11 import reconcile


def simulate(name):
    case=Case(name,core=name,weight=1.) if name!='cash80' else Case(name,core='C',weight=.8)
    rows=[];checks=[];series=[];annual=[]
    m=e.m
    def account(period,label,test):
        restart=test=='restart'
        path='base' if restart else test
        baseline=test=='base' and label in ('whole','late')
        verify=baseline or (test=='joint' and label=='whole')
        r=e.run(case,period,path,trace=verify,attr=baseline)
        tag=dict(name=name,period=label,test=test)
        rows.append(dict(**tag,**qstats(r,baseline)))
        if verify:
            audit=reconcile(m,h,r,path)
            assert not audit['gap'] and not audit['mismatch'], (tag,audit)
            checks.append(dict(**tag,**audit))
        if baseline:
            series.append(pd.DataFrame(dict(day=np.arange(r.start,r.end+1),nav=r.series('nav'),
                           name=name,period=label)))
            if label=='whole':
                annual.extend([dict(name=name,**y) for y in yearly(m,r)])
    for p in STAGES:
        for t in (TESTS if p in ('whole','late') else ['base']):
            account(p,p,t)
    for start,end in m.restart():
        account((start,end),ymd(m.date[start]),'restart')
    return rows,checks,series,annual


def main():
    global h,e
    m=Day()
    plans,stats=generate(m)
    assert inventory(m,plans)==json.loads(FROZEN.read_text())
    pd.testing.assert_frame_equal(stats,read(DEST/'pools.csv'))
    ledger.root_names,ledger.array_codes=np.unique(m.roots,return_inverse=True)
    h=Hours(m)
    e=configure(m,h)
    for name,(i,w) in plans.items():
        e.core[name]=(np.ascontiguousarray(lag(i,2,-1),dtype='i'),
                      np.ascontiguousarray(lag(w,2,0.),dtype='d'))
    names=[*CONTROLS,*plans]
    stack=[]
    with ProcessPoolExecutor(3,mp_context=mp.get_context('fork')) as pool:
        for index,part in enumerate(pool.map(simulate,names),1):
            stack.append(part)
            if index%5==0 or index==len(names):print(index,'of',len(names),names[index-1],flush=True)
    rows,checks,series,annual=map(ledger.section,zip(*stack))
    nav=pd.concat(series,ignore_index=True)
    keys=['name','period','day']
    ref=read(ROOT/'results/round11/nav.csv.gz',usecols=keys+['nav'])
    def controls(x):return x[x.name.isin(CONTROLS)].set_index(keys).sort_index()
    pd.testing.assert_frame_equal(controls(nav),controls(ref),check_exact=True)
    print('Exact R11 control NAV check. Accounts',len(rows),'reconciled',len(checks))
    for k,data in [('accounts.csv.gz',rows),('audit.csv.gz',checks),('years.csv',annual),('nav.csv.gz',nav)]:
        put(k,data,DEST)


if __name__=='__main__':main()
