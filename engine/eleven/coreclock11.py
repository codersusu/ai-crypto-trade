"""R11 supplementary timing ladder using the original C selection rule.
Results stay outside the primary decision family. Rerun and reconcile all cash resets.
"""
import accounts11 as ledger
from accounts11 import *
from coreplan11 import load as load_plans, CORE_NAMES,FRESH
from audit11 import reconcile

def configure(m,h):
    p=m.pay
    for k in ['funding','settle','receipt']:
        setattr(h,k,np.zeros_like(h.px))
    h.est=np.zeros_like(h.px,dtype=bool)
    h.funding[p.row,p.hour]=p.rate*p.settle
    h.settle[p.row,p.hour]=p.settle
    h.receipt[p.row,p.hour]=p.settle*.001*(p.interval/8.)
    h.est[p.row,p.hour]=p.estimate!=0
    e=Engine(m,Signals(m),bars(m,h),{})
    idx,w=m.core['C']
    e.core['sooner']=(np.ascontiguousarray(lag(idx,1,-1),dtype='i'),np.ascontiguousarray(lag(w,1,0.),dtype='d'))
    return e

def compare_nav(nav):
    rows=[]
    for period in ('whole','late'):
        d=nav[nav.period==period].pivot(index='day',columns='name',values='nav').sort_index()
        assert d.notna().all().all()
        x=np.log((d/d.shift().fillna(CAP)).to_numpy())
        n=len(x)
        prefix=np.vstack([np.zeros((1,x.shape[1])),np.tile(x,(2,1)).cumsum(0)])
        r=pd.Series(np.expm1(x.sum(0)*(365./n)),index=d.columns)
        for block in (30,90):
            rng=np.random.default_rng(SEED+block)
            total=np.zeros((5000,x.shape[1]))
            for off in range(0,n,block):
                u=rng.integers(0,n,len(total))
                total+=prefix[u+min(n-off,block)]-prefix[u]
            sim=pd.DataFrame(np.expm1(total*(365./n)),columns=d.columns)
            for ref in ['C','clock24','sooner']:
                for name in CORE_NAMES:
                    if ref==name:continue
                    delta=sim[name]-sim[ref]
                    low,high=delta.quantile([.025,.975])
                    rows.append(dict(period=period,block=block,name=name,reference=ref,
                              delta=r[name]-r[ref],low=low,high=high,share=(delta>0).mean()))
    return rows

def analyze(name):
    if isinstance(name,Case):
        c=name
        name=c.name
        isclock=False
        assert name not in CORE_NAMES and name_for(c) in e.books
    else:
        isclock=name in FRESH
        c=Case(name,core='sooner' if name=='sooner' else 'C',weight=0. if isclock else 1.)
    request=plans.get(name)
    m=e.m
    checks=[];series=[];summary=[];annual=[]
    def compute(period,label,test):
        restart=test=='restart'
        path='base' if restart else test
        r=e.run(c,period,path,trace=True,attr=not restart,request=request,restrike=isclock)
        tag=dict(name=name,period=label,test=test)
        stats=qstats(r,not restart)
        audit=reconcile(m,h,r,path)
        assert not audit['gap'] and not audit['mismatch']
        if name in CORE_NAMES:assert r.total('missing')==0
        checks.append(dict(**tag,**audit))
        summary.append(dict(**tag,**stats))
        if test=='base' and label in ('whole','late'):
            series.append(pd.DataFrame(dict(day=np.arange(r.start,r.end+1),nav=r.series('nav'),price=r.series('lp')+
                        r.series('sp')-r.series('fees')-r.series('damage'),fund=r.series('income'),
                        cost=r.series('fees'),gross=r.series('exposure'))).assign(name=name,period=label))
            if label=='whole':
                annual.extend([{**r0,'name':name} for r0 in yearly(m,r)])
    for p in STAGES:
        for test in TESTS if p in ('whole','late') else ['base']:
            compute(p,p,test)
    for start,end in m.restart():
        compute((start,end),ymd(m.date[start]),'restart')
    return checks,summary,series,annual

def summarize(all_paths):
    a=all_paths
    baseline=a[(a.test=='base')&(a.period.isin(['whole','late']))].set_index(['name','period'])
    reset=a[a.test=='restart']
    anchor=reset.pivot(index='period',columns='name',values='cagr')
    records=[]
    for k in CORE_NAMES:
        u=reset[reset.name==k]
        info=dict(name=k,roll=u.cagr.median(),wins_C=int((anchor[k]>anchor.C).sum()),
                  wins24=int((anchor[k]>anchor.clock24).sum()),over50=int((u.cagr>=.5).sum()),
                  shock_starts=int((u[['shock','pair','all_short','partial']].max(1)>0).sum()))
        p=a[a.name==k].set_index(['test','period'])
        for period in ['whole','late']:
            w=baseline.loc[(k,period)]
            pack={x:w[x] for x in ('cagr','dd','fund','price','cost','long_net','short_net','turnover','trades','hourdd',
                         'slack','intraday','pair','shock','all_short','outsize','miss','gaps','stale','forced','breach10',
                         'leader','leader_positive','leader_net','partial','ratio','max_short','exit_one_rate','exit_seven_rate')}
            for test in TESTS:
                if test!='base':pack[test]=p.loc[(test,period),'cagr']
            records.append(dict(period=period,**info,**pack))
    return pd.DataFrame(records)

def main():
    global h,e,plans
    plans=load_plans()
    m=Day()
    h=Hours(m)
    e=configure(m,h)
    ledger.root_names,ledger.array_codes=np.unique(m.roots,return_inverse=True)
    # The other tests are identical to the primary account experiment.
    TESTS.update(zero_cost=dict(mult=0.),half_cost=dict(mult=.5))
    sets=[]
    with ProcessPoolExecutor(2,mp_context=mp.get_context('fork')) as workers:
        for k,r in zip(CORE_NAMES,workers.map(analyze,CORE_NAMES)):
            print('reconciled',k,len(r[0]),flush=True)
            sets.append(r)
    audits,rows,histories,year=map(section,zip(*sets))
    a=pd.DataFrame(rows)
    nav=pd.concat(histories,ignore_index=True)
    summary=summarize(a)
    for key in ['accounts','restarts']:
        orig=read(OUT/(key+'.csv.gz'))
        if key=='restarts':orig=orig.rename(columns={'start':'period'}).assign(test='restart')
        base=orig[orig.name=='C'].merge(a,on=['name','period','test'],validate='one_to_one')
        np.testing.assert_array_equal(base.final_x,base.final_y)
        assert len(base)==(26 if key=='accounts' else 49)
    print(summary[['name','period','cagr','dd','roll','turnover','fund','cost','shock_starts']].round(5).to_string(index=False))
    put('core_audit.csv.gz',audits)
    put('core_accounts.csv.gz',a)
    put('core_nav.csv.gz',nav)
    put('core_years.csv',year)
    put('core_clock.csv',summary)
    put('core_intervals.csv',compare_nav(nav))
if __name__=='__main__':main()
