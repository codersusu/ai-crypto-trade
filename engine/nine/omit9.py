"""Remove before ranking. These are sensitivity tests, never a return hurdle."""
from lab9 import *
from tape9 import hours,listing
from accounts9 import product,MAIN_FUNDS
from collections import defaultdict

FOLLOW=TRACK+('middle_open','replace_open','replace_guard','negative_open','positive_open','young_open')


def requests():
    coins=csv(OUT/'by_asset.csv.gz')
    by=defaultdict(set)
    for record in coins[(coins['rank']<=4)&coins.period.isin(['whole','late'])].itertuples():
        if record.rank==1 or record.name in FOLLOW:
            by[(record.symbol,)].add(record.name)
    by[tuple(sorted(FOUR))].update(ALL)
    by[tuple(sorted(TREASURY))].update(NAMES)
    return dict(sorted(by.items(),key=lambda x:x[0]))


def main():
    m,r,_,baseline=load_locked()
    tape=hours(m)
    specs=requests()
    m.missing=np.zeros((m.t,m.n),dtype='u1')
    cases=[]
    for group,names in specs.items():
        mask=~np.isin(m.root_codes,group)
        pools=r.choose(include=mask)
        plans={}
        for k in sorted({s.rsplit('_',1)[0] for s in names}):
            raw=r.plan(k,pools[k])
            for rule in PROTECT:
                name=k+'_'+rule
                if name in names:
                    plans[name]=protect(m,raw,r.neg,rule)
                    i,w=plans[name]
                    assert mask[i[w!=0.]-m.s].all()
        assert set(plans)==names
        if set(group)==TREASURY:
            for rule in ['open','guard']:
                assert plan_hash(m,plans['core_'+rule])==plan_hash(m,baseline['no_peg_'+rule])
        cases.append(('|'.join(group),plans))
    print('pre-ranking removals',len(cases),sum(len(p) for g,p in cases),flush=True)
    stats=[]
    for fund in MAIN_FUNDS:
        with scenario(m,tape,fund):
            for group,p in cases:
                for name,period in product(sorted(p),['whole','late']):
                    stats.append(dict(remove=group,name=name,period=period,fund=fund,
                             **run(m,p,name,period,tape=tape,gate=False)))
        print('exclusions',fund,len(stats),flush=True)
    if m.missing.sum():
        listing(m,np.flatnonzero(m.missing)).to_csv(CACHE/'exclusion_gaps.csv',index=False)
    assert not m.missing.any()
    frame=pd.DataFrame(stats)
    assert frame.miss.sum()==0
    write('omissions.csv.gz',frame)
    leader=csv(OUT/'by_asset.csv.gz').query('rank==1 and period!="post"')[['name','period','symbol']]
    top=leader.merge(frame[frame.fund=='base'],left_on=['name','period','symbol'],right_on=['name','period','remove'],
                    how='left',validate='one_to_one')
    assert len(top)==len(ALL)*2 and top.cagr.notna().all()
    write('top_removed.csv',top[['name','period','symbol','cagr','dd','final','miss','ruin','cost','net_funding']])


if __name__=='__main__':
    main()
