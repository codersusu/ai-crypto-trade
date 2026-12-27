"""One fixed family of tests, no model selection by the late period."""
from freeze6 import *
from audit import replay,paired
CAPITALS=(100,1000,10000)
LONG_WINDOWS={**WINDOWS,'pair1':('2021-01-01','2022-12-31'),'pair2':('2023-01-01','2024-12-31')}
SOURCES={'flow_ref':'of14_broadOnly','mix_ref':'mix14_broadOnly','mix10_ref':'mix10_broadOnly'}
def check_and_run(m,d,sp,market):
    plans=target_plans(m,d,sp,market)
    before=pd.read_csv(R6/'frozen.csv').set_index(['name','cap','period'])
    old=pd.read_csv(OUT/'matched.csv').set_index(['name','cap','period'])
    for name,p in plans.items():
        assert fingerprint(p,m.idx.get_loc('2025-01-01'))==before.loc[(name,100,'dev'),'prefix'],name
    scenarios=[];windows=[]
    for typ,opts in [('base',{}),('double',dict(mult=2)),('extraDay',dict(lag=3)),('joint',dict(lag=3,mult=2)),
             ('halfFund',{}),('noFund',{}),('thin',dict(part=.00002)),('min10',dict(minorder=10))]:
        print('scenario',typ,flush=True)
        if typ in ['halfFund','noFund']:
            backup=m.buf[5:].copy()
            m.buf[5:]*=.5 if typ=='halfFund' else 0.
        for name,pl in plans.items():
            for cap in CAPITALS:
                for period in (LONG_WINDOWS.keys() if typ=='base' else ('whole','late')):
                    z=m.run(pl,1,LONG_WINDOWS[period],cap=cap,**opts)
                    if typ=='base':
                        if period in ['dev','val']:
                            r=before.loc[(name,cap,period)]
                            for k in ('cagr','dd','fund'):np.testing.assert_allclose(z[k],r[k],atol=1.e-7)
                        if name in SOURCES and period in ['whole','late']:
                            r=old.loc[(SOURCES[name],cap,period)]
                            for k in ('cagr','dd','fund','trades','skip','cost'):np.testing.assert_allclose(z[k],r[k],atol=1.e-6)
                    scenarios.append(dict(name=name,cap=cap,period=period,scenario=typ,**z))
        if typ in ['halfFund','noFund']:m.buf[5:]=backup
    pd.DataFrame(scenarios).to_csv(R6/'scenarios.csv',index=False)
    for name,pl in plans.items():
        for start in pd.date_range('2021-01-01','2025-01-01',freq='MS'):
            end=start+pd.Timedelta(days=719)
            for cap in CAPITALS:
                z=m.run(pl,1,(start,end),cap=cap)
                windows.append(dict(name=name,cap=cap,start=start.date(),end=end.date(),**z))
    w=pd.DataFrame(windows)
    w.to_csv(R6/'windows.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    s=w.groupby(['name','cap']).agg(med=('cagr','median'),low=('cagr','min'),pass50=('cagr',lambda v:sum(v>=.5)),
              positive=('cagr',lambda v:sum(v>0.)),worstdd=('dd','max'),dead=('ruin','sum'))
    assert w.groupby(['name','cap']).size().eq(49).all()
    s.to_csv(R6/'window_summary.csv')
    print(s.query('cap==100').round(3))
def samples(m,d,sp,market):
    members=json.loads((IN/'members.json').read_text())
    rows=[]
    for label in ['SIREN','BTW','EVAA','LAB','four']:
        mask={'SIREN','BTW','EVAA','LAB'} if label=='four' else {label}
        members['drop_'+label]=[s for s in members['union'] if s not in mask]
    for j,(pool,names) in enumerate(members.items()):
        if j%10==0:print('subset',pool,flush=True)
        subset=m.fc.columns.isin(names)
        plans=target_plans(m,d,sp,market,subset=subset,extended=False)
        for name,pl in plans.items():
            for cap in CAPITALS:
                for period in ['whole','late']:
                    z=m.run(pl,1,WINDOWS[period],cap=cap)
                    rows.append(dict(name=name,pool=pool,cap=cap,period=period,**z))
    table=pd.DataFrame(rows)
    table.to_csv(R6/'subsets.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    table[~table.pool.str.startswith('draw')].to_csv(R6/'named.csv',index=False)
    draws=table[table.pool.str.startswith('draw')].set_index(['name','cap','period','pool']).sort_index()
    res=[]
    for name in MAIN:
        family=name.split('_')[0]
        for base in dict.fromkeys([family+'_ref','flow_ref',family+'_cap']+(['mix10_ref'] if family=='mix' else [])):
            if name==base:continue
            for cap in CAPITALS:
                for period in ['whole','late']:
                    a=draws.loc[name,cap,period];b=draws.loc[base,cap,period]
                    assert len(a)==100 and a.index.equals(b.index)
                    gain=a.cagr>b.cagr;safe=a.dd<b.dd
                    res.append(dict(name=name,against=base,cap=cap,period=period,median=a.cagr.median(),p10=a.cagr.quantile(.1),p90=a.cagr.quantile(.9),
                          base=b.cagr.median(),pass50=(a.cagr>=.5).sum(),wins=gain.sum(),safer=safe.sum(),both=(gain&safe).sum(),med_dd=a.dd.median(),
                          dead=a.ruin.sum(),worse10pp=(a.cagr<b.cagr-.10).sum()))
    pd.DataFrame(res).to_csv(R6/'pairs.csv',index=False)
def shock(m,y,j):
    # Reprice actual short inventory only. Account cash excludes the entire spot sleeve.
    pos=j.groupby(['time','symbol']).units.sum().unstack().reindex(index=y.index).fillna(0.).cumsum()
    ids=[m.symbol.index(s) for s in pos.columns]
    ix=m.idx.get_loc(y.index[0])
    mark=m.buf[1,ix:ix+len(y)][:,ids]
    w=-np.minimum(0.,mark*pos.values)
    np.testing.assert_allclose(w.sum(axis=1),y.perp_short,atol=1.e-6)
    top=np.sort(w,axis=1)[:,-1];two=np.sort(w,axis=1)[:,-2:].sum(axis=1)
    free=y.nav.values-y.spot.values
    margin=free-.05*(y.perp_long+y.perp_short).values
    def hits(exposure,move):
        return int(((exposure>1.e-7)&(margin<=1.05*move*exposure)).sum())
    return dict(hit2x300=hits(two,3.),hit2x500=hits(two,5.),hitAll200=hits(w.sum(axis=1),2.),
             hitAll300=hits(w.sum(axis=1),3.),p95max=np.quantile(top/np.maximum(free,1.e-6),.95),
             p95total=np.quantile(w.sum(1)/np.maximum(free,1.e-6),.95))
def risk(m,d,sp,market):
    plans=target_plans(m,d,sp,market)
    records=[];years=[];boots=[];alloc=[];coins=[];nav=[]
    for cap in CAPITALS:
        for period in ['whole','late']:
            print('audit',cap,period,flush=True)
            paths={}
            for name,pl in plans.items():
                fields=dict(name=name,period=period,cap=cap)
                z,y,j=m.run(pl,1,WINDOWS[period],cap=cap,detail=True)
                if z['ruin']:
                    records.append(dict(**fields,**z));continue
                idx=m.idx.get_indexer(y.index)-2
                i,w=pl[0][idx],pl[1][idx]
                paths[name]=pd.Series(np.r_[cap,y.nav.values])
                info,attrib,legs=replay(m,cap,y,j)
                info.update(shock(m,y,j))
                records.append(dict(**fields,**z,**info))
                trgt=np.maximum(-w,0).sum(axis=1)
                alo=y.perp_short/y.nav
                alloc.append(dict(**fields,requested_short=trgt.mean(),actual_short=alo.mean(),actual_long=(y.perp_long/y.nav).mean(),
                    actual_spot=(y.spot/y.nav).mean(),days_without_short=(alo<1.e-8).sum(),days_unfilled=((trgt>.05)&(alo<1.e-8)).sum(),
                    short_diff=abs(trgt-alo).mean(),cost_pct=(y.fee/y.nav.shift().fillna(cap)).sum()*365/len(y)))
                if name in REFERENCES+MAIN:
                    coins.append(attrib.assign(**fields))
                    nav.append(y.assign(**fields))
                prev=cap
                for year,g in y.groupby(y.index.year):
                    values=np.r_[prev,g.nav.to_numpy()]
                    years.append(dict(**fields,year=year,start=prev,end=values[-1],ret=values[-1]/prev-1,
                        dd=(1-values/np.maximum.accumulate(values)).max(),**legs.loc[g.index].sum().to_dict()))
                    prev=values[-1]
            for a in MAIN:
                b=a.split('_')[0]
                for key in dict.fromkeys([b+'_ref',b+'_cap']+([b+'_fixed',b+'_alone'] if a.endswith('spread') else [])):
                    if a!=key and a in paths and key in paths:
                        boots.append(dict(name=a,against=key,period=period,cap=cap,**paired(paths[a],paths[key])))
    for label,arr in [('risk',records),('exposures',alloc),('by_year',years),('bootstrap',boots)]:
        pd.DataFrame(arr).to_csv(R6/(label+'.csv'),index=False)
    for label,arr in [('nav',nav),('coins',coins)]:pd.concat(arr).to_csv(R6/(label+'.csv.gz'),index=label=='nav',compression={'method':'gzip','mtime':0})
if __name__=='__main__':
    m=Exchange('union');d=common(m);sp,market=spot_model(m)
    for task in sys.argv[1:] or ['main','risk','samples']:
        {'main':check_and_run,'risk':risk,'samples':samples}[task](m,d,sp,market)
