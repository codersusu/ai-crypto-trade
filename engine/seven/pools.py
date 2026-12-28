"""Rebuild selectors within each universe, keeping the manager rules and development weights locked."""
from suite import *
from concurrent.futures import ProcessPoolExecutor
import book as books_module
import multiprocessing as mp
import transfer_checks
CATS=CROSS+('timing_only','cash_only','core_14','core_14broad','flow_14broad','funding','funding_relative','fixed60','fixed_positioning','fixed_flow')
TRANSFER=CATS+('trend','reversal','momentum','lowvol','bear','bitcoin')
MEMBERS=json.loads((ROOT7/'inputs/members.json').read_text())
def include_extra(through,expanded,fn):
    a,b,d,x,f=fn(through,expanded)
    def frame(k):
        v=csv(DATA/('unicode_'+k+'.csv.gz'))
        v['date']=pd.to_datetime(v.time//DAY,unit='D')
        return v[v.date<=through].copy()
    s=frame('spot_klines');p=frame('perp_klines');w=frame('perp_markPriceKlines')
    p=p.merge(w[['symbol','time','o','h','l','c']].rename(columns=dict(o='opening',h='hi',l='lo',c='closing')),on=['symbol','time'],how='left',validate='one_to_one')
    assert p.closing.notna().all()
    g=frame('perp_fundingRate')
    g.time=g.time//HOUR*HOUR
    g=g.merge(p[['symbol','date']],on=['symbol','date'],validate='many_to_one')
    g['estimate']=0
    rules=csv(DATA/'rules.csv')
    specs=[]
    for side,prior,extra in [('spot',a,s),('perp',b,p)]:
        names=extra.symbol.unique()
        add=rules[(rules.side==side)&rules.symbol.isin(names)].set_index('symbol')
        assert len(add)==len(names) and not set(add.index)&set(prior.index)
        specs.append(pd.concat([prior,add],axis=0))
    return *specs,pd.concat([d,s],ignore_index=True),pd.concat([x,p],ignore_index=True),pd.concat([f,g],ignore_index=True)
def non_ascii(expanded=False):
    old=books_module.core_venue
    try:
        books_module.core_venue=lambda through,expanded:include_extra(through,expanded,old)
        return Book(expanded=expanded)
    finally:books_module.core_venue=old
def generate(r,full=False):
    a=Allocator(r,use_oi=True)
    names=TRANSFER if full else CATS
    f=fixed_table()
    p={k:r.plans[k] for k in names if k in r.plans}
    for k in DYNAMIC:p[k]=combine(r,a.allocate(k))
    p['focus_flow']=combine(r,a.allocate(),base='flow')
    p['fixed_flow']=combine(r,f['focus'],base='flow')
    p['fixed']=combine(r,f['focus'])
    p['fixed_positioning']=combine(r,f['positioning'])
    p['fixed60']=combine(r,mix(.4,'lowvol'))
    assert set(p)==set(names)
    return p
def one(m,r,key,stress=True,checks=None):
    p=generate(r)
    if checks is not None:checks.append(transfer_checks.check_pool(m,p,key))
    groups=[]
    for test in (['base','joint','half'] if stress else ['base']):
        with m.changes(fund='half' if test=='half' else 'base'):
            kw=dict(lag=3,mult=2.) if test=='joint' else {}
            z=scenarios(m,p,CATS if test=='base' else BASIC,**kw)
        groups.append(z.assign(pool=key,test=test))
    return pd.concat(groups,ignore_index=True)
def subset_job(key):
    r=Research(basebook,members=MEMBERS[key])
    checks=[]
    z=one(basebook,r,key,False,checks)
    return z,checks[0]
def sample(p_workers=2):
    global basebook
    basebook=Book()
    keys=[k for k in MEMBERS if k.startswith('draw')]
    assert len(keys)==100 and {len(MEMBERS[k]) for k in keys}=={259}
    # Compile before forking. The shared input book is read-only for these runs.
    from simulate import kernel
    kernel(False,False,False)
    results=[]
    with ProcessPoolExecutor(p_workers,mp_context=mp.get_context('fork')) as workers:
        for i,rec in enumerate(workers.map(subset_job,keys)):
            results.append(rec)
            if (i+1)%10==0:print('overlapping fixed subsets',i+1,flush=True)
    transfer_checks.output([item[1] for item in results],'subset')
    d=pd.concat([item[0] for item in results],ignore_index=True)
    export('subsets.csv.gz',d)
    t=d.groupby(['name','cap','period']).agg(count=('cagr','size'),q05=('cagr',lambda v:v.quantile(.05)),median=('cagr','median'),
          q95=('cagr',lambda v:v.quantile(.95)),worst=('cagr','min'),best=('cagr','max'),below0=('cagr',lambda v:sum(v<0)),
          pass50=('cagr',lambda v:sum(v>=.50)),dd_median=('dd','median'),worstdd=('dd','max'),ruin=('ruin','sum'),hit=('hit500',lambda v:sum(v>0))).reset_index()
    export('subset_summary.csv',t)
    table=d.pivot(index=['pool','period','cap'],columns='name',values='cagr')
    rows=[]
    for k,ref in [('focus','fixed'),('focus','core'),('focus_flow','fixed_flow'),('focus_flow','flow'),('positioning','focus'),('core','flow'),('core_broad','flow_broad'),('core_broad','core')]:
        for (period,cap),h in table.groupby(['period','cap']):
            delta=h[k]-h[ref]
            rows.append(dict(name=k,reference=ref,cap=cap,period=period,n=len(h),beats=sum(delta>0),median=delta.median(),p05=delta.quantile(.05),p95=delta.quantile(.95)))
    export('subset_deltas.csv',rows)
    composition(d)
def composition(d):
    # Previously identified names only. These groups describe exposure, not a screening rule.
    names=['BTW','EVAA','LAB','SIREN']
    keys=sorted(d.pool.unique())
    sets=[set(MEMBERS[k]) for k in keys]
    assert len(sets)==100 and all(len(s)==259 for s in sets)
    assert len(set.union(*sets))==647
    membership=[]
    for k,s in zip(keys,sets):
        sizes=[len(s&t) for t in sets if s!=t]
        assert len(sizes)==99
        membership.append(dict(pool=k,n=len(s),others_median=np.median(sizes),
            others_min=min(sizes),others_max=max(sizes),count4=len(s&set(names)),**{x:int(x in s) for x in names}))
    membership=pd.DataFrame(membership)
    export('subset_membership.csv',membership)
    t=d.merge(membership,on='pool',validate='many_to_one')
    label=np.select([t.count4==0,t.count4==1],['zero','one'],default='two_or_more')
    z=t.assign(four=label).groupby(['cap','period','name','four']).agg(n=('pool','size'),
        median=('cagr','median'),minimum=('cagr','min'),maximum=('cagr','max'),below0=('cagr',lambda v:sum(v<0)),
        pass50=('cagr',lambda v:sum(v>=.5)),dd_median=('dd','median'),dead=('ruin','sum')).reset_index()
    export('subset_concentration.csv',z)
def pooled():
    out=[];counts=[];leave=[];checks=[]
    m=Book()
    for tag in ['base','matched_spot','mature','exclude4','all_steps','prior_base','third','fourth','fresh']:
        opts={}
        if tag in ('third','fourth','fresh','prior_base'):opts['members']=MEMBERS[tag.replace('prior_','')]
        elif tag=='all_steps':opts['cap_filter']=False
        else:opts['pool']=tag
        r=Research(m,**opts)
        out.append(one(m,r,tag,checks=checks))
        for per in SAMPLE:
            x=r.indicators.eligible.loc[slice(*SPANS[per])]
            counts.append(dict(pool=tag,period=per,median=x.median(),min=x.min(),insufficient=sum(x<10)))
        print('pool',tag,flush=True)
        del r;gc.collect()
    for sym in ['LAB','BTW','EVAA','SIREN']:
        r=Research(m,members=m.fc.columns.difference([sym]))
        leave.append(one(m,r,'omit_'+sym,False));del r
    export('leave_one.csv',pd.concat(leave,ignore_index=True))
    del m;gc.collect()
    for tag,fn in [('unicode',non_ascii),('restored',lambda:Book(expanded=True)),('both',lambda:non_ascii(True))]:
        m=fn()
        r=Research(m)
        out.append(one(m,r,tag,checks=checks))
        if m.expanded:
            with m.changes(leq=10.):
                out.append(one(m,r,tag+'_min10',False))
        print('pool',tag,flush=True)
        for per in SAMPLE:
            x=r.indicators.eligible.loc[slice(*SPANS[per])]
            counts.append(dict(pool=tag,period=per,median=x.median(),min=x.min(),insufficient=sum(x<10)))
        del m,r;gc.collect()
    export('eligibility.csv',counts)
    export('pools.csv.gz',pd.concat(out,ignore_index=True))
    transfer_checks.output(checks,'pool')
def transfer(pl,b,x):
    codes={t:i for i,t in enumerate(x.symbol)}
    index=np.array([codes.get(t,-1) for t in b.symbol]+[-1],dtype='i')
    i,w=pl;new=index[i]
    assert ((new>=0)|(w==0.)).all()
    assert np.array_equal(np.array(x.symbol)[new[w!=0]],np.array(b.symbol)[i[w!=0]])
    return np.ascontiguousarray(new),w
def paired_venues():
    b=Book();x=Book(venue='bybit')
    local=csv(ROOT7/'research/venue6/inputs/frozen/perp_rules.csv').query('sample').symbol
    assert len(local)==240
    rows=[]
    for src,market in [('shared',b),('local',x)]:
        for case in ('all','exclude4','small'):
            opts=dict(pool='exclude4' if case=='exclude4' else 'base',members=local if case=='small' else None)
            r=Research(market,partner=x if src=='shared' else None,source=b if src=='local' else None,**opts)
            pl=generate(r,True)
            for m in ([b,x] if src=='shared' else [x]):
                p=pl if m is market else {k:transfer(v,b,x) for k,v in pl.items()}
                for test in ['base','half','joint','debit']:
                    with m.changes(fund=test if test in ['half','debit'] else 'base'):
                        kw=dict(lag=3,mult=2.) if test=='joint' else {}
                        z=scenarios(m,p,TRANSFER if test=='base' else BASIC,periods=('late',),**kw)
                    rows.append(z.assign(source=src,case=case,venue=m.src,test=test))
            print(src,case,flush=True)
            del r;gc.collect()
    export('venues.csv',pd.concat(rows,ignore_index=True))
if __name__=='__main__':
    for action in sys.argv[1:] or ['pools','venues','samples']:
        {'pools':pooled,'samples':sample,'venues':paired_venues}[action]()
