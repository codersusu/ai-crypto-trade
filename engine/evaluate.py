"""Recompute locked rankings, verify prefixes, and test at several capital levels."""
from manager import *
CAPS=(100,1000,10000)
TEST=('whole','late')
def evaluate(m,pl,fields,rows,periods=TEST,**options):
    for cap in CAPS:
        for period in periods:
            z=m.run(pl,1,WINDOWS[period],cap=cap,**options)
            rows.append(dict(**fields,cap=cap,period=period,**z))
def budget_cases(m,sp,t,leg,name,lock,check=False):
    a,fixed=alloc(t);l=lock[name];legs=[leg]+sp
    if check:
        prev=pd.read_csv(OUT/'allocation_screen.csv').set_index(['source','name'])
        after=[];n=m.idx.get_loc('2025-01-01')
        for k,r in a.items():
            pl=combine(m,legs,r)
            assert fingerprint(pl,n)==prev.loc[(name,k),'prefix'],(name,k)
            evaluate(m,pl,dict(source=name,name=k,kind=prev.loc[(name,k),'kind']),after)
        return after
    q=a[l['dynamic']]
    avg=np.tile(l['average'],(m.t,1))
    return {name+'_'+k:(combine(m,legs,b),b) for k,b in dict(fixed=a[l['fixed']],dynamic=q,avg=avg,
            stable=q*np.where(t.stable.values[:,None]<0,.5,1.),eq=a['eq'],rotate=a['rotate'],
            lean=a['lean'],brake=a['brake'],linear=a['linear50'],mix=a['M75']).items()}
def portfolios(m,d,sp,market,subset=None,full=False,allocation=False):
    ps=specs();lock=json.loads((OUT/'manager.json').read_text())
    u=Universe(m,d,'top36',subset);t=signals(m,u,market)
    plans={};allocs=[]
    for name in ['baseline','winner']:
        leg=plans[name]=u.plan(ps[name])
        cases=budget_cases(m,sp,t,leg,name,lock)
        for k,(pl,b) in cases.items():
            if full or k.split('_')[1] in ['fixed','dynamic','avg','rotate','lean']:
                plans[k]=pl
            if allocation:
                allocs.append(t.assign(name=k,ls=b[:,0],low=b[:,1],strong=b[:,2],btc=b[:,3],reserve=1-b.sum(axis=1)))
    if allocation:
        pd.concat(allocs).rename_axis('date').to_csv(OUT/'allocation.csv.gz')
    if full:
        plans.update(zip(['low','strong','btc'],sp))
        for k,p in ps.items():
            if k not in plans:plans[k]=(u if p.pool=='top36' else Universe(m,d,p.pool,subset)).plan(p)
        for k in ['baseline','winner']:
            for limit in [.06,.08]:
                plans[k+'_s'+str(int(limit*100))]=u.plan(replace(ps[k],limit=limit))
        for s in ['spotMix','+spot','-basis']:
            for arm in ['long','short','both']:
                plans[s+'_'+arm]=u.plan(Plan(long='f14' if arm=='short' else s,short='f14' if arm=='long' else s))
    else:
        plans['split']=u.plan(ps['split'])
        plans['flow']=Universe(m,d,ps['flow'].pool,subset).plan(ps['flow'])
        for k in ['baseline','winner']:plans[k+'_s6']=u.plan(replace(ps[k],limit=.06))
    return plans
def checkgrid(m,d,sp,market):
    ps=specs();lock=json.loads((OUT/'manager.json').read_text())
    rows=[];prev=pd.read_csv(OUT/'screen.csv').set_index('id');n=m.idx.get_loc('2025-01-01')
    pool=None
    for p in {p.key:p for p in grid()}.values():
        if p.pool!=pool:
            pool=p.pool;u=Universe(m,d,pool);print('grid',pool,flush=True)
        pl=u.plan(p)
        assert fingerprint(pl,n)==prev.loc[p.key,'prefix'],p.key
        evaluate(m,pl,dict(id=p.key,kind=p.kind,pool=p.pool),rows)
    assert len(rows)==len(prev)*6
    pd.DataFrame(rows).to_csv(OUT/'grid.csv.gz',index=False)
    rows=[]
    for k in ['baseline','winner']:
        u=Universe(m,d,'top36')
        rows+=budget_cases(m,sp,signals(m,u,market),u.plan(ps[k]),k,lock,True)
    pd.DataFrame(rows).to_csv(OUT/'managers.csv',index=False)
def main(m,d,sp,market):
    plans=portfolios(m,d,sp,market,full=True,allocation=True)
    rows=[];base=pd.read_csv(IN/'control.csv').query("name=='base'").set_index('period')
    for k,pl in plans.items():
        modes={'normal':{},'double':dict(mult=2),'delay':dict(lag=3),'both':dict(mult=2,lag=3),
               'thin':dict(part=.00002,minorder=10),'triple':dict(mult=3),'noFund':{}}
        for mode,extra in modes.items():
            periods=(list(WINDOWS) if mode=='normal' else list(TEST))
            if k.endswith('_avg') and 'dev' in periods:periods.remove('dev')
            if mode=='noFund':
                backup=m.buf[5:].copy();m.buf[5:]=0.
            evaluate(m,pl,dict(name=k,case=mode),rows,periods,**extra)
            if mode=='noFund':m.buf[5:]=backup
    z=pd.DataFrame(rows);z.to_csv(OUT/'scenarios.csv',index=False)
    x=z.query("case=='normal' and cap==100")
    print(x.pivot(index='name',columns='period',values='cagr').round(3).to_string(),flush=True)
    for period,v in x[x.name=='baseline'].set_index('period').iterrows():
        for k in ['final','dd','fund','cost','trades','skip']:np.testing.assert_allclose(v[k],base.loc[period,k],atol=1.e-6,err_msg=k)
def samples(m,d,sp,market):
    members=json.loads((IN/'members.json').read_text())
    rows=[]
    for i,(tag,names) in enumerate(members.items()):
        if tag=='union':continue
        if i%10==0:print('subsets',i,flush=True)
        mask=m.fc.columns.isin(names);assert mask.sum()==len(names)
        for k,pl in portfolios(m,d,sp,market,mask).items():
            evaluate(m,pl,dict(pool=tag,name=k),rows)
    z=pd.DataFrame(rows)
    z.to_csv(OUT/'subsets.csv.gz',index=False)
    draw=z[z.pool.str.startswith('draw')].copy()
    draw['pass50']=(draw.cagr>=.5)&(draw.ruin==0)
    draw=draw.join(draw[draw.name=='baseline'].set_index(['pool','period','cap'])[['cagr','dd']].add_prefix('base_'),on=['pool','period','cap'])
    draw['gain']=draw.cagr>draw.base_cagr;draw['safer']=draw.dd<draw.base_dd
    draw['joint']=draw.gain&draw.safer
    q=draw.groupby(['name','cap','period']).agg(runs=('cagr','size'),median=('cagr','median'),p10=('cagr',lambda v:v.quantile(.1)),p90=('cagr',lambda v:v.quantile(.9)),dd=('dd','median'),worst=('dd','max'),dead=('ruin','sum'),pass50=('pass50','sum'),profitable=('cagr',lambda v:sum(v>0)),gain=('gain','sum'),safer=('safer','sum'),both=('joint','sum'))
    assert q.runs.eq(100).all()
    q.to_csv(OUT/'pool_summary.csv')
    print(q.query('cap==100 and period=="whole"').round(3).to_string(),flush=True)
if __name__=='__main__':
    m=Exchange('union');d=common(m);sp,market=spot_model(m)
    for action in (sys.argv[1:] or ['main','checkgrid','samples']):
        {'main':main,'checkgrid':checkgrid,'samples':samples}[action](m,d,sp,market)
