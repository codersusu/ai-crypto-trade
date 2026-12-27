"""Exploratory diagnostics only. None of these comparisons redefines the primary winner."""
from audit import *
def additional(m,d,sp,market,subset=None,full=False):
    u=Universe(m,d,'top36',subset);t=signals(m,u,market)
    a,_=alloc(t)
    z={}
    for name,p in [('of14',Plan()),('of10',Plan(limit=.10)),('mix10',specs()['winner']),('mix14',replace(specs()['winner'],limit=.14))]:
        leg=z[name]=u.plan(p)
        legs=[leg]+sp
        for tag in ['broadOnly','lean','rotate','trendOnly','L60','M75','protect']:
            if not full and tag not in ['broadOnly','lean']:continue
            z[name+'_'+tag]=combine(m,legs,a[tag])
        if not full:continue
        for tag in ['broadOnly','lean','rotate','trendOnly','protect']:
            avg=a[tag][(m.idx>='2021-01-01')&(m.idx<'2024-01-01')].mean(axis=0)
            z[name+'_'+tag+'_static']=combine(m,legs,np.tile(avg,(m.t,1)))
        # Maximum short as a function of the planned non-spot collateral.
        # Margin model is a proxy. Rounding, drift and gaps can exceed this budget.
        for tag in ['ls','broadOnly']:
            i,w=combine(m,legs,a[tag]);liq=1-np.where(i<m.s,w,0).sum(axis=1)
            for c in [.05,.07,.09]:
                z[name+'_'+tag+'_cap'+str(round(c*100))]=(i,np.maximum(w,-c*liq[:,None]))
    return z

def run():
    m=Exchange('union');d=common(m);sp,market=spot_model(m)
    plans=additional(m,d,sp,market,full=True)
    windows=[];risks=[];sens=[];gate=[]
    for k,pl in plans.items():
        avg=k.endswith('_static')
        for cap in CAPS:
            for period in (['late'] if avg else TEST):
                z,y,j=m.run(pl,1,WINDOWS[period],cap=cap,detail=True)
                info={} if z['ruin'] else replay(m,cap,y,j)[0]
                risks.append(dict(name=k,cap=cap,period=period,**z,**{v:info[v] for v in ['min_jump','hit500','hit1131','max_short'] if v in info}))
                if k in ['mix10_broadOnly','of14_broadOnly','mix10','mix14','of14','mix10_lean','mix10_rotate','mix10_L60','mix10_M75']:
                    observation=signals(m,Universe(m,d,'top36'),market) if 'state' not in market else market
                    market=observation
                    a,_=alloc(observation);choice=k.split('_')[-1] if '_' in k else 'ls'
                    loc=m.idx.get_indexer(y.index)-2
                    reserve=1-a[choice][loc].sum(axis=1)
                    x=y.assign(reserve=reserve,unused=1-y.target,held=y[['spot','perp_long','perp_short']].sum(axis=1)/y.nav,
                               growth=np.diff(np.log(np.r_[cap,y.nav.values])),state=observation.state.values[loc])
                    for tag,g in [('total',x)]+list(x.groupby('state')):
                        gate.append(dict(name=k,cap=cap,period=period,state=tag,count=len(g),reserve=g.reserve.mean(),unused=g.unused.mean(),held=g.held.mean(),log_g=g.growth.sum(),fees=g.fee.sum()))
            if avg or '_cap' in k:continue
            for day in pd.date_range('2021-01-01','2025-01-01',freq='MS'):
                end=day+pd.Timedelta(days=719)
                z=m.run(pl,1,(day,end),cap=cap)
                windows.append(dict(name=k,cap=cap,start=day.date(),end=end.date(),**z))
    pd.DataFrame(risks).to_csv(OUT/'matched.csv',index=False)
    pd.DataFrame(gate).to_csv(OUT/'regimes.csv',index=False)
    win=pd.DataFrame(windows)
    win.to_csv(OUT/'rolling.csv.gz',index=False)
    win.groupby(['name','cap']).agg(median=('cagr','median'),minimum=('cagr','min'),pass50=('cagr',lambda q:sum(q>=.5)),positive=('cagr',lambda q:sum(q>0)),dd=('dd','max'),dead=('ruin','sum')).to_csv(OUT/'start_summary.csv')
    print('rolling finished',flush=True)
    for k in ['of14','of10','mix14','mix10','mix10_broadOnly','mix14_broadOnly','of14_broadOnly','mix10_lean','mix10_rotate']:
        cases=['normal','noMin','noLot','frictionlessSize','minimum10','fund50','halfPlusDouble','exactOnly','unlimited']
        for mode in cases:
            old=m.rules.copy();extra={}
            if mode in ['noMin','frictionlessSize']:m.rules[:,0]=0.;extra['minorder']=0.
            if mode in ['noLot','frictionlessSize']:m.rules[:,1]=1.e-9
            if mode=='minimum10':extra['minorder']=10.
            if mode=='unlimited':extra['part']=1.;m.rules[:,2]=1.e16
            if mode=='exactOnly':
                # Drop all funding observations on asset-days where any fallback price was necessary.
                save=m.buf[5:].copy()
                m.buf[5:,:,m.s:]*=(m.fallback.fillna(0.).values[None,:,:]==0.)
            if mode in ['fund50','halfPlusDouble']:
                save=m.buf[5:].copy();m.buf[5:]*=.5
                if mode=='halfPlusDouble':extra['mult']=2.
            evaluate(m,plans[k],dict(name=k,case=mode),sens,**extra)
            if mode in ['fund50','halfPlusDouble','exactOnly']:m.buf[5:]=save
            m.rules[:]=old
    pd.DataFrame(sens).to_csv(OUT/'sensitivity.csv',index=False)
    print('sensitivity finished',flush=True)
    pools=json.loads((IN/'members.json').read_text())
    rows=[];excl=[]
    coins=pd.read_csv(OUT/'coins.csv.gz').query('name in ["winner","winner_dynamic","baseline","spotMix_long"] and cap==100')
    top=set()
    for _,q in coins.groupby(['name','period']):
        for key in ['total','funding']:
            top.update(q[q.symbol.str.startswith('p.')].nlargest(2,key).symbol.str[2:])
    for name in sorted(top)+['allTop']:
        mask=~m.fc.columns.isin(top if name=='allTop' else [name])
        for k,pl in additional(m,d,sp,market,mask).items():evaluate(m,pl,dict(exclude=name,name=k),excl)
    pd.DataFrame(excl).to_csv(OUT/'exclusions.csv',index=False)
    for i,(tag,names) in enumerate(pools.items()):
        if i%20==0:print(tag,flush=True)
        for k,pl in additional(m,d,sp,market,m.fc.columns.isin(names)).items():
            evaluate(m,pl,dict(pool=tag,name=k),rows)
    draw=pd.DataFrame(rows)
    draw.to_csv(OUT/'matched_subsets.csv.gz',index=False)
    q=draw[draw.pool.str.startswith('draw')].set_index(['name','cap','period','pool']).sort_index()
    res=[]
    for a,b in [('mix14','of14'),('mix10','of10'),('mix10','of14'),('mix10_broadOnly','of14_broadOnly'),('mix14_broadOnly','of14_broadOnly')]+[(name+'_'+tag,name) for name in ['of14','of10','mix10','mix14'] for tag in ['broadOnly','lean']]:
        for cap in CAPS:
            for period in TEST:
                x=q.loc[a,cap,period];y=q.loc[b,cap,period]
                assert len(x)==len(y)==100 and x.index.equals(y.index)
                gain=x.cagr>y.cagr;safe=x.dd<y.dd
                res.append(dict(name=a,against=b,cap=cap,period=period,win=gain.sum(),safer=safe.sum(),both=(gain&safe).sum(),median=x.cagr.median(),base=y.cagr.median(),dd=x.dd.median(),dead=x.ruin.sum(),pass50=(x.cagr>=.5).sum()))
    pd.DataFrame(res).to_csv(OUT/'matched_pairs.csv',index=False)
if __name__=='__main__':run()
