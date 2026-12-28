"""Second-stage checks on fixed economic universe definitions, no parameter selection.
Cross the original universe, maturity/liquidity filter and spot matching with the same four removals.
The weekly policy and fixed budgets stay identical. Only the denominator of the basket changes.
"""
from hourly import *
from pools import generate
from transfer_checks import NAMES
TAGS=('base','exclude4','mature','mature_ex4','matched_spot','matched_ex4')
def alt(m,tag):
    pool='matched_spot' if tag.startswith('matched') else 'mature' if tag.startswith('mature') else 'base'
    remove=tag in ('exclude4','mature_ex4','matched_ex4')
    keep=m.fc.columns.difference(['LAB','BTW','EVAA','SIREN']) if remove else None
    r=Research(m,pool=pool,members=keep)
    plans=generate(r)
    return {k:plans[k] for k in NAMES}
def append_hours(m,name,items):
    path=CACHE/(name+'.csv')
    df=csv(path)
    added=pd.DataFrame([dict(symbol=m.symbol[j],date=str(m.idx[i].date()),code=i*m.n+j) for i,j in sorted(items)],
              columns=['symbol','date','code'])
    allrows=pd.concat([df,added],ignore_index=True) if len(added) else df
    allrows=allrows.drop_duplicates().sort_values('code')
    assert allrows.code.is_unique
    export(name+'.csv',allrows,CACHE)
    print(name,'prior',len(df),'total',len(allrows),flush=True)
def hour_comparison(m,tape,probe=False):
    exposure=set();unknown=set();out=[]
    if not probe:
        with np.load(DATA/'bounds.npz') as b:
            bounds=b['keys'],b['lo'],b['hi']
            assert b['symbols'].tolist()==m.symbol
        recover_bounds(m,bounds)
    for tag in TAGS:
        plans=alt(m,tag)
        with execution(m,tape):
            for name in NAMES:
                for period in ('whole','late'):
                    z,y,j=simulate(m,plans[name],period,100,tape=tape,mode='full')
                    assert len(j) and not z['ruin']
                    if z['miss']:unknown.update(gaps(m,plans[name],y,j,tape,2))
                    if probe:exposure.update(pack_risk(m,y,j))
                    else:
                        h=margin(m,100,y,j,bounds)
                        qa=check_orders(m,j,tape)
                        out.append(dict(pool=tag,name=name,period=period,cap=100,**z,**h,**qa))
        print('cohort hours',tag,flush=True)
    if probe:
        append_hours(m,'missing_bars',unknown)
        append_hours(m,'required_marks',exposure)
    else:
        export('pool_hours.csv',out)
        print('unknown hours',len(unknown))
def dates(m):
    # Reuse the primary start calendar. All capital is reset on the first trading day.
    days=pd.date_range('2021-01-01',pd.Timestamp(CUTOFF)-pd.Timedelta(days=719))
    offset=m.idx.get_indexer(days)
    result=[];values=[]
    for tag in TAGS:
        p=alt(m,tag)
        d=[]
        for name in NAMES:
            for day,i in zip(days,offset):
                v=simulate(m,p[name],(i,i+719),100,mode='array')
                prior=np.r_[100.,v[:,0]]
                z=dict(pool=tag,name=name,cap=100,start=day,cagr=(prior[-1]/100.)**(365./720)-1.,
                      dd=1.-(prior/np.maximum.accumulate(prior)).min(),ruin=int(v[:,11].sum()),
                      hit=int(((v[:,17]>1.e-9)&(5.25*v[:,17]>=v[:,19])).sum()))
                d.append(z)
        result+=d
        data=pd.DataFrame(d)
        summary=[]
        for k,r in data.groupby('name'):
            months=r[r.start.dt.day==1]
            assert len(months)==49 and len(r)==1467
            summary.append(dict(name=k,pool=tag,cap=100,n=len(r),median=r.cagr.median(),p05=r.cagr.quantile(.05),
                 p95=r.cagr.quantile(.95),minimum=r.cagr.min(),pass50=int((r.cagr>=.5).sum()),
                 loss=int((r.cagr<=0).sum()),maxdd=r.dd.max(),ruins=r.ruin.sum(),hit=int((r.hit>0).sum()),
                 month_median=months.cagr.median(),month_pass=int((months.cagr>=.5).sum()),
                 month_ruin=months.ruin.sum(),month_hit=int((months.hit>0).sum())))
        for case in ('base','half','joint','joint_funding','min10'):
            with m.changes(fund=case if case=='half' else 'stress' if case=='joint_funding' else 'base'):
                kw=dict(lag=3,mult=2.) if case.startswith('joint') else dict(minorder=10.) if case=='min10' else {}
                for row in summary:
                    for per in ('whole','late'):
                        z=simulate(m,p[row['name']],per,100,**kw)
                        row[case+'_'+per]=z['cagr']
                        if case=='base':
                            for k in ('dd','hit500','ruin','hit2x500'):row[per+'_'+k]=z[k]
        values+=summary
        print('cohort restarts',tag,flush=True)
    a=pd.DataFrame(values)
    a['screen']=((a.base_whole>=.5)&(a.base_late>=.5)&(a.month_median>=.5)&(a.whole_dd<=.35)&
              (a.whole_ruin+a.late_ruin+a.month_ruin==0)&(a.whole_hit500+a.late_hit500+a.month_hit==0)&
              (a.joint_whole>0)&(a.joint_late>0))
    export('pool_daily.csv',a)
    export('pool_daily_paths.csv.gz',result)
if __name__=='__main__':
    m=Book()
    if '--dates' not in sys.argv:hour_comparison(m,hourly_data(m),'--probe' in sys.argv)
    if '--probe' not in sys.argv and '--hours' not in sys.argv:dates(m)
