"""No return search. Reapply the registered tests to each account and compare paired calendars."""
from accounts11 import *
from study11 import blocks

def panel():
    a=read(OUT/'accounts.csv.gz')
    assert not a.duplicated(['name','test','period']).any()
    assert set(a.name)==set(CASES_BY_ID)
    b=a.set_index(['name','period','test'])
    restart=read(OUT/'restarts.csv.gz')
    assert not restart.duplicated(['name','start']).any()
    assert (restart.groupby('name').size()==49).all()
    assert set(restart.name)==set(FAMILY)
    return b,restart

def score(b,monthly):
    summaries=[]
    paired=[]
    for name in FAMILY:
        c=CASES_BY_ID[name]
        m=monthly[monthly.name==name].set_index('start').sort_index()
        assert (m.days==720).all()
        def metric(p,key='cagr',test='base'):return b.loc[(name,p,test),key]
        item=dict(name=name,group=c.family,primary=c.focus)
        for tag in STAGES:
            item[tag]=metric(tag)
            item[tag+'_dd']=metric(tag,'dd')
        for tag in ('whole','late'):
            for test in TESTS:
                if test!='base':item[tag+'_'+test]=metric(tag,'cagr',test)
            for k in ('hourdd','worst','max_short','peak_gross','slack','jump','shock','pair','all_short','outsize',
                      'partial','breach10','miss','gaps','stale','exit1','exit7','exit_sample','exit7_n','exit_one_rate','exit_seven_rate',
                      'leader','leader_positive','leader_net','gross','intraday','signed','turnover','trades','cost','netmean',
                      'price','fund','ratio','opt_base','opt_fund','even_bps','weighted_bps','unfilled','forced','final'):
                if k in b.columns:item[tag+'_'+k]=metric(tag,k)
        item.update(restart=m.cagr.median(),low=m.cagr.min(),p05=m.cagr.quantile(.05),positive=int((m.cagr>0).sum()),
            over50=int((m.cagr>=.5).sum()),over100=int((m.cagr>=1).sum()),maxdd=m.dd.max(),restart_slack=m.slack.min())
        for k in ['shock','pair','all_short','outsize','partial','breach10','gaps','miss','stale']:
            item['restart_'+k]=int((m[k]>0).sum())
        a=[item['whole'],item['late'],item['restart']]
        item.update(pass_return=min(a)>=.50,pass_dd=max(item[k+'_dd'] for k in ['whole','late'])<=.35,
            pass_stress=min(item['whole_joint'],item['late_joint'])>0.,
            pass_leader=all(item[k+'_leader_positive']<=.25 and item[k+'_leader_net']<=.50 for k in ('whole','late')),
            pass_margin=all(item[p+'_'+k]==0 for p in ('whole','late','restart') for k in ['partial','pair','all_short','shock']),
            pass_data=all(item[p+'_'+k]==0 for p in ('whole','late','restart') for k in ('miss','gaps','stale')))
        item['risk']=all(item[k] for k in ('pass_dd','pass_stress','pass_leader','pass_margin','pass_data'))
        item['pass_all']=item['pass_return'] and item['risk']
        for ref in ('C','E','cash80'):
            u=monthly[monthly.name==ref].set_index('start').sort_index()
            x=m.cagr-u.cagr
            y=m.dd-u.dd
            paired.append(dict(name=name,reference=ref,starts=len(m),median=x.median(),wins=int((x>0).sum()),
                reduction=int((y<0).sum()),both=int(((x>0)&(y<0)).sum()),worst=x.min(),best=x.max()))
        summaries.append(item)
    result=pd.DataFrame(summaries).set_index('name')
    for k in ('whole','late','restart','whole_none','late_none'):
        result['edge_'+k]=result[k]-result.loc['C',k]
    result['improves']=(result.filter(regex='^edge_')>0).all(1)&result.pass_all
    return result.reset_index(),paired

def family_boot(a,cases):
    frames=[];delta=[]
    for p in ('whole','late'):
        t=a[a.period==p]
        def mat(key):return t.pivot(index='day',columns='name',values=key).sort_index()
        nav=mat('nav')
        assert nav.notna().all().all()
        n=len(nav)
        prev=nav.shift().fillna(CAP)
        simple=nav/prev-1.
        daily=np.log1p(simple)
        samples=PRIMARY+['C','E','cash80','outside_B','outside_S','outside_L','early_L','earlyNow_L','fast1_B','fast1_L',
                    'fast1_S','fast24_B','slow24_B','slow1_B','mix_outside_B_slots','mix_fast1_B_slots']
        spreads=[(x,k) for k in ('C','cash80','E') for x in samples if k!=x]
        spreads+=[('fast1_B','fast24_B'),('slow1_B','slow24_B'),('earlyNow_L','early_L')]
        spreads+=ListSpreads()
        spreads=list(dict.fromkeys(spreads))
        for col in ('price','cost','fund','gross','signed'):
            assert mat(col).notna().all().all()
        data={col:mat(col) for col in ('price','cost','fund','gross','signed')}
        gain=annual_log(simple)
        e=np.expm1(gain)
        price=data['price']/prev
        sign=data['signed']
        ratio=pd.DataFrame(np.divide(np.log1p(simple),simple,out=np.ones_like(simple),where=simple!=0.),columns=nav.columns,index=nav.index)
        for name,base in spreads:
            r,s=simple[name],simple[base]
            ds=r-s
            tail=s<=s.quantile(.1)
            log_px=365*(price[name]*ratio[name]-price[base]*ratio[base]).mean()
            log_fund=365*((data['fund'][name]/prev[name])*ratio[name]-(data['fund'][base]/prev[base])*ratio[base]).mean()
            assert abs(log_px+log_fund-(gain[name]-gain[base]))<1.e-9
            delta.append(dict(name=name,reference=base,period=p,cagr_gap=e[name]-e[base],
                log_growth=gain[name]-gain[base],log_price=log_px,log_fund=log_fund,
                cost_change=365*((data['cost'][name]/prev[name])*ratio[name]-(data['cost'][base]/prev[base])*ratio[base]).mean(),
                correlation=r.corr(s) if r.std() and s.std() else np.nan,net_change=(sign[name]-sign[base]).mean(),
                gross_change=(data['gross'][name]-data['gross'][base]).mean(),on_weak=ds[tail].mean(),
                positive_on_weak=(ds[tail]>0).mean(),fraction=(ds>0).mean()))
        for length in (30,90):
            rng=np.random.default_rng(SEED+length)
            array=daily.to_numpy()
            prefix=np.vstack([np.zeros((1,array.shape[1])),np.tile(array,(2,1)).cumsum(0)])
            sums=np.zeros((5000,array.shape[1]))
            for off in range(0,n,length):
                t0=rng.integers(0,n,len(sums))
                sums+=prefix[t0+min(n-off,length)]-prefix[t0]
            paths=pd.DataFrame(np.expm1(sums*(365./n)),columns=nav.columns)
            shifts=paths[PRIMARY].sub(paths.C,axis=0)-(e[PRIMARY]-e.C)
            band=np.quantile(np.abs(shifts).max(1),.95)
            for name,base in spreads:
                sims=paths[name]-paths[base];gap=e[name]-e[base]
                lo,hi=np.quantile(sims,[.025,.975])
                corrected=band if base=='C' and name in PRIMARY else np.nan
                frames.append(dict(name=name,reference=base,period=p,block=length,delta=gap,low=lo,high=hi,
                                   lower_family=gap-corrected,upper_family=gap+corrected,p_above=(sims>0).mean()))
    put('comparisons.csv',delta)
    table=pd.DataFrame(frames);put('intervals.csv',table)
    return table

def annual_log(x):return np.log1p(x).mean()*365
def ListSpreads():
    return [(f'{k}{n}_{side}',f'{k}24_{side}') for k in ('fast','slow') for side in 'LSB' for n in (1,4,8)]+[
            (f'fast{n}_{side}',f'vol{n}_{side}') for side in 'LS' for n in CLOCKS]+[
            (f'mix_{k}{n}_{side}',f'mix_{k}24_{side}') for k in ('fast','slow') for side in 'LSB' for n in (1,4,8)]

def clocks(b):
    rows=[];phase=[]
    for period in ('whole','late'):
        for family in ('fast','slow','vol'):
            for interval in CLOCKS:
                for side in ('LS' if family=='vol' else 'LSB'):
                    name=f'{family}{interval}_{side}'
                    r=b.loc[(name,period,'base')]
                    revenue=(r.price+r.cost)
                    rows.append(dict(name=name,period=period,family=family,interval=interval,side=side,
                        cagr=r.cagr,dd=r.dd,hourdd=r.hourdd,days=int(r.days),checks=int(r.days)*24//interval,
                        trades=int(r.trades),entries=int(r.order_events),turn=r.turnover,price_before=revenue,
                        funding=r.fund,cost=r.cost,net=r.final-CAP,exposure=r.intraday,fees=r.weighted_bps,
                        breakeven=r.even_bps,unfilled=r.unfilled,fill_ratio=r.ratio,
                        none=b.loc[(name,period,'none'),'cagr'],joint=b.loc[(name,period,'joint'),'cagr']))
                if family=='fast':
                    names=['fast'+str(interval)+(f'p{offset}' if offset else '')+'_B' for offset in range(interval)]
                    cur=b.xs((period,'base'),level=[1,2]).loc[names]
                    phase.append(dict(period=period,interval=interval,n=len(cur),default=cur.cagr.iloc[0],
                        low=cur.cagr.min(),median=cur.cagr.median(),high=cur.cagr.max(),
                        positive=(cur.cagr>0).sum(),median_turn=cur.turnover.median(),worst_dd=cur.dd.max()))
    put('clocks.csv',rows)
    put('phase.csv',phase)

def main():
    b,m=panel()
    summary,paired=score(b,m);put('paired_restarts.csv',paired)
    a=read(OUT/'nav.csv.gz')
    conf=family_boot(a,CASES)
    summary['confirmed']=False
    for name in PRIMARY:
        test=conf[(conf.reference=='C')&(conf.name==name)]
        assert len(test)==4
        if test.lower_family.min()>0:summary.loc[summary.name==name,'confirmed']=True
    summary['candidate']=summary.improves&summary.confirmed&summary.primary
    put('decision.csv',summary)
    clocks(b)
    verdict=dict(preregistration=PROTOCOL,number=len(CASES),phase_only=len(CASES)-len(FAMILY),primary=PRIMARY,
                tested=len(summary),runs=len(b),monthly=len(m),paths=len(m)+len(b))
    for k in ['pass_return','pass_all','improves','candidate','risk','pass_margin','pass_data']:
        verdict[k]=summary.loc[summary[k],'name'].tolist()
    record('verdict.json',verdict)
    print('candidate',verdict['candidate'])
    print(summary.query('primary or name in ["C","E","cash80"]').iloc[:,:10].to_string(index=False))
if __name__=='__main__':main()
