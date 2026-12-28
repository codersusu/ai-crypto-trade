"""Audit the published round-7 summaries using only numpy, pandas and repository files.
This is a check of internal consistency. Recreating orders requires the offline inputs.
"""
from pathlib import Path
import pandas as pd,numpy as np,hashlib,json,sys
ROOT=Path(__file__).resolve().parents[2]
DIR=ROOT/'results/round7'
KEY=['name','cap','period']
PRIORITIES=['core','core_broad','flow','flow_broad','focus','fixed','timing_only','cash_only','positioning','spread','switch',
            'core_14','core_14broad','momentum','trend','reversal','funding','funding_relative','lowvol','bitcoin','bear',
            'fixed60','equal','focus_flow','fixed_flow']
STYLES=['focus','spread','switch','positioning','timing_only','cash_only']
LEGS=['core','trend','momentum','reversal','funding','lowvol','bitcoin','bear','cash']
def read(name,**kwargs):
    file=name if name.endswith('.gz') else name+'.csv'
    return pd.read_csv(DIR/file,keep_default_na=False,na_values=[''],**kwargs)
def match(a,b):np.testing.assert_allclose(a,b,rtol=1.e-9,atol=1.e-7)
def locked():
    lock=json.loads((DIR/'lock.json').read_text())
    for name,value in lock['programs'].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==value,name
    assert len(lock['plans'])==3
    for date,(n,keys) in lock['plans'].items():
        assert len(keys)==41 and n==len(pd.date_range('2019-01-01',date))
    w=read('budgets').set_index('rule')
    match(w.sum(axis=1),1)
    z=read('signals.csv.gz',parse_dates=['date']).set_index('date')
    assert z.index.equals(pd.date_range('2020-12-01','2026-12-26'))
    assert z.filter(regex='^score_').apply(lambda x:x.between(0,1).all()).all()
    for k in STYLES:
        p=z[[k+'_'+v for v in LEGS]]
        match(p.sum(axis=1),1.)
        assert p.min().min()>=-1.e-10
        assert (p.diff().abs().sum(axis=1)[p.index.dayofweek!=0]<1.e-8).all()
        match(p.shift(2).loc['2021':'2023'].mean(axis=0).values,w.loc[k,LEGS].values)
        if k not in ('spread','switch'):
            assert ((p.iloc[:,1:-1]>1.e-10).sum(axis=1)<=1).all()
    x=read('realized_budgets')
    match(x[LEGS].sum(axis=1),1.)
def arithmetic_checks():
    d=read('signal_check')
    assert d.days.sum()==2190 and d.year.is_unique
    assert d.drop(columns=['year','days']).abs().max().max()<1.e-8
    z=read('calendar_check',parse_dates=['signal','trade'])
    assert z.signal.equals(pd.Series(pd.date_range('2020-12-28','2026-12-26',freq='W-MON')))
    assert (z.trade-z.signal).eq(pd.Timedelta(days=2)).all()
    assert z.max_difference.max()<1.e-10
    r=read('rate_rounding')
    keys=set(read('strategies').name)
    assert set(r.item)==keys|{'r_fee_persist','r_fee_gap'} and r.item.is_unique
    assert r.loc[r.item.isin(keys),'days'].sum()==0
    w=read('windows_days.csv.gz').query('cap==100').set_index(['name','start']).sort_index()
    t=read('tie_starts.csv.gz').rename(columns={'date':'start'}).set_index(['name','start']).sort_index()
    assert t.index.is_unique and len(t)==1467*8
    match(t.new_cagr,w.loc[t.index,'cagr'])
    a=read('tie_changes').set_index('name').sort_index()
    match(a.old_median,t.old_cagr.groupby(level=0).median())
    match(a.new_median,t.new_cagr.groupby(level=0).median())
    match(a.affected,(abs(t.new_cagr-t.old_cagr)>1.e-9).groupby(level=0).sum())
    print('Independent rankings',d.days.sum(),'days and',len(z),'weekly allocations')
def same_as_base(s,d):
    assert not d.duplicated(KEY).any() and len(d)>0
    q=d.merge(s,on=KEY,how='left',validate='one_to_one',suffixes=['','_s'])
    assert q.final_s.notna().all()
    for k in ('cagr','dd','final','fund','trades','ruin'):
        if k in d.columns:match(q[k],q[k+'_s'])
def validate_paths(s):
    lookup=s.set_index(KEY)
    n=0
    for cap in (100,1000,10000):
        paths=read(f'daily_{cap}.csv.gz',parse_dates=['date'])
        assert not paths.duplicated(KEY+['date']).any() and (paths.cap==cap).all()
        assert paths.name.nunique()==(33 if cap==100 else 10)
        for k,r in paths.groupby(KEY):
            a=lookup.loc[k]
            assert len(r)==a.days and pd.DatetimeIndex(r.date).equals(pd.date_range(r.date.min(),r.date.max()))
            nav=np.r_[cap,r.nav.values]
            old=nav[:-1]
            rr=np.divide(np.diff(nav),old,out=np.zeros(len(r)),where=old>0.)
            match(rr,r.ret)
            match(nav[-1],a.final)
            match(1.-(nav/np.maximum.accumulate(nav)).min(),a.dd)
            match(r.fee.sum(),a.cost);match(r.funding.sum(),a.fund)
            match(r.fills.sum(),a.trades);match(r.skip.sum(),a['skip'])
            match(rr.mean()*365.,a.price_year+a.fund_year-a.fee_year)
            match(rr.mean()*np.sqrt(365.)/max(rr.std(),1.e-9),a.sharpe)
            n+=len(r)
    return n
def validate_starts(s,partial):
    for k,q in [('months',49),('days',1467)]:
        raw=read('windows_'+k+'.csv.gz',parse_dates=['start'])
        t=read('starts_'+k)
        assert not raw.duplicated(['name','cap','start']).any()
        assert len(raw)==q*len(t) and t.n.eq(q).all()
        if k=='days' and not partial:assert len(t)==33+2*6
        if k=='months':assert len(t)==99
        w=raw.groupby(['name','cap']).cagr.median()
        match(t.set_index(['name','cap']).sort_index()['median'],w)
        match(t.set_index(['name','cap']).sort_index().pass50,raw.cagr.ge(.5).groupby([raw.name,raw.cap]).sum())
        if k=='months':monthly=raw
        else:
            c=raw.merge(monthly,on=['name','cap','start'],validate='one_to_one',suffixes=['','_m'])
            assert len(c)==len(t)*49
            for field in ['cagr','dd','ruin','hit']:match(c[field],c[field+'_m'])
def decisions(s):
    d=read('decision')
    assert not d.duplicated(['name','cap']).any() and len(d)==99
    z=read('stress.csv.gz')
    assert len(z)==33*3*3*16 and not z.duplicated(KEY+['scenario']).any()
    assert z.query('scenario=="debit"').fund.max()<=1.e-9
    match(z.query('scenario=="none"').fund,0)
    a=d.set_index(['name','cap']).sort_index()
    def series(t,key,period):
        return t[t.period==period].set_index(['name','cap']).sort_index()[key]
    for per in ['whole','late','post']:
        for metric in ['final','cagr','dd','stress','ruin','hit500','hit1131','hit2x500','hitall200','fund','cost','gross']:
            match(a[per+'_'+metric],series(s,metric,per))
        for test in ('joint','half','debit','min10','guard','joint_funding'):
            match(a[test+'_'+per+'_cagr'],series(z[z.scenario==test],'cagr',per))
    start=read('starts_months').set_index(['name','cap']).sort_index()
    match(a.rolling_median,start['median'])
    expected=(a.whole_cagr>=.5)&(a.late_cagr>=.5)&(a.rolling_median>=.5)&(a.whole_dd<=.35)&(a.whole_ruin+a.late_ruin+start.ruin==0)&(a.joint_whole_cagr>0)&(a.joint_late_cagr>0)&(a.whole_hit500+a.late_hit500+start.hit==0)
    assert a.screen.equals(expected)
    t=read('paired')
    assert len(t)==234 and not t.duplicated(KEY+['reference','block']).any()
    pair=t.query('name=="focus" and reference=="fixed" and block==30 and period in ["post","late"]')
    assert len(pair)==6
    match(t.delta,t.point-t.baseline)
    valid=((pair.delta>0)&(pair.dd_delta<=.05)).groupby(pair.cap).all()
    print('Basic account screen',a.index[a.screen].tolist(),'manager comparison by capital',valid.to_dict())
    return a
def check_close(x):
    match(x.exit_value,x.final-x.last_dust-x.last_exit_cost)
    span={'whole':2186,'post':1091,'late':725}
    n=x.period.map(span)
    match(x.exit_cagr,(x.exit_value/x.cap)**(365./n)-1.)
    assert (x.dust_days<=n).all() and (x.no_short_days<=n).all()
    assert (x.short_empty<=x.target_short+1.e-9).all()
    assert (x.short_subminimum<=x.target_short+1.e-9).all()
    assert (x.short_empty_small<=x[['short_empty','short_subminimum']].min(axis=1)+1.e-9).all()
    assert (x.last_dust<=x.final*x.peak_dust_share+1.e-8).all()
def accounting(s):
    x=read('accounting');sk=read('accounting_skipped')
    check_close(x)
    assert len(x)+len(sk)==105 and not x.duplicated(KEY).any()
    assert x[['error_nav','error_cash','error_fund']].max().max()<1.e-5
    assert x.max_participation.max()<=.0002+1.e-10
    assert x.max_fee_rate.max()<=.0036+1.e-10
    assert x.day_proxies.eq(0.).all()
    match(x.net_fund,x.recv-x.pay)
    match(x.recv,x.long_in+x.short_in)
    match(x.pay,x.long_out+x.short_out)
    match(x.price_sum,x.spot_price+x.long_price+x.short_price)
    match(x.final,x.cap+x.price_sum+x.net_fund-x.cost_all)
    z=x.merge(s,on=KEY,how='left',suffixes=['','_s'],validate='one_to_one')
    match(z.final,z.final_s);match(z.net_fund,z.fund)
    match(z.cost_all,z.cost+z.terminal_cost)
    coins=read('by_asset.csv.gz')
    g=coins.groupby(KEY).agg(net=('net','sum'),recv=('credit','sum'),pay=('debit','sum'))
    a=x.set_index(KEY).sort_index()
    match(g.net,a.final-a.index.get_level_values('cap'))
    for col in ['recv','pay']:match(g[col],a[col])
    j=read('attribution.csv.gz')
    change=j.nav-j.groupby(KEY).nav.shift().fillna(j.cap)
    match(change,j.amount+j.credit-j.debit-j.fee)
    check=read('rate_concentration').merge(x,on=KEY,how='inner')
    match(check.total,check.recv)
    match(check.debited,check.pay)
    assert (check.disputed_credit<=check.total+1.e-9).all() and (check.disputed_charge<=check.debited+1.e-9).all()
    print('Ledger paths',len(x),'max NAV deviation',float(x.error_nav.max()))
def transfer_and_timing(s,partial):
    for path,expr in [('data_bridge','stage=="stable_ties"'),('pools.csv.gz','pool=="base" and test=="base"'),
                     ('order_limits.csv.gz','condition=="base"'),('weekdays.csv.gz','weekday==0'),('shifts.csv.gz','shift==0')]:
        same_as_base(s,read(path).query(expr))
    assert len(read('pairs'))==53*9
    q=read('venues')
    assert len(q)==1188 and q.period.eq('late').all()
    assert not q.duplicated(KEY+['test','case','source','venue']).any()
    a=read('shifts.csv.gz')
    assert not a.duplicated(KEY+['shift']).any()
    for k,v in a.groupby(KEY):
        assert set(v['shift'])==set(range(157 if k[2]=='post' else 104))
    if partial:return
    sub=read('subsets.csv.gz')
    assert len(sub)==100*20*3*3 and not sub.duplicated(KEY+['pool']).any()
    ref=read('subset_summary').set_index(KEY).sort_index()
    match(ref['median'],sub.groupby(KEY).cagr.median())
    match(ref.pass50,sub.cagr.ge(.5).groupby([sub.name,sub.cap,sub.period]).sum())
    composition=read('subset_membership')
    assert len(composition)==100 and composition.pool.is_unique
    match(composition.count4,composition[['BTW','EVAA','LAB','SIREN']].sum(axis=1))
    samples=read('subset_concentration')
    match(samples.groupby(KEY).n.sum(),100)
    match(samples.groupby(KEY).pass50.sum(),ref.pass50)
    for label,base,n in [('subset',sub,100),('pool',read('pools.csv.gz'),12)]:
        screen=read(label+'_screens').set_index(['pool','name']).sort_index()
        assert len(screen)==8*n and screen.index.is_unique and screen.cap.eq(100).all()
        windows=read(label+'_restarts.csv.gz',parse_dates=['start'])
        assert not windows.duplicated(['pool','name','start']).any()
        assert pd.DatetimeIndex(sorted(windows.start.unique())).equals(pd.date_range('2021-01-01','2025-01-01',freq='MS'))
        g=windows.groupby(['pool','name'])
        match(g.size(),49)
        match(screen.rolling_median,g.cagr.median())
        match(screen.rolling_hit,g.hit.apply(lambda x:(x>0).sum()))
        match(screen.rolling_ruin,g.ruin.sum())
        for per in ('whole','late'):
            cmp=base[(base.test=='base')&(base.cap==100)&(base.period==per)].set_index(['pool','name']).loc[screen.index]
            for name in ['cagr','dd','ruin','hit500','hit2x500']:match(screen[per+'_'+name],cmp[name])
        assert screen.screen.equals(screen.return_test&screen.survival_test&screen.friction_test)
        if label=='pool':
            primary=read('decision').query('cap==100').set_index('name').loc[screen.loc['base'].index]
            for col in ['screen','rolling_median','joint_whole_cagr','half_late_cagr','debit_late_cagr']:
                match(screen.loc['base'][col],primary[col])
        else:
            checks=read('subset_gates').set_index('name').sort_index()
            match(checks.screen,screen.groupby(level='name').screen.sum())
    for path in ('data_stress','terminal'):same_as_base(s,read(path).query('case=="standard"'))
def capacity_checks():
    d=read('pool_daily_paths.csv.gz',parse_dates=['start'])
    k=['pool','name','cap']
    assert len(d)==6*8*1467 and not d.duplicated(k+['start']).any()
    b=read('pool_daily').set_index(k).sort_index()
    assert b.index.is_unique and len(b)==48
    r=d.groupby(k)
    m=d[d.start.dt.day==1].groupby(k)
    match(r.size(),1467)
    match(m.size(),49)
    match(r.cagr.median(),b['median'])
    match(m.cagr.median(),b.month_median)
    match(r.dd.max(),b.maxdd)
    match(r.hit.apply(lambda x:(x>0).sum()),b.hit)
    expected=(b.base_whole>=.5)&(b.base_late>=.5)&(b.month_median>=.5)&(b.whole_dd<=.35)&(
        b.whole_ruin+b.late_ruin+b.month_ruin==0)&(b.whole_hit500+b.late_hit500+b.month_hit==0)&(
        b.joint_whole>0)&(b.joint_late>0)
    assert expected.equals(b.screen)
    a=read('pool_screens').set_index(k).sort_index()
    ix=a.index.intersection(b.index)
    assert len(ix)==32
    for t,u in [('screen','screen'),('base_whole','whole_cagr'),('base_late','late_cagr'),
             ('month_median','rolling_median'),('half_late','half_late_cagr')]:
        match(b.loc[ix,t],a.loc[ix,u])
    h=read('pool_hours')
    assert len(h)==96 and not h.duplicated(k+['period']).any()
    assert h.max_participation.max()<=.0002+1.e-10 and h.max_hour_ratio.max()<=.0001+1.e-10
    base=read('hour_scenarios').query('test=="base" and cap==100 and period in ["whole","late"]')
    overlap=h[h.pool.eq('base')].merge(base,on=KEY,validate='one_to_one',suffixes=['','_main'])
    assert len(overlap)>=12
    for key in ['cagr','final','dd','fund','trades','cost']:match(overlap[key],overlap[key+'_main'])
    print('Pool restarts',len(d),'follow-up hours cases',len(h),'missing marks',h.uncovered.sum(),'missing orders',h.miss.sum())
def forks():
    d=read('forks.csv.gz',parse_dates=['signal','first_trade'])
    w=read('fork_weeks.csv.gz',parse_dates=['signal'])
    h=read('fork_decisions')
    cols=['cap','period','signal']
    keys=['cap','period','date']
    assert not d.duplicated(cols+['candidate']).any() and not w.duplicated(cols).any()
    assert (d.first_trade-d.signal).dt.days.eq(2).all() and d.signal.dt.dayofweek.eq(0).all()
    assert w.groupby(['cap','period']).size().unstack().eq({'whole':311,'post':155,'late':103}).all().all()
    match(d.ret,d.finish/d.start-1.)
    signals=read('signals.csv.gz',parse_dates=['date']).set_index('date')
    for k in LEGS[1:-1]:
        sel=d[d.candidate==k]
        assert signals.loc[sel.signal,'possible_'+k].all()
        match(sel.score,signals.loc[sel.signal,'score_'+k])
        assert len(sel)==signals.loc[w.signal,'possible_'+k].sum()
    chosen=d[d.choice==d.candidate].copy()
    assert len(chosen)==len(w)
    allpaths=pd.concat([read('daily_'+str(cap)+'.csv.gz',parse_dates=['date']).query('name=="focus"') for cap in [100,1000,10000]])
    allpaths['prior']=allpaths.groupby(['cap','period']).nav.shift().fillna(allpaths.cap)
    index=allpaths.set_index(keys)
    assert index.index.is_unique
    for n,key,field in [(0,'start','prior'),(6,'finish','nav')]:
        ix=pd.MultiIndex.from_frame(chosen.assign(date=chosen.first_trade+pd.Timedelta(days=n))[keys])
        match(chosen[key],index.loc[ix,field])
    w=w.set_index(cols).sort_index()
    base=d.pivot(index=cols,columns='candidate',values='ret')
    match(w.observed,chosen.set_index(cols).sort_index().ret)
    match(w.vs_stay,w.observed-base.core)
    match(w.vs_cash,w.observed-base.cash)
    match(w.cash_effect,w.observed-base.no_reserve)
    match(w.vs_random,w.observed-base[LEGS[1:-1]].mean(axis=1))
    a=w[w.choice!='core'].groupby(level=['cap','period'])
    def report(df):
        x=df.set_index(['cap','period']).sort_index()
        match(x.n,a.size())
        match(x.win_stay,a.vs_stay.apply(lambda z:(z>1.e-10).sum()))
        match(x.vs_stay,a.vs_stay.mean())
    report(h.query('choice=="used"'))
    for _,q in read('fork_blocks').groupby(['metric','weeks']):
        k=q.metric.iloc[0]
        match(q.set_index(['cap','period']).sort_index()['mean'],a[k].mean())
    split=read('switch_parts').set_index(['cap','period']).sort_index()
    match(split.n,a.size())
    match(split.vs_core,a.vs_stay.mean())
    match(split.vs_cash,a.vs_cash.mean())
    match(split.withdraw+split.vs_cash,split.vs_core)
    ratings=read('suitability')
    assert not ratings.duplicated(KEY+['group']).any()
    match(ratings.vs_core,ratings.withdraw+ratings.vs_cash)
    bychoice=ratings[ratings.group=='chosen'].groupby(['cap','period'])
    match(bychoice.n.sum(),a.size())
    match(bychoice.win_core.sum(),a.vs_stay.apply(lambda z:(z>1.e-10).sum()))
    bystate=ratings[ratings.group.str.startswith('market_')].groupby(KEY)
    available=ratings[ratings.group=='available'].set_index(KEY).sort_index()
    match(bystate.n.sum(),available.n)
    match(bystate.selected.sum(),available.selected)
    print('One-week branches',len(d),'replayed weeks',len(w))
def decomposition(s):
    a=read('breadth_attribution')
    assert len(a)==108 and not a.duplicated(KEY+['case']).any()
    b=a[a.case.isin(['base','four_spot'])].copy()
    b.loc[b.case=='four_spot','name']+='_broad'
    same_as_base(s,b)
    d=read('breadth_starts.csv.gz',parse_dates=['date'])
    w=read('windows_days.csv.gz',parse_dates=['start'])
    w=w[w.cap==100].set_index(['name','start']).sort_index()
    assert d.groupby('name').size().eq(1467).all() and len(d)==12*1467
    for k in ['core','flow']:
        for rule,target in [('base',k),('four_spot',k+'_broad')]:
            t=d[d.name==k+'__'+rule].set_index('date').sort_index()
            z=w.loc[target]
            assert z.index.equals(t.index)
            for f in ['cagr','dd','hit','ruin']:match(t[f],z[f])
    sr=read('breadth_stress')
    assert len(sr)==144
    aa=a[a.cap==100].copy()
    aa['name']=aa.name+'__'+aa.case
    same_as_base(aa,sr[sr.test=='reference'])
def data_controls(info):
    checks=read('controls')
    assert checks.groupby('side').size().to_dict()=={'perp':72,'spot':72}
    checks=read('daily_checks')
    q=checks[checks.selection=='daily']
    assert not q.date.duplicated().any()
    home=ROOT/'research/data7'
    source=pd.concat([pd.read_csv(home/f,na_filter=False) for f in ['checksums_sources.csv','outage_checksums_sources.csv']]).drop_duplicates()
    assert ((source['check']=='absent')|source.local.eq(source.published)).all()
    assert source.url.is_unique
    index=pd.read_csv(home/'download_index.csv.gz',na_filter=False)
    unique=index[['url','sha256']].drop_duplicates()
    lookup=set(zip(unique.url,unique.sha256))
    for r in source.itertuples():
        assert (r.url,r.sha256) in lookup and (r.url.removesuffix('.CHECKSUM'),r.local) in lookup
    gap=read('minute_evidence')
    outage=gap[gap.day=='2024-10-28']
    assert len(outage)==298 and outage.additional_fills.sum()==3266853 and outage.supports_fills.all()
    assert not gap.duplicated(['symbol','time']).any()
    z=read('empty_hours')
    assert not z.query('side=="perp" and date=="2024-10-28" and hour==20 and included==297 and proportion==1').empty
    l=read('listing_checks')
    assert not l[['before_listing','after_expiry','stale_at_end']].any().any()
    for side in ['spot','perp']:
        v=info[side]
        assert v['records']==v['original']+v['restored']
        r=read(side+'_resolution')
        assert len(r)==v['confirmed']+v['unresolved'] and (r.source=='uncertain').sum()==v['unresolved']
        assert v['changed']==len(read(side+'_changes'))
        assert not r.loc[r.shorter_tape,'source'].str.startswith('trades').any()
        assert v['raw_fills']==r.raw_rows.sum()
        assert v['aggregate_records']==r.trade_rows.sum()
        assert v['minute_records']==r.minute_rows.sum()
    rate=read('rate_crosscheck')
    report=info['funding']['archive_test']
    assert rate.events.sum()==report['active_comparable']
    assert (rate.events-rate.missing).sum()==report['overlap']
    assert rate.differences.sum()==report['different']
    assert len(read('funding_missing'))==report['archive_not_in_panel']
    assert len(read('daily_mark_fallback'))==info['funding']['proxy_day']
    assert len(read('proxy_decisions'))==info['funding']['disputed_prices']
    assert len(read('proxy_timing'))==info['funding']['proxy_day']
    last=read('tail_rates')
    assert last.records.sum()+report['primary_events']==sum(read('settlement_quality').query('restored==0 and year>=2021').records)
    assert last.missing.sum()==last.rate_error.sum()==last.price_error.sum()==0
    extreme=read('extreme_minutes')
    assert (extreme['match']+extreme.unknown==extreme.events).all()
    bad=read('extreme_differences')
    assert not bad.duplicated(['symbol','utc']).any()
    assert (bad.outside&~bad.prior_backs).sum()==extreme.unexplained.sum()
    assert bad.unknown.sum()==extreme.unknown.sum()==0
    assert extreme[extreme.high_rate].events.sum()==report['large']+last.large.sum()
    evidence=read('perp_resolution')
    x=evidence[evidence.date=='2024-10-28']
    assert len(x)==298 and x.minute_support.all() and x.source.str.startswith('trades').all()
    sessions=read('session_review')
    assert not sessions.duplicated(['side','kind','symbol','date']).any()
    marked=sessions.kind=='markPriceKlines'
    assert sessions.loc[marked,'agree'].eq(24).all()
    spot=sessions[sessions.verified_halt.eq(True)]
    assert spot.raw_count.gt(0.).all() and spot.raw_units_02.eq(0.).all()
    assert sessions.loc[sessions.recover.eq(True),'agree'].eq(24).all()
    print('Exchange checksum matches',int(source.check.eq('matched').sum()),'of',len(source))
    print('Independent trade file checks',int(checks.shape[0]),'daily samples',len(q),'of 2217')
def hour_days(h):
    a=read('hour_risk_days.csv.gz',parse_dates=['date'])
    assert not a.duplicated(KEY+['test','date']).any()
    assert a.cap.eq(100).all() and a.test.eq('base').all()
    x=h[h.cap.eq(100)&h.test.eq('base')].set_index(KEY).sort_index()
    z=a.groupby(KEY)
    match(z.nav.last(),x.final)
    match(z.net_rate.sum(),x.net_fund)
    match(z.cost.sum(),x.cost_all-x.terminal_cost)
    match(z.active_hours.sum(),x.active_hours)
    match(z.shock500.sum(),x.shock500)
    match(z.breach.sum(),x.partial_breach)
    match(z.breach10.sum(),x.breach10)
    for k,v in [('shock500','shock_days500'),('shock1131','shock_days1131'),
                ('shock_pair','shock_pair_days'),('shock_all','shock_all_days')]:
        match(z[k].apply(lambda s:(s>0).sum()),x[v])
    match(z.min_room.min(),x.min_partial)
    match(z.jump_limit.min(),x.jump_limit)
    match(a.day_ret,a.nav/z.nav.shift().fillna(a.cap)-1.)
    for k,d in z:
        assert pd.DatetimeIndex(d.date).equals(pd.date_range(d.date.min(),d.date.max()))
def extended():
    t=read('hour_scenarios');h=read('hour_ledger')
    check_close(h)
    hour_days(h)
    a=t.merge(h,on=KEY+['test'],validate='one_to_one',suffixes=['','_ledger'])
    assert len(h)==len(a)>0
    match(a.final,a.final_ledger);match(a.net_fund,a.fund)
    match(a.final,a.cap+a.price_sum+a.recv-a.pay-a.cost_all)
    assert a.error_nav.max()<1.e-5 and a.error_cash.max()<1.e-5
    assert h.max_participation.max()<=.0002+1.e-10 and h.max_hour_ratio.max()<=.0001+1.e-10
    assert h.max_fee_rate.max()<=.0072+1.e-10 and h.day_proxies.eq(0.).all()
    assert (h.min_partial<=h.min_slack+1.e-7).all()
    assert (h.breach_hours<=h.partial_breach).all()
    print('Hours',len(t),'reconstructed',len(h),'missing fill attempts',int(t.miss.sum()),'missing mark cells',int(h.uncovered.sum()))
    info=json.loads((DIR/'quality.json').read_text())
    data_controls(info)
    src=read('source_counts')
    assert (src.attempts>=src.found).all()
    assert info['perp']['original']==598500 and info['funding']['original']==2802937
    f=read('settlement_quality')
    assert (f.records==f.direct+f.proxy_hour+f.proxy_day).all()
    assert f.records.sum()==info['funding']['active_records']
    y=read('proxy_accuracy')
    assert (y.match<=y.n).all() and y.n.sum()==f.records.sum()
    print('Data audit',int(src.found.sum()),'source entries,',int(f.records.sum()),'active settlements')
def numerical_controls(s):
    results=read('close_precision')
    assert not results.duplicated(KEY+['test']).any()
    match(results.difference,results.final-results.old_final)
    match(results.delta_cagr,results.cagr-results.old_cagr)
    hours=read('hour_scenarios')
    orders=read('order_limits.csv.gz')
    orders=orders[orders.condition.isin(['no_lot','frictional_fractional'])]
    expected=pd.concat([s.assign(test='daily'),hours.assign(test='hour_'+hours.test),orders.assign(test=orders.condition)])
    for metric in ['final','cagr','dd','trades','skip','ruin','hit500']:
        q=results.set_index(KEY+['test']).sort_index()
        r=expected.set_index(KEY+['test']).sort_index()
        assert q.index.equals(r.index)
        match(q[metric],r[metric])
    trace=read('conflict_trace')
    assert len(trace)==18 and not trace.duplicated(['period','cap','orders']).any()
    stress=read('data_stress').query('name=="focus"')
    check=trace[trace.orders=='base'].set_index(['cap','period']).sort_index()
    for k in ['standard','unresolved']:
        match(check[k],stress[stress['case']==k].set_index(['cap','period']).sort_index().cagr)
    days=trace.period.map({'whole':2186,'post':1091,'late':725})
    match(trace.log_gap_to_last+trace.log_gap_after,days/365.*(np.log1p(trace.unresolved)-np.log1p(trace.standard)))
    paths=read('conflict_paths.csv.gz',parse_dates=['date','signal'])
    match(paths.log_gap,np.log(paths.unresolved/paths.standard))
    for k,v in paths.groupby('orders'):
        t=trace[(trace.orders==k)&(trace.period=='late')&(trace.cap==100)].iloc[0]
        assert len(v)==725 and (v.date-v.signal).eq(pd.Timedelta(days=2)).all()
        assert (v.target_l1>1.e-9).sum()==t.different_target_days
        assert (v.allocation_l1>1.e-10).sum()==t.different_allocation_days
        match(v.unresolved.iloc[-1]-v.standard.iloc[-1],t.nav_difference_at_end)
    print('Checked close-quantity controls',len(results),'and data impact pairs',len(trace))
def overview(a):
    view=a.reset_index().query('name in @PRIORITIES').set_index(['name','cap'])
    cols=['whole_cagr','whole_dd','late_cagr','late_dd','post_cagr','post_dd','rolling_median','rolling_pass50','whole_hit500',
       'late_hit500','whole_hit2x500','late_hit2x500','joint_whole_cagr','joint_late_cagr','half_late_cagr','debit_late_cagr','min10_late_cagr','screen']
    z=view[cols].copy()
    def add(t,k,label):z[label]=t.set_index(['name','cap'])[k]
    add(read('starts_days'),'median','daily_median')
    add(read('hour_scenarios').query('test=="base" and period=="late"'),'cagr','hourly_late')
    add(read('hour_scenarios').query('test=="base" and period=="whole"'),'cagr','hourly_whole')
    add(read('hour_scenarios').query('test=="joint" and period=="late"'),'cagr','hourly_joint_late')
    add(read('hour_ledger').query('test=="base" and period=="whole"'),'shock_pair_days','hourly_pair_shock_days')
    add(read('pools.csv.gz').query('pool=="exclude4" and test=="base" and period=="late"'),'cagr','exclude4_late')
    add(read('subset_summary').query('period=="late"'),'median','subsets_late')
    add(read('accounting').query('period=="late"'),'actual_short','actual_short_late')
    z=z.reset_index()
    z['order']=z.name.map({v:i for i,v in enumerate(PRIORITIES)})
    z.sort_values(['cap','order']).drop(columns='order').to_csv(DIR/'review.csv',index=False)
def main(partial=False):
    locked()
    s=read('strategies')
    assert len(s)==33*3*8 and not s.duplicated(KEY).any()
    match(s.cagr,(s.final/s.cap)**(365./s.days)-1.)
    print('Checked daily values',validate_paths(s),flush=True)
    validate_starts(s,partial)
    a=decisions(s)
    accounting(s)
    transfer_and_timing(s,partial)
    if not partial:
        arithmetic_checks();capacity_checks();forks();decomposition(s);extended();numerical_controls(s);overview(a)
    print('Published table checks passed')
if __name__=='__main__':main('--partial' in sys.argv)
