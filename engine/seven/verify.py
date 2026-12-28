"""Audit the published round-7 summaries using only numpy, pandas and repository files.
This is a check of internal consistency. Recreating orders requires the offline inputs.
"""
from pathlib import Path
import pandas as pd,numpy as np,hashlib,json,sys
ROOT=Path(__file__).resolve().parents[2]
DIR=ROOT/'results/round7'
KEY=['name','cap','period']
PRIORITIES=['core','core_broad','flow','flow_broad','focus','fixed','timing_only','cash_only','positioning','spread','switch',
            'core_14','core_14broad','momentum','trend','reversal','funding','funding_relative','lowvol','bitcoin','bear']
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
def accounting(s):
    x=read('accounting');sk=read('accounting_skipped')
    assert len(x)+len(sk)==105 and not x.duplicated(KEY).any()
    assert x[['error_nav','error_cash','error_fund']].max().max()<1.e-5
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
    print('Ledger paths',len(x),'max NAV deviation',float(x.error_nav.max()))
def transfer_and_timing(s,partial):
    for path,expr in [('data_bridge','stage=="basis_check"'),('pools.csv.gz','pool=="base" and test=="base"'),
                     ('order_limits.csv.gz','condition=="base"'),('weekdays.csv.gz','weekday==0'),('shifts.csv.gz','shift==0')]:
        same_as_base(s,read(path).query(expr))
    assert len(read('pairs'))==53*9
    q=read('venues')
    assert len(q)==1161 and q.period.eq('late').all()
    assert not q.duplicated(KEY+['test','case','source','venue']).any()
    a=read('shifts.csv.gz')
    assert not a.duplicated(KEY+['shift']).any()
    for k,v in a.groupby(KEY):
        assert set(v['shift'])==set(range(157 if k[2]=='post' else 104))
    if partial:return
    sub=read('subsets.csv.gz')
    assert len(sub)==100*19*3*3 and not sub.duplicated(KEY+['pool']).any()
    ref=read('subset_summary').set_index(KEY).sort_index()
    match(ref['median'],sub.groupby(KEY).cagr.median())
    match(ref.pass50,sub.cagr.ge(.5).groupby([sub.name,sub.cap,sub.period]).sum())
    for path in ('data_stress','terminal'):same_as_base(s,read(path).query('case=="standard"'))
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
    source=pd.read_csv(ROOT/'research/data7/checksums_sources.csv',na_filter=False)
    assert ((source['check']=='absent')|source.local.eq(source.published)).all()
    l=read('listing_checks')
    assert not l[['before_listing','after_expiry','stale_at_end']].any().any()
    for side in ['spot','perp']:
        v=info[side]
        assert v['records']==v['original']+v['restored']
        r=read(side+'_resolution')
        assert len(r)==v['confirmed']+v['unresolved'] and (r.source=='uncertain').sum()==v['unresolved']
        assert v['changed']==len(read(side+'_changes'))
        assert v['raw_fills']==r.raw_rows.sum()
        assert v['aggregate_records']==r.trade_rows.sum()
        assert v['minute_records']==r.minute_rows.sum()
    rate=read('rate_crosscheck')
    report=info['funding']['archive_test']
    assert rate.events.sum()==report['active_comparable']
    assert (rate.events-rate.missing).sum()==report['overlap']
    assert rate.differences.sum()==report['different']
    assert len(read('funding_missing'))==report['archive_not_in_panel']
    print('Independent trade file checks',int(checks.shape[0]),'daily samples',len(q),'of 2217')
def extended():
    t=read('hour_scenarios');h=read('hour_ledger')
    a=t.merge(h,on=KEY+['test'],validate='one_to_one',suffixes=['','_ledger'])
    assert len(h)==len(a)>0
    match(a.final,a.final_ledger);match(a.net_fund,a.fund)
    match(a.final,a.cap+a.price_sum+a.recv-a.pay-a.cost_all)
    assert a.error_nav.max()<1.e-5 and a.error_cash.max()<1.e-5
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
def overview(a):
    view=a.reset_index().query('name in @PRIORITIES').set_index(['name','cap'])
    cols=['whole_cagr','whole_dd','late_cagr','late_dd','post_cagr','post_dd','rolling_median','rolling_pass50','whole_hit500',
       'late_hit500','whole_hit2x500','late_hit2x500','joint_whole_cagr','joint_late_cagr','half_late_cagr','debit_late_cagr','min10_late_cagr','screen']
    z=view[cols].copy()
    def add(t,k,label):z[label]=t.set_index(['name','cap'])[k]
    add(read('starts_days'),'median','daily_median')
    add(read('hour_scenarios').query('test=="base" and period=="late"'),'cagr','hourly_late')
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
        forks();decomposition(s);extended();overview(a)
    print('Published table checks passed')
if __name__=='__main__':main('--partial' in sys.argv)
