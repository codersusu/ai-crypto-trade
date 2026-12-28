"""Cross-check published evidence from a clean GitHub checkout. No market data or network."""
from pathlib import Path
import json
import hashlib
import sys
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/round9'
EVIDENCE=ROOT/'research/data9'
CAP=1000.
START='2021-01-01'
END='2026-12-26'
PRIMARY='hot_guard'
TAGS=['name','period','fund','test']
POOLS='core matched hot positive negative replace liquid42 wide72 middle fast young history both'.split()
RULES='open limit veto guard'.split()
LOCKED={p+'_'+r for p in POOLS for r in RULES}


def read(name,root=OUT):
    if '.' not in name:
        name+='.csv'
    return pd.read_csv(root/name,keep_default_na=False,na_values=[''],float_precision='round_trip')


def obj(name):
    return json.loads((OUT/(name+'.json')).read_text())


def same(a,b,tol=1.e-8):
    np.testing.assert_allclose(a,b,rtol=1.e-10,atol=tol,equal_nan=False)


def check_digest(which):
    seen=set()
    for line in (EVIDENCE/(which+'.sha256')).read_text().splitlines():
        expected,name=line.split('  ',1)
        p=ROOT/name
        assert p.is_file() and p.resolve().is_relative_to(ROOT) and name not in seen
        with p.open('rb') as f:
            assert hashlib.file_digest(f,'sha256').hexdigest()==expected,name
        seen.add(name)
    if which=='outputs':
        assert all(Path(name).parent==OUT.relative_to(ROOT) for name in seen)
        assert any(name.endswith('/pools.html') for name in seen)
        assert not {f.name for f in OUT.iterdir() if f.is_file() and f.suffix in ('.csv','.gz','.json','.html')}-{
                        Path(name).name for name in seen}
    print(which,'SHA-256',len(seen))


def membership():
    lock=obj('lock')
    assert lock['preregistration']=='b233514202837c708c00f5e6142e5903c8ddfc7e'
    assert len(lock['target'])==len(lock['delay'])==64
    assert len(lock['pools'])==19 and lock['with_history']==692
    assert [z['cut'] for z in lock['cut_checks']]==['2023-12-31','2024-12-31','2025-12-31']
    for z in lock['cut_checks']:
        assert z['pool_checks']==19 and z['plans']==128
        assert z['days']==z['protected_targets']+1==z['delayed_protected']+2
    table=read('admissions.csv.gz')
    assert not table.duplicated(['signal','rank']).any()
    assert not table.duplicated(['signal','symbol']).any()
    assert ((pd.to_datetime(table.execution)-pd.to_datetime(table.signal)).dt.days==2).all()
    assert table.flow14.between(-1,1).all() and (table.median30>=5.e6).all()
    assert np.array_equal(table.execution.unique(),pd.date_range(START,END).strftime('%Y-%m-%d'))
    d=table.groupby('signal',sort=False)
    assert np.array_equal(d.cumcount()+1,table['rank'])
    assert (d.median30.diff().dropna()<=0.).all()
    n=d.size()
    assert n.min()>=36 and n.max()==72
    core=table['rank']<=36
    outer=~core
    hot=table.positive|table.negative
    def first6(flag):
        return flag&(flag.groupby(table.signal).cumsum()<=6)
    for k,signal in [('hot',hot),('negative',table.negative),('positive',table.positive)]:
        expected=core|first6(outer&signal)
        np.testing.assert_array_equal(expected,table['in_'+k])
    count=(table.in_hot&outer).groupby(table.signal).transform('sum')
    np.testing.assert_array_equal(table['rank']<=36+count,table.in_matched)
    # The remaining slots first accept high settlements, then fall back to liquidity.
    top30=table['rank']<=30
    fee=first6(~top30&hot)
    left=6-fee.groupby(table.signal).transform('sum')
    normal=~top30&~hot
    fallback=normal&(normal.groupby(table.signal).cumsum()<=left)
    np.testing.assert_array_equal(top30|fee|fallback,table.in_replace)
    assert (d.in_replace.sum()==36).all()
    for k,qualified in [('history',outer),('both',outer&hot)]:
        use=table[qualified&(table.prior>0.)].sort_values(['signal','prior','rank'],ascending=[True,False,True])
        pos=use.groupby('signal').head(6).index
        np.testing.assert_array_equal(core|table.index.isin(pos),table['in_'+k])
    meta=read('pool_info').query('period=="whole"').set_index('pool')
    for k in ('hot','matched','positive','negative','both','history','replace'):
        assert meta.loc[k,'extra']==int((table['in_'+k]&outer).sum())
    assert meta.loc['hot','extra']==meta.loc['matched','extra']
    assert read('execution_gaps').empty
    print('admissions',len(table),'signal dates',len(n),'replacement slots',int(meta.loc['replace','extra']))


def accounting():
    a=read('accounts.csv.gz')
    assert len(a)==4044 and not a.duplicated(TAGS+['path']).any()
    assert not a[['ruin','miss']].to_numpy().any()
    same(np.power(a.final/CAP,365./a.days)-1.,a.cagr)
    assert (a.both+a.one+a['empty']==a.days).all()
    assert (a['skip']==a.min_cut+a.min_add+a.reject_session+a.missing_open+a.miss).all()
    same(a.loc[a.fund=='none','net_funding'],0.)
    assert (a.loc[a.fund=='debit','net_funding']<=0.).all()
    ref=a[a.path=='hourly'].set_index(TAGS).sort_index()
    nav=read('nav.csv.gz')
    for k,g in nav.groupby(TAGS):
        row=ref.loc[k]
        v=np.r_[CAP,g.nav]
        assert len(g)==row.days and g.date.is_monotonic_increasing and g.date.is_unique
        same(v[-1],row.final)
        same(np.max(1.-v/np.maximum.accumulate(v)),row.dd)
    checks=read('execution.csv.gz')
    assert len(checks)==1131 and not checks.duplicated(TAGS).any()
    assert checks.nav_error.max()<2.e-6 and checks.cash_error.max()<1.e-5
    assert checks.rate_error.max()<2.e-6 and checks.max_hour_ratio.max()<=.00010000001
    assert not checks.outside_trade_bar.any()
    truth=ref.loc[pd.MultiIndex.from_frame(checks[TAGS])]
    same(checks.net_cash+CAP,truth.final)
    same(checks.gross_price+checks.received-checks.paid-checks.fee_sum-checks.penalty,checks.net_cash)
    same(checks.received-checks.paid,truth.net_funding)
    same(checks.orders,truth.trades+truth.forced)
    oracle=read('reference')
    assert len(oracle)==180 and oracle.max_error.max()<1.e-6 and oracle.max_lots.max()<.0001
    edge=read('boundary')
    assert (edge.open_price*edge.quantity.abs()<edge.minimum).all()
    assert (edge.fill_price*edge.quantity.abs()>=edge.minimum).all()
    r8=read('decision',ROOT/'results/round8').query('mode=="raw" and cap==1000 and name=="day_all_old"').iloc[0]
    for period in ('whole','late'):
        account=ref.loc['r8_open',period,'base','ordinary']
        same(account.cagr,r8[period+'_cagr'])
        same(account.dd,r8[period+'_dd'])
    print('historical paths',len(a),'independent fills',int(oracle.fills.sum()))
    return ref


def attribution(ref):
    z=read('attribution.csv.gz').set_index(TAGS)
    assert z.index.is_unique
    same(z.final,ref.loc[z.index,'final'])
    same(z.net,z.final-CAP)
    same(z.log_net,np.log1p(z.cagr))
    same(z.log_income+z.log_price_after,z.log_net)
    same(z.log_long_net+z.log_short_net,z.log_net)
    bands=read('fee_bands.csv.gz').groupby(TAGS)
    same(bands.log_income.sum().loc[z.index],z.log_income)
    same(bands.events.sum().loc[z.index],z.events)
    coins=read('by_asset.csv.gz')
    assert not coins.symbol.str.endswith('@').any()
    for k,g in coins.groupby(TAGS):
        row=z.loc[k]
        assert g.symbol.is_unique and g.log_net.is_monotonic_decreasing
        assert row.leader==g.iloc[0].symbol
        same(g.log_net.sum(),row.log_net)
        same(g.net.sum(),row.net)
        same(g.log_price_after.sum(),row.log_price_after)
        same(g.log_income.sum(),row.log_income)
        same(g.log_net.iloc[0]/g.log_net.clip(lower=0.).sum(),row.leader_positive)
        same(g.log_net.iloc[0]/row.log_net,row.leader_net)
    annual=read('by_year')
    for k,g in annual.groupby(TAGS):
        assert len(g)==6 and g.days.sum()==2186
        same(np.prod(1.+g.realized),z.loc[k].final/CAP)
        same(g.log_price_after+g.log_fund,np.log1p(g.realized))
    origins=read('origin_summary')
    for (name,period),x in origins.groupby(['name','period']):
        row=z.loc[name,period,'base','ordinary']
        same(x.net.sum(),row.net)
        same(x.log_net.sum(),row.log_net)
    effects=read('mechanism')
    same(effects.net_added,effects.net_long+effects.net_short)
    same(effects.net_added+effects.net_shared_change,effects.net_difference)
    same(effects.price_after_difference+effects.fund_difference,effects.net_difference)
    over=read('increment_by_asset.csv.gz').groupby(['name','period']).delta.sum()
    same(over.loc[pd.MultiIndex.from_frame(effects[['name','period']])],effects.net_difference)
    print('contract-period contribution rows',len(coins),'analysed accounts',len(z))

def restarts():
    data=read('restarts.csv.gz')
    assert len(data)==64*3*1467 and not data.duplicated(['name','fund','start']).any()
    assert not data[['ruin','miss']].to_numpy().any()
    d=pd.to_datetime(data.start)
    np.testing.assert_array_equal((pd.to_datetime(data.end)-d).dt.days,719)
    np.testing.assert_array_equal(data.monthly,d.dt.is_month_start&(d<='2025-01-01'))
    summary=read('start_summary').set_index(['name','fund','freq'])
    compare=read('start_contrasts.csv.gz')
    monthly=data[data.monthly]
    for label,frame in [('monthly',monthly),('daily',data)]:
        n=49 if label=='monthly' else 1467
        ref=summary.xs(label,level='freq')
        by=frame.groupby(['name','fund'])
        assert by.size().eq(n).all()
        same(by.cagr.median().loc[ref.index],ref['median'])
        same(by.dd.max().loc[ref.index],ref.maxdd)
        same(by.cagr.apply(lambda x:(x>=.5).mean()).loc[ref.index],ref.reached)
        for fund,v in frame.groupby('fund'):
            a=v.pivot(index='start',columns='name',values='cagr')
            b=v.pivot(index='start',columns='name',values='dd')
            for r in compare[(compare.freq==label)&(compare.fund==fund)].itertuples():
                passed=a[r.left]>a[r.right]
                safer=b[r.left]<b[r.right]
                assert r.count==n and r.wins==passed.sum() and r.safer==safer.sum()
                assert r.better_both==(passed&safer).sum()
    risk=read('monthly_risk.csv.gz')
    joined=risk.merge(monthly[monthly.fund=='base'],on=['name','start','end'],suffixes=['','_x'],validate='one_to_one')
    assert len(joined)==len(risk)==64*49 and risk.uncovered.sum()==risk.partial_breach.sum()==0
    same(joined.cagr,joined.cagr_x)
    same(joined.dd,joined.dd_x)
    totals=read('monthly_risk_summary').set_index('name')
    for name,g in risk.groupby('name'):
        for field,destination in [('shock_days500','single'),('shock_pair_days','pair'),('shock_all_days','all_short')]:
            assert (g[field]>0).sum()==totals.loc[name,destination]
    print('rolling cash starts',len(data),'monthly hourly checks',len(risk))
    return summary


def risk_checks():
    r=read('risk.csv.gz')
    assert len(r)==1131 and not r.duplicated(TAGS).any()
    assert (r.uncovered==0).all() and (r.min_partial>0.).all() and (r.partial_breach==0).all()
    assert ((r.jump_limit<=5)==(r.shock_days500>0)).all()
    study=read('margin_paths.csv.gz')
    index=r.set_index(TAGS)
    for k,g in study.groupby(TAGS):
        a=index.loc[k]
        same(g.slack.min(),a.min_partial)
        same(g.jump_limit.min(),a.jump_limit)
        assert (g.hitpair>0).sum()==a.shock_pair_days and (g.hitall>0).sum()==a.shock_all_days
    exit=read('closeout.csv.gz')
    assert not exit[['unwind_miss','all_missing','once_missing','all_forced']].to_numpy().any()
    same(exit.drain_final,exit.once_nav)
    assert (exit.all_adverse<=exit.all_nav+1.e-6).all() and (exit.all_residual<=exit.residual+1.e-6).all()
    u=read('single_exit')
    assert (u.partial+u.can_exit==u.short_cells).all()
    tails=read('retry_hours')
    assert len(tails)==u[u.name.str.endswith(('_guard','_veto'))&(u.condition=='negative')].partial.sum()
    assert (np.diff(tails[['after_one','left_3','left_6','left_12','left_23']].values,axis=1)<=1.e-6).all()
    np.testing.assert_array_equal(tails.left_23==0,tails.by_hour_end>0)
    coverage=obj('coverage')
    assert coverage['hours']==coverage['held']*24 and coverage['trade_pairs_missing']==coverage['daily_fallback']==0
    f=read('settlement_flags')
    raw=read('flag_review',EVIDENCE)
    t=f.merge(raw,on=['symbol','date','hour'],suffixes=['','_api'],validate='one_to_one')
    assert len(t)==len(raw)==len(f)==coverage['outside']
    same(t.mark,t.mark_api)
    same(t.rate,t.rate_api)
    assert (f.estimate==0).all()
    observed=read('absence_review',EVIDENCE)
    gaps=read('open_absences.csv.gz')
    assert set(zip(gaps.symbol.str[2:].str.rstrip('@'),gaps.session))==set(zip(observed.symbol,observed.date))
    assert observed.trades.sum()==0
    assert (read('settlement_impact').daily_fallback==0).all()
    print('intraday risk',len(r),'wind-down checks',len(exit),'unfilled short alerts',len(tails))


def events():
    pairs=read('event_pairs')
    raw=read('outer_events.csv.gz')
    assert (raw.entry>raw.signal).all() and not raw.duplicated(['entry','symbol','horizon']).any()
    assert not raw.group.isin(['ordinary']).any()
    assert (pd.to_datetime(raw.entry)+pd.to_timedelta(raw.horizon,unit='D')<=pd.Timestamp(END)).all()
    same(raw.price+raw.fund,raw.net)
    for r in pairs[pairs.tier=='outer'].itertuples():
        g=raw[(raw.side==r.side)&(raw.horizon==r.horizon)]
        if r.period=='late':
            g=g[g.entry>='2025-01-01']
        if 'first' in r.sample:
            g=g[g['first']]
        if 'selected' in r.sample:
            g=g[g.picked]
        if r.group!='all':
            g=g[g.group==r.group]
        assert len(g)==r.n
        z=g[g.paired]
        assert len(z)==r.pairs and z.signal.nunique()==r.dates
        for key in ('price','fund','net','jump50'):
            same(z[key].mean(),getattr(r,key))
            same(z['diff_'+key].mean(),getattr(r,key+'_gap'))
            same((z[key]-z['diff_'+key]).mean(),getattr(r,key+'_control'))
    random=read('random.csv.gz')
    assert len(random)==199*6 and not random.duplicated(['period','fund','draw']).any()
    for r in read('random_summary').itertuples():
        g=random[(random.period==r.period)&(random.fund==r.fund)]
        assert len(g)==199
        same(g.cagr.median(),r.median)
        assert ((g.cagr>r.hot)&(g.dd<r.dd)).sum()==r.better_both
    print('paired event reviews',len(pairs),'placebo paths',len(random))


def decisions(ref,summary):
    d=read('decision')
    assert len(d)==64 and d.name.is_unique and set(d.name[d.locked_pool])==LOCKED
    assert set(d.name)==set(obj('lock')['target'])
    top=read('top_removed').set_index(['name','period'])
    drop=read('omissions.csv.gz').set_index(['name','period','fund','remove'])
    assert drop.index.is_unique and drop.miss.sum()==0
    r=read('risk.csv.gz').set_index(TAGS)
    a=read('attribution.csv.gz').set_index(TAGS)
    for v in d.itertuples():
        month=summary.loc[v.name,'base','monthly']
        same(v.monthly_median,month['median'])
        same(v.monthly_reached,month.reached)
        assert v.pass_return==(min(v.whole,v.late,v.monthly_median)>=.50)
        assert v.pass_dd==(max(v.whole_dd,v.late_dd)<=.35)
        assert v.pass_stress==(min(v.whole_joint,v.late_joint)>0.)
        hit,alarm=False,False
        for period in ('whole','late'):
            k=v.name,period,'base','ordinary'
            actual=ref.loc[k]
            risk=r.loc[k]
            fees=a.loc[k]
            same(getattr(v,period),actual.cagr)
            same(getattr(v,period+'_dd'),actual.dd)
            same(getattr(v,period+'_joint'),ref.loc[v.name,period,'base','joint'].cagr)
            for fund in ('none','cap','debit','half','direct','stress'):
                same(getattr(v,period+'_'+fund),ref.loc[v.name,period,fund,'ordinary'].cagr)
            omit=top.loc[v.name,period]
            assert omit.symbol==fees.leader
            same(getattr(v,period+'_remove_top'),drop.loc[v.name,period,'base',omit.symbol].cagr)
            hit|=bool(risk.shock_days500 or risk.partial_breach or risk.uncovered or actual.miss or actual.ruin)
            alarm|=bool(fees.leader_positive>.25 or fees.leader_net>.5)
        assert v.pass_hour==(not hit) and v.pass_single==(not alarm)
        assert v.pass_all==all([v.pass_return,v.pass_dd,v.pass_stress,v.pass_hour,v.pass_single,v.pass_restart])
    g=obj('screen')
    assert g['historical_passes']==d.loc[d.locked_pool&d.pass_all,'name'].tolist()
    for key,count in g['counts'].items():
        assert int(d.loc[d.locked_pool,key].sum())==count
    table=d.set_index('name')
    for rule in RULES:
        for base in ('matched','core'):
            for key in ('whole','late','whole_none','late_none'):
                same(g['main_question'][rule][base+'_'+key],table.loc['hot_'+rule,key]-table.loc[base+'_'+rule,key])
    print('tested pools',len(LOCKED),'all requirements met',g['historical_passes'])


def main():
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    check_digest('evidence')
    if '--hash' in sys.argv:
        check_digest('outputs')
    membership()
    ref=accounting()
    attribution(ref)
    summary=restarts()
    risk_checks()
    events()
    decisions(ref,summary)
    print('Round 9 published checks passed.')


if __name__=='__main__':
    main()
