"""Public numerical checks. Does not require the offline inputs, network or C++."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'results/round8'
SOURCES = {'raw':('base','base'), 'combined':('exclude4','cap'),
           'price':('base','none'), 'drop_price':('exclude4','none')}
ACCT = ['name','cap','period','pool','fund','test']
PANEL = ['name','period','pool','fund']
KEY = ['name','cap','mode']


def read(file, **kwargs):
    return pd.read_csv(OUT/file,keep_default_na=False,na_values=[''],float_precision='round_trip',**kwargs)


def equal(x, y, label):
    np.testing.assert_allclose(np.asarray(x), np.asarray(y), rtol=2.e-9, atol=2.e-8, err_msg=label)


def join(left, right, cols, fields, cardinality='one_to_one'):
    merged = left[cols+fields].merge(right[cols+fields],on=cols,how='left',
                     suffixes=['','_check'],validate=cardinality,indicator=True)
    assert (merged['_merge']=='both').all() and len(merged)==len(left)
    for k in fields:
        equal(merged[k], merged[k+'_check'], k)


def lock():
    meta = json.loads((OUT/'lock.json').read_text())
    for file,h in meta['programs'].items():
        assert hashlib.sha256((ROOT/file).read_bytes()).hexdigest()==h,file
    assert len(meta['base'])==len(meta['exclude4'])==25
    assert sorted(meta['prefixes'])==['2023-12-31','2024-12-31','2026-12-26']
    for group in ('base','exclude4'):
        assert meta[group]==meta['prefixes']['2026-12-26'][1][group]
    data = json.loads((OUT/'coverage.json').read_text())
    sources = read('sources.csv')
    assert data['diff_quote']==data['diff_buy']==data['r7_only']==0
    assert data['common']+data['r8_only']==data['days']
    assert sources.observed.sum()+sources.estimated.sum()==data['fund_events']
    assert (sources.quoted==sources[['bad_daily','absent','partial','mismatch','matched']].sum(axis=1)).all()
    assert sources.uncertain.sum()==data['disputed_days']
    signals = read('signal_audit.csv')
    assert len(signals)==6 and signals.rank_error.max()<1.e-10 and signals.near_rounding.sum()==0
    grid = read('sizing.csv.gz',parse_dates=['date'])
    estimates = read('eligibility.csv')
    for s, frame in grid.groupby('signal'):
        assert frame.date.is_unique and np.all(frame.date.diff().dropna()==pd.Timedelta(days=1))
        live = frame[frame.active & (frame.date<='2026-12-24')]
        plan = estimates[(estimates.signal==s)&(estimates.period=='whole')].iloc[0]
        assert len(live)==plan.invested and live.fallback_slots.sum()==plan.fallback_slots
        assert (live.eligible>=12).all() and live.scale.between(0.,1.).all()
        equal(live.scale,np.minimum(1.,.80/live.stress),'risk rule')
        equal(live[live.date<='2023-12-29'].scale.mean(),plan.flat,'development budget')
    engine = read('engine_audit.csv')
    assert len(engine)==144 and engine.error.eq(0.).all()
    rec = read('recovered_orders.csv')
    assert rec.after_miss.eq(0).all() and rec.before_miss.gt(0).all()
    equal(rec.after-rec.before,rec.difference,'recovery impact')
    assert read('execution_gaps.csv').empty
    print('Locked programs, signal, source and engine checks passed.')


def accounts():
    data = read('accounts.csv.gz')
    assert len(data)==8799 and not data.duplicated(ACCT+['path']).any()
    assert set(data.cap)=={100,1000,10000} and data.name.nunique()==25
    assert data.miss.eq(0).all() and data.ruin.eq(0).all()
    assert data[data.fund=='none'].net_funding.abs().max()<1.e-9
    assert (data.both+data.one+data['empty']==data.days).all()
    equal((data.final/data.cap)**(365./data.days)-1.,data.cagr,'annualized growth')
    a = data[data.path=='hourly'].copy()
    # In-domain reference for legacy sleeves, on the same execution clock.
    old = read('../round7/hour_scenarios.csv')
    old = old[old.name.isin(['flow','core']) & old.test.eq('base')].copy()
    old['name'] = old.name.map({'core':'core7','flow':'volume_all_old'})
    join(old,a[(a.pool=='base')&(a.fund=='base')&(a.test=='ordinary')],
         ['name','cap','period'],['final','cagr','dd','trades','cost'])
    h = read('hour_audit.csv.gz')
    assert len(h)==1998 and not h.duplicated(ACCT).any()
    join(h,a,ACCT,['final','cagr','dd','trades','forced','miss','cost','net_funding'])
    active = h[h.status=='hourly']
    assert h.status.isin(['idle','hourly']).all() and (h.loc[h.status=='idle','trades']==0).all()
    assert active[['partial_breach','breach10','uncovered','outside_trade_bar','shock500']].to_numpy().max()==0
    assert active[['cash_error','nav_error','rate_error']].to_numpy().max()<1.e-6
    assert active.max_participation.max()<=.000200001 and active.max_hour_ratio.max()<=.000100001
    equal(active.gross_price+active.received-active.paid-active.fee_sum-active.penalty,
          active.final-active.cap,'ledger P&L')
    paths = read('paths.csv.gz')
    sizes = paths.groupby(['name','cap','period','pool','fund'],sort=False)
    assert sizes.ngroups==144
    records = []
    for (name,cap,period,pool,fund), d in sizes:
        assert d.date.is_unique and d.date.is_monotonic_increasing
        x = np.r_[cap,d.nav]
        peak = np.maximum.accumulate(x)
        records.append(dict(name=name,cap=cap,period=period,pool=pool,fund=fund,test='ordinary',
                final=x[-1],cagr=(x[-1]/cap)**(365./len(d))-1.,dd=(1.-x/peak).max(),trades=d.fills.sum(),
                net_funding=d.funding.sum(),cost=d.fee.sum(),lost=d.damage.sum(),
                price_year=((np.diff(x)+d.fee+d.damage-d.funding)/x[:-1]).mean()*365.,
                hit500=int(((d.maxshort>0)&(d.maxshort*5.25>=d.room)).sum())))
    join(pd.DataFrame(records),a,ACCT,['final','cagr','dd','trades','net_funding','cost','lost','price_year','hit500'])
    trace = read('margin_paths.csv.gz')
    group = trace.groupby(['name','pool','fund'])
    risk = group.agg(active_hours=('active_hours','sum'),shock500=('hit500','sum'),
             shock_pair_days=('hitpair',lambda x:int((x>0).sum())),shock_all_days=('hitall',lambda x:int((x>0).sum())),
             min_partial=('slack','min'),jump_limit=('jump_limit','min')).reset_index()
    join(risk,active[(active.cap==1000)&(active.period=='whole')&(active.test=='ordinary')],
         ['name','pool','fund'],['active_hours','shock500','shock_pair_days','shock_all_days','min_partial','jump_limit'])
    for f in ('controls.csv.gz','legacy_controls.csv'):
        controls = read(f)
        join(controls[controls.test=='forward'],a[(a.test=='ordinary')&(a.cap==1000)],PANEL,['cagr','dd','miss'])
    print('Accounts',len(data),'hourly reconciliations',len(active),'idle',len(h)-len(active))
    return a


def cash(a):
    target = a[(a.cap==1000)&(a.test=='ordinary')]
    x = read('contribution.csv')
    assert len(x)==450 and not x.duplicated(PANEL).any()
    join(x,target,PANEL,['cagr','final'])
    equal(x.long+x.short+x.credit-x.debit-x.fee-x.damage, x.final-1000., 'price plus rates less fees')
    equal(x.log_long_net+x.log_short_net,np.log1p(x.cagr),'side attribution')
    equal(x.log_price_after+x.log_income,np.log1p(x.cagr),'price attribution')
    assert not x.loc[x.pool=='exclude4','log_four'].any()
    d = read('daily_pnl.csv.gz')
    assert not d.duplicated(PANEL+['date']).any()
    group = d.groupby(PANEL)
    prior = group.nav.shift().fillna(1000.)
    equal(d.long+d.short+d.credit-d.debit-d.fee-d.damage,d.net,'daily components')
    equal(d.nav-prior,d.net,'daily conservation')
    equal(d.net/prior,d.day_return,'daily return')
    parts = ['long','short','credit','debit','damage','fee','log_net']
    join(group[parts].sum().reset_index(),x,PANEL,parts)
    assets = read('by_asset.csv.gz')
    assert not assets.duplicated(PANEL+['symbol']).any()
    assert not assets[(assets.pool=='exclude4')&assets.symbol.isin(['BTW','LAB','SIREN','EVAA'])].shape[0]
    parts = ['credit','debit','fee','damage','log_price_after','log_income','log_long_net','log_short_net']
    join(assets.groupby(PANEL)[parts].sum().reset_index(),x,PANEL,parts)
    bands = read('rate_bands.csv.gz')
    join(bands.groupby(PANEL)[['credit','debit','log_income']].sum().reset_index(),
         x,PANEL,['credit','debit','log_income'])
    print('Cash, funding and additive attribution',len(x),'accounts')


def decision(a):
    starts = read('restarts.csv.gz',parse_dates=['start','end'])
    names = ['name','cap','pool','fund']
    assert len(starts)==25*6*(1467+2*49)
    assert not starts.duplicated(names+['start']).any()
    assert ((starts.end-starts.start).dt.days==719).all()
    assert ((starts.start.dt.day==1)&(starts.start<='2025-01-01')).equals(starts.monthly)
    tab = read('start_summary.csv')
    for freq,n,z in [('monthly',49,starts[starts.monthly]),('daily',1467,starts[starts.cap==1000])]:
        group = z.groupby(names)
        summary = group.agg(n=('cagr','size'),median=('cagr','median'),low=('cagr','min'),best=('cagr','max'),
               reached=('cagr',lambda v:(v>=.50).mean()),maxdd=('dd','max'),missing=('miss','max')).reset_index()
        assert summary.n.eq(n).all()
        join(summary,tab[tab.freq==freq],names,['n','median','low','best','reached','maxdd','missing'])
    decisions = read('decision.csv')
    assert len(decisions)==300 and not decisions.duplicated(KEY).any()
    summary = read('review.csv')
    assert len(summary)==75 and not summary.duplicated(['name','cap']).any()
    for mode,(pool,fund) in SOURCES.items():
        subset = decisions[decisions['mode']==mode].copy()
        source = a[(a.pool==pool)&(a.fund==fund)]
        for term in ('whole','late','post'):
            z = subset.set_index(['name','cap'])
            account = source[(source.period==term)&(source.test=='ordinary')].set_index(['name','cap']).loc[z.index]
            joint = source[(source.period==term)&(source.test=='joint')].set_index(['name','cap']).loc[z.index]
            for k in ('cagr','dd','trades','final','hit500','cost','net_funding'):
                equal(z[term+'_'+k],account[k],term+k)
            equal(z[term+'_joint'],joint.cagr,'cost & delay')
        m = tab[(tab.pool==pool)&(tab.fund==fund)&(tab.freq=='monthly')].set_index(['name','cap']).loc[z.index]
        equal(z.monthly_median,m['median'],'starts')
        goal = (z[['whole_cagr','late_cagr','monthly_median']]>=.50).all(axis=1)
        assert np.array_equal(goal,z.target)
        assert np.array_equal(goal,summary.set_index(['name','cap']).loc[z.index,mode+'_target'])
        passed = goal&z.drawdown_ok&z.close_ok&z.joint_ok&z.hourly_ok
        assert np.array_equal(passed,z.passes)
        assert np.array_equal(passed,summary.set_index(['name','cap']).loc[z.index,mode+'_passes'])
    assert not decisions.target.any() and not summary.all_pass.any()
    mgr = read('manager.csv')
    assert np.array_equal(mgr.improved,(mgr.late_dd<0.)&(mgr.post_dd<0.)&
                          (mgr.late_cagr>=-.05)&(mgr.post_cagr>=-.05))
    for other in ['flat','full']:
        z = mgr[mgr.against==other]
        for k in ('risk',other):
            rhs = z.assign(name=z.signal+'_'+k).merge(decisions,on=KEY,validate='one_to_one',suffixes=['','_v'])
            if k=='risk':
                left = rhs
        for field in ('whole_cagr','post_dd','late_cagr','late_dd'):
            equal(z[field],left[field+'_v']-rhs[field+'_v'],'risk vs '+other)
    print('Overlapping restarts',len(starts),'screens',len(decisions),'all gates met',summary.all_pass.sum())


def direction():
    data = read('direction_daily.csv.gz')
    for n in (1,3,7):
        x = data[data.horizon==n]
        date = pd.to_datetime(x.start)
        assert ((date-pd.to_datetime(x.signal_day)).dt.days==2).all()
        assert ((pd.to_datetime(x.end)-date).dt.days==n).all()
        equal(x.long_edge+x.short_edge,x.spread,'signed price spread')
        equal(x.penalized.fillna(0.),x.all_days,'cash days')
    cols = ['pool','signal','horizon']
    summary = read('direction.csv')
    agg = data.groupby(cols)[['ic','spread','penalized','long_edge','short_edge','all_days']].mean()
    join(agg.reset_index(),summary[summary.period=='whole'],cols,list(agg.columns))
    cases = read('uncertainty.csv')
    assert (cases.lo<=cases.mid).all() and (cases.mid<=cases.hi).all()
    assert set(cases.block)=={30,90}
    pairs = read('paired.csv.gz')
    assert (pairs.lo<=pairs.mid).all() and (pairs.mid<=pairs.hi).all()
    key = ['name','period','mode','block']
    z = pairs.merge(cases[key+['cagr']],on=key,validate='many_to_one')
    z = z.merge(cases[key+['cagr']].rename(columns={'name':'against','cagr':'b'}),
               on=['against','period','mode','block'],validate='many_to_one')
    equal(z.difference,z.cagr-z.b,'paired estimates')
    print('Price directions, calendars and paired intervals passed.')


def transfer(a):
    p = read('pool_runs.csv.gz')
    assert p.pool.nunique()==108 and len(p)==34992
    assert (p.miss==0).all() and (read('pool_restarts.csv.gz').gaps==0).all()
    assert read('pool_missing.csv').empty and read('exclusion_missing.csv').empty
    assert not p.duplicated(['pool','name','mode','period','test']).any()
    for mode,(pool,fund) in SOURCES.items():
        left = p[(p.pool=='main')&(p['mode']==mode)]
        right = a[(a.cap==1000)&(a.pool==pool)&(a.fund==fund)]
        join(left,right,['name','period','test'],['cagr','dd','miss','trades'])
    draws = p[p.pool.str.startswith('draw')]
    cols = ['mode','test','name','period']
    agg = draws.groupby(cols).agg(n=('pool','size'),median=('cagr','median'),
                positive=('cagr',lambda v:(v>0).sum()),reached=('cagr',lambda v:(v>=.50).sum()),
                defaults=('ruin','sum'),gaps=('miss',lambda v:(v>0).sum()))
    assert agg.n.eq(100).all()
    join(agg.reset_index(),read('draw_summary.csv'),cols,list(agg.columns))
    checks = read('draw_checks.csv.gz')
    assert len(checks)==1800 and checks.pool.nunique()==100
    assert checks.reaches.equals((checks[['ordinary_whole','ordinary_late','monthly']]>=.50).all(axis=1))
    v = read('venues.csv.gz')
    assert len(v)==1728 and set(v.venue)=={'binance','bybit'}
    exit_tests = read('leave_out.csv.gz')
    assert exit_tests.miss.eq(0).all()
    assert exit_tests['count'].eq(exit_tests.omit.str.split('|',regex=False).map(len)).all()
    assert exit_tests[exit_tests.source=='dev'].period.ne('whole').all()
    print('Alternative pool accounts',len(p),'missing fills',int(p.miss.sum()),'leave-outs',len(exit_tests))


def evidence():
    events = read('event_audit.csv')
    assert len(events)==24 and not events.duplicated(PANEL).any()
    assert (events.payments==events.official_count+events.hour_count+events.day_count).all()
    equal(events.credits,events.official_income+events.hour_income+events.day_income,'income origins')
    equal(events.debits,events.official_payment+events.hour_payment+events.day_payment,'debit origins')
    join(events.rename(columns={'credits':'credit','debits':'debit'}),read('contribution.csv'),
         PANEL,['credit','debit'])
    minutes = read('tape_review.csv.gz')
    assert len(minutes)==1518 and not minutes.duplicated(['symbol','date']).any()
    assert (minutes.minutes==1440).all() and (minutes.invalid==0).all()
    m = read('../../research/data8/minute_checks.csv.gz')
    join(minutes,m,['symbol','date'],[k for k in m if k not in ('symbol','date')])
    check = minutes.filter(regex='gap').gt(.0001).any(axis=1)
    assert not (check & (minutes.fill | minutes.event)).any()
    traces = read('tail_dates.csv')
    assert (traces.groupby(PANEL+['effect']).size()==4).all()
    assert not traces.duplicated(PANEL+['effect','rank']).any()
    assert set(zip(traces.symbol,traces.date))==set(zip(minutes.symbol[minutes.event],minutes.date[minutes.event]))
    raw = read('print_review.csv')
    assert set(zip(raw.symbol,raw.date))==set(zip(minutes.symbol[check],minutes.date[check]))
    assert (raw.quote_day<.0001).all() and (raw.taker_day<.0001).all()
    assert (raw.filter(regex='_hour$')<.0001).all().all()
    join(raw,read('../../research/data8/print_checks.csv'),['symbol','date'],['raw','holes','reversals'])
    sensitivity = read('feed_sensitivity.csv')
    assert len(sensitivity)==600 and sensitivity.missing.eq(0.).all()
    equal(sensitivity.cagr-sensitivity.base,sensitivity.difference,'feed sensitivity')
    print('Event and fill dates',len(minutes),'contract days, raw prints inspected',raw.raw.sum())


def warnings():
    x = read('risk_monitor.csv.gz',parse_dates=['date','signal_date','last_complete'])
    assert (x.date-x.signal_date==pd.Timedelta(days=2)).all()
    assert (x.date-x.last_complete==pd.Timedelta(days=1)).all()
    assert x.signal_need.isna().equals(x.missing_target.notna())
    assert x.open_need.isna().equals(x.missing_inventory.notna())
    traces = read('margin_paths.csv.gz',parse_dates=['date'])
    join(x,traces,['pool','fund','name','date'],['hitall','hitpair','hit1131'])
    meta = read('risk_alerts.csv')
    records = []
    for period,z in [('whole',x),('late',x[x.date>='2025-01-01'])]:
        a,b = z.signal_need,z.open_need
        for moment,v in [('target',a),('inventory',b),('either',pd.concat([a,b],axis=1).max(axis=1))]:
            known = v>.80+1.e-10
            miss = v.isna() if moment!='either' else (a.isna()|b.isna())&~known
            for kind,key in [('two','hitpair'),('all','hitall'),('single1131','hit1131')]:
                danger = z[key]>0
                table = z[['mode','name']].assign(alerts=known,flagged=known&danger,
                           stress_days=danger,unknown=miss,unknown_stress=miss&danger,
                           unflagged=danger&~known&~miss,other_alerts=known&~danger,days=1)
                records.append(table.groupby(['mode','name']).sum().reset_index().assign(
                       period=period,moment=moment,shock=kind))
    check = pd.concat(records,ignore_index=True)
    assert len(check)==len(meta)
    join(meta,check,['mode','name','period','moment','shock'],
         ['days','alerts','flagged','stress_days','unknown','unknown_stress','unflagged','other_alerts'])
    print('Risk flags reconciled to unchanged accounts',len(x),'account days')


def winddown():
    d = read('closeout.csv.gz')
    assert len(d)==900 and not d.duplicated(KEY+['period']).any()
    orig = read('decision.csv')
    for period, group in d.groupby('period'):
        z = orig.set_index(KEY).loc[group.set_index(KEY).index]
        for field in ('cagr','final'):
            equal(group[field],z[period+'_'+field],'unwound from same account')
    equal(d.once_residual,d.residual,'inventory')
    equal(d.once_nav,d.drain_final,'one-hour equity')
    equal(d.once_funding,d.unwind_funding,'funding')
    equal(d.once_fees,d.unwind_fees,'costs')
    equal(d.once_trades,d.unwind_fills,'fills')
    assert d.all_residual.eq(0.).all() and d.all_hours.between(0,168).all()
    assert d[['once_missing','all_missing','once_forced','all_forced']].eq(0.).all().all()
    for label in ('all','once'):
        equal((d[label+'_nav']/d.cap)**(365./d.days)-1.,d[label+'_cagr'],'annualized unwind')
        assert (d[label+'_nav']>=d[label+'_adverse']-1.e-7).all()
    inventory = read('exit_inventory.csv.gz')
    z = inventory.groupby(KEY+['period'])[['all_left','once_left']].sum().reset_index()
    join(z,d.rename(columns={'all_residual':'all_left','once_residual':'once_left'}),
         KEY+['period'],['all_left','once_left'])
    print('Wind-down reconciliations',len(d),'accounts, unresolved after hourly execution',int((d.all_hours<0).sum()))


def main():
    if not __debug__:
        raise RuntimeError('Run without -O')
    lock()
    a = accounts()
    cash(a)
    direction()
    decision(a)
    transfer(a)
    evidence()
    warnings()
    winddown()
    if '--hash' in sys.argv:
        for label,prefix,count in [('outputs','results/round8/',60),('evidence','research/data8/',12)]:
            rows = (ROOT/'research/data8'/(label+'.sha256')).read_text().splitlines()
            assert len(rows)==len(set(r.split('  ',1)[1] for r in rows))==count
            for row in rows:
                expected, file = row.split('  ',1)
                assert file.startswith(prefix) and '..' not in Path(file).parts
                assert hashlib.sha256((ROOT/file).read_bytes()).hexdigest()==expected,file
            print('Published',label,'match SHA-256:',len(rows))
    print('Round 8 verification passed.')


if __name__ == '__main__':
    main()
