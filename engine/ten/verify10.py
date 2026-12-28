"""Verify the frozen public release without raw archives or a C++ compiler."""
from pathlib import Path
import hashlib
import json
import sys
import pandas as pd
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/round10'
DATA=ROOT/'research/data10'
CAP=1000.
STARTS=('whole','late')
BASE=['core_limit','replace_open','replace_limit','replace_switch']
KEYS=['name','test','fund','period']


def read(file):
    return pd.read_csv(OUT/file,keep_default_na=False,na_values=[''],float_precision='round_trip')


def get(file):return json.loads((OUT/file).read_text())


def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def hashes():
    for name in ('public10','evidence','outputs'):
        rows=(DATA/(name+'.sha256')).read_text().splitlines()
        for row in rows:
            expected,file=row.split('  ',1)
            assert digest(ROOT/file)==expected,file
        print(name,len(rows),'digests verified')


def check(left,right,tol=1.e-9):
    np.testing.assert_allclose(left,right,atol=tol,rtol=1.e-10)


def selection():
    lock=get('lock.json')
    config=json.loads((DATA/'simulation.json').read_text())
    assert config['protocol_commit']==lock['protocol']
    assert not config['enabled'] and not config['allow_live_orders']
    assert config['per_virtual_ledger']==CAP and not config['roles']['D']['can_override']
    assert [config['roles'][k]['strategy'] for k in 'ABCD']==BASE
    assert config['side_by_side_observation']['strategy']=='sticky_limit'
    assert len(lock['cuts'])==3 and lock['correlation_checks']==3168
    assert get('reconstruction.json')['books']==12*2186
    assert get('reconstruction.json')['worst']<1.e-9
    x=read('selection.csv.gz')
    assert not x.duplicated(['signal','rank']).any() and not x.duplicated(['signal','symbol']).any()
    assert ((pd.to_datetime(x.trade)-pd.to_datetime(x.signal)).dt.days==2).all()
    assert np.array_equal(x.core,x['rank']<=36)
    assert (x.turn>=5000000).all() and (x.groupby('signal').turn.diff().dropna()<=0.).all()
    assert (x.days.between(0,7)&(~x.today|(x.days>0))).all()
    names=list(lock['members'])
    sizes=x.groupby('signal')[names].sum()
    assert len(sizes)==2186 and (sizes.drop(columns=['elastic','depth'])==36).all().all()
    assert sizes.depth.equals(sizes.elastic) and sizes.depth.between(30,42).all()
    assert (x.paired[x.core]==x['replace'][x.core]).all()
    # Only the variable competition test can put ranks 28–30 up for renewal.
    assert x.loc[x['rank']<=30,[n for n in names if n!='slots']].to_numpy().all()
    assert x.loc[x['rank']<=27,'slots'].all()
    assert x.loc[x['replace']&~x.core,'days'].gt(0).all()
    assert not (x.paired&x['replace']&~x.core).any()
    assert (x.paired&~x.core&(x.days>0)).sum()==6
    for kind in ['replace','sticky','persistent','once','fresh','weekly','elastic','slots']:
        entered=x.loc[x[kind],['signal','symbol']]
        days=pd.Index(x.signal.unique())
        d=days.get_indexer(entered.signal)
        symbol=pd.Index(x.symbol.unique()).get_indexer(entered.symbol)
        keys=d*10000+symbol
        joins=(~np.isin(keys[d>0]-10000,keys)).sum()
        pool=read('pools.csv')
        check(joins/(len(days)-1),pool.loc[(pool.pool==kind)&(pool.period=='whole'),'entries'].item())
    print('Selection',len(x),'candidate rows',len(sizes),'trade dates')


def ledgers(a):
    assert a.index.is_unique and len(a)==2087
    assert not (a.ruin.astype(bool)|a.miss.astype(bool)).any()
    e=read('execution.csv.gz').set_index(KEYS)
    r=read('risk.csv.gz').set_index(KEYS)
    assert e.index.equals(a.index) and r.index.equals(a.index)
    check(e.net_cash+CAP,a.final,1.e-6)
    check(e.received-e.paid,a.net_funding,1.e-6)
    check(e.gross_price+e.received-e.paid-e.fee_sum-e.penalty,e.net_cash,1.e-6)
    assert e.nav_error.max()<1.e-6 and e.cash_error.max()<1.e-5 and e.outside_trade_bar.sum()==0
    assert (r[['uncovered','partial_breach','breach10','breach_hours']]==0).all().all()
    assert get('coverage.json')['missing']==0 and get('quality.json')['minute_checked']==2
    assert get('quality.json')['expanded']==get('quality.json')['daily_outside']==0
    s=read('reference.csv')
    assert len(s)==332 and s.decisions_diff.sum()==0 and s.error.max()<1.e-6
    assert s.state_error.max()<1.e-7 and s.lots_error.max()<.0001
    attr=read('attribution.csv.gz').set_index(KEYS)
    check(attr.log_net,np.log1p(a.loc[attr.index,'cagr']))
    check(attr.log_price_after+attr.log_income,attr.log_net)
    check(attr.log_short_net+attr.log_long_net,attr.log_net)
    c=read('by_asset.csv.gz').groupby(KEYS).log_net.sum()
    check(c,attr.loc[c.index,'log_net'])
    print('Reconciled',len(e),'paths',int(e.orders.sum()),'order records')
    return r,attr


def curves(a):
    data=read('nav.csv.gz')
    paths=0
    for key,u in data.groupby(KEYS):
        v=a.loc[key]
        path=np.r_[CAP,u.nav.to_numpy()]
        assert (path>0.).all() and len(path)==v.days+1
        assert np.all(np.diff(pd.to_datetime(u.date).to_numpy())==np.timedelta64(1,'D'))
        check(v.final,path[-1])
        check(v.cagr,(path[-1]/CAP)**(365./v.days)-1.)
        check(v.dd,(1.-path/np.maximum.accumulate(path)).max())
        paths+=1
    assert paths==333 and len(data)==462924
    d=read('daily.csv.gz')
    flags=d[['margin','exit','crowd','rate_flag','jump']].max(axis=1)
    check(flags,d.severity)
    h=d.name=='replace_switch'
    check(d.loc[h,'tier'],d.loc[h,'severity'])
    gross=d.gross_before
    margin=1.-.05*gross-1.05*np.maximum(5.*d.pair,2.*d.short_before)
    check(margin,d.buffer)
    check(d.margin,np.where((margin<.1)|(d.largest>.1),2,((margin<.2)|(d.largest>.075))*1.))
    check(d.exit,np.where(d.eta>3,2,(d.eta>1)*1.))
    check(d.crowd,(d['corr']>=.7)*1.)
    train=d[h&(d.period=='pair1')].tier.to_numpy().astype(int)
    check(get('calibration.json')['freq'],np.bincount(train,minlength=3)/730.)
    assert np.array_equal(train,d[h&(d.period=='whole')].tier.to_numpy()[:730])
    x=read('margin_paths.csv.gz')
    y=read('shock_hours.csv.gz')
    for k in ('hitpair','hitall'):
        count=x.groupby(KEYS+['date'])[k].sum()
        found=y.groupby(['name','period','date'])[k].sum()
        assert int(count.sum())==int(found.sum())
        for (name,period,date),num in found.items():
            assert num==count.loc[(name,'ordinary','base',period,date)]
    print('NAV',paths,'paths',len(data),'daily balances')


def criteria(a,r,attr):
    v=get('verdict.json')
    q=read('decision.csv').set_index('name')
    w=read('restarts.csv.gz')
    assert len(w)==211248 and not w.duplicated(['name','fund','start']).any()
    assert not w.miss.any() and not w.ruin.any()
    assert ((pd.to_datetime(w.end)-pd.to_datetime(w.start)).dt.days==719).all()
    assert (w.groupby(['name','fund']).monthly.sum()==49).all() and int(w.monthly.sum())==7056
    m=read('monthly_risk.csv.gz')
    assert len(m)==2352 and m.uncovered.sum()==m.partial_breach.sum()==0
    z=m.merge(w[w.monthly&(w.fund=='base')],on=['name','start','end'],suffixes=['','_r'],validate='one_to_one')
    assert len(z)==len(m)
    check(z.cagr,z.cagr_r)
    check(z.dd,z.dd_r)
    for name,t in q.iterrows():
        c=w[(w.name==name)&(w.fund=='base')]
        onset=c[c.monthly].cagr
        check(t.monthly_median,onset.median())
        check(t.daily_median,c.cagr.median())
        assert t.monthly_hits==(onset>=.50).sum() and t.daily_hits==(c.cagr>=.50).sum()
        performance=onset.median()>=.5
        safe=True
        for period in STARTS:
            k=(name,'ordinary','base',period)
            path=a.loc[k]
            check(path.cagr,t[period]);check(path.dd,t[period+'_dd'])
            performance=performance and path.cagr>=.5
            safe=safe and path.dd<=.35 and not attr.loc[k].alarm and a.at[(name,'joint','base',period),'cagr']>0.
            for field in ('shock_days500','shock_pair_days','shock_all_days'):
                safe=safe and r.at[k,field]==0 and m.loc[m.name==name,field].sum()==0
        assert bool(t.performance)==bool(performance) and bool(t.safety)==bool(safe)
        assert bool(t.passes)==bool(performance and safe)
    assert q.index[q.performance].tolist()==v['performance']==['sticky_open']
    assert len(q)==48 and q.safety.sum()==v['safety_count']==12 and not q.passes.any()
    assert q[q.safety].whole.idxmax()=='sticky_limit'
    assert v['alternatives']==v['promoted']==[] and v['manager']['controls_targets'] is False
    assert not read('replacement.csv').replace_C.any()
    print('Restart and selection gates',len(q),'variants and',len(m),'monthly collateral audits')


def diagnostics():
    u=read('placebos.csv.gz')
    assert len(u)==2985
    for r in read('placebo_summary.csv').itertuples():
        v=u[(u['case']==r.case)&(u.fund==r.fund)&(u.period==r.period)]
        assert v.seed.nunique()==len(v)==199 and (v.cagr<r.actual).sum()==r.beat_count
        check(v.cagr.median(),r.median)
    c=read('contrasts.csv.gz')
    assert (c.draws==5000).all() and set(c.block)=={30,90} and len(c)==1494
    a=read('alerts.csv.gz')
    assert (a.hit+a.missed==a.events).all() and (a.hit+a.false_alert==a.alert).all()
    z=read('exit_forecast.csv')
    assert (z.hit+z.missed==z.events).all() and z.missing.sum()==0
    d=read('delta.csv')
    check(d.net,d.income+d.price_after);check(d.net,d.long+d.short)
    html=(OUT/'portfolio.html').read_text()
    panel=json.loads(html.split('<script id="data10" type="application/json">')[1].split('</script>')[0])
    assert len(panel['series'])==48
    summary=read('decision.csv').set_index('name')
    for key,val in panel['series'].items():
        for p in STARTS:
            check(val['base'][p]['cagr']/1.e9,summary.at[key,p])
            assert len(val['base'][p]['nav'])==len(panel['dates'][p])
    print('Controls, risk alerts and report verified')


if __name__=='__main__':
    if not __debug__:raise SystemExit('Run without -O')
    if '--hash' in sys.argv:hashes()
    selection()
    accounts=read('accounts.csv.gz').set_index(KEYS)
    risks,attr=ledgers(accounts)
    curves(accounts)
    criteria(accounts,risks,attr)
    diagnostics()
