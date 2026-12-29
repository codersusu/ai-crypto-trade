"""Fast checks on the GitHub tables. Rebuilding the simulation additionally needs the input bundle."""
from decision11 import panel,score
from accounts11 import *
from pandas.testing import assert_frame_equal

def digest_files():
    files=[f for base in [OUT,SRC,ROOT/'engine/eleven'] for f in base.iterdir()
              if f.is_file() and f.name!='outputs.sha256' and not f.name.startswith('.')]
    files.extend([ROOT/'results/round10/nav.csv.gz',ROOT/'research/data10/simulation.json',ROOT/'reproduce11.sh'])
    return sorted(files)

def manifest(write=False):
    target=SRC/'outputs.sha256'
    actual={str(f.relative_to(ROOT)):sha(f) for f in digest_files()}
    if write:
        target.write_text(''.join(f'{v}  {k}\n' for k,v in actual.items()))
    else:
        expected={row.split('  ',1)[1]:row.split('  ',1)[0] for row in target.read_text().splitlines()}
        diff=[x for x in set(expected)|set(actual) if expected.get(x)!=actual.get(x)]
        assert not diff,sorted(diff)
    print('SHA-256',len(actual))

def close(a,b,absval=2.e-8):np.testing.assert_allclose(a,b,rtol=1.e-10,atol=absval,equal_nan=True)
def table(name):return read(OUT/name)
def doc(name):return json.loads((OUT/name).read_text())

def claims():
    a,m=panel()
    b,p=score(a,m)
    expected=table('decision.csv')
    assert set(expected.name)==set(FAMILY)
    assert_frame_equal(b,expected[list(b)],check_dtype=False,check_exact=False,rtol=1.e-10,atol=2.e-8)
    assert_frame_equal(pd.DataFrame(p),table('paired_restarts.csv'),check_dtype=False,check_exact=False,
                       rtol=1.e-10,atol=2.e-8)
    v=doc('verdict.json')
    assert len(a)==v['runs']==2992 and len(m)==v['monthly']==5390
    assert v['primary']==PRIMARY and v['number']==len(CASES)
    conf=table('intervals.csv')
    for r in expected.itertuples(index=False):
        if r.primary:
            check=conf[(conf.reference=='C')&(conf.name==r.name)]
            assert len(check)==4 and r.confirmed==(check.lower_family.min()>0)
        else:assert not r.confirmed
        assert r.candidate==(r.primary and r.confirmed and r.improves)
    for k in ['candidate','pass_all','pass_return','improves','risk','pass_margin','pass_data']:
        assert v[k]==expected.loc[expected[k],'name'].tolist()
    assert v['candidate']==[] and v['pass_return']==[]
    close(m.cagr,(m.final/CAP)**(365./720)-1.)
    close(a.cagr,(a.final/CAP)**(365./a.days)-1.)
    close(a.price+a.fund,a.final-CAP,1.e-5)
    close(m.price+m.fund,m.final-CAP,1.e-5)
    nav=table('nav.csv.gz')
    assert not nav.duplicated(['name','period','day']).any()
    assert set(nav.name)==set(FAMILY)
    for (name,period),z in nav.groupby(['name','period']):
        r=a.loc[(name,period,'base')]
        u=np.r_[CAP,z.nav]
        close(u[-1],r.final)
        close(np.diff(u),z.price+z.fund)
        close(np.max(1.-u/np.maximum.accumulate(u)),r.dd)
        close(z.cost.sum(),r.cost)
        close(z.gross.mean(),r.intraday)
        assert len(z)==r.days and (z.day.diff().dropna()==1).all()
    # Previous reference histories must still be identical on each calendar date.
    old=read(ROOT/'results/round10/nav.csv.gz').query("fund=='base' and test=='ordinary'")
    for name,key in [('C','replace_limit'),('E','sticky_limit')]:
        for period in ['whole','late']:
            x=nav[(nav.name==name)&(nav.period==period)]
            y=old[(old.name==key)&(old.period==period)]
            close(x.nav,y.nav,1.e-6)
            assert (pd.Timestamp('2019-01-01')+pd.to_timedelta(x.day,'D')).tolist()==pd.to_datetime(y.date).tolist()
    stress=table('friction.csv')
    for r in stress[stress.multiple.isin([1.,2.])].itertuples(index=False):
        close(r.cagr,a.loc[(r.name,r.period,'base' if r.multiple==1. else 'double'),'cagr'])
    print('Curves and rules',len(a),len(m),len(nav))
    return a,m

def samples():
    lock=doc('signal_lock.json')
    assert lock['protocol']==PROTOCOL and lock['anchor']==ANCHOR
    for field,name in [('cases','cases.csv'),('pulses','pulses.csv.gz'),('scans','hour_scans.csv.gz')]:
        assert sha(OUT/name)==lock[field]
    assert len(lock['books'])==78 and all(e['matched']==78 for e in lock['prefix'])
    books=table('books.csv')
    assert dict(zip(books.book,books.digest))==lock['books']
    alerts=table('events.csv.gz')
    early=alerts[(alerts.name=='early')&(alerts['style']=='cooldown')]
    assert len(early)==133 and not early.hot.sum() and early.jump.sum()==8
    assert early.groupby('id').d.diff().dropna().min()>=14
    assert early.matched.sum()==126 and early.traded.all()
    paired=early[early.matched]
    assert not paired.duplicated(['d','twin']).any()
    labels=doc('discovery_audit.json')
    assert labels['paths']==len(early)+len(paired) and labels['max_error']<1.e-9
    assert labels['inclusive_cooled']==len(early)
    assert labels['labels'][0]['opportunities']==751
    pulses=table('pulses.csv.gz')
    assert (pulses.amount>=1.e5).all() and (pulses.multiple>=3.).all()
    assert (pulses['rank']>72).all() and not pulses.duplicated(['hour','id']).any()
    scans=table('hour_scans.csv.gz')
    assert scans.buy.sum()==(pulses.imbalance>=.1).sum()
    assert scans.sell.sum()==(pulses.imbalance<=-.1).sum()
    assert scans.volume.sum()==len(pulses)
    assert np.abs(pulses.imbalance).max()<=1.000001
    print('Signals and labels',len(early),len(pulses),len(books))

def audits(a,m):
    audit=table('audit_all.csv.gz')
    key=['name','period','test']
    assert len(audit)==8382 and not audit.duplicated(key).any()
    check=pd.concat([a.reset_index(),m.rename(columns={'start':'period'}).assign(test='restart')],ignore_index=True)
    again=check.merge(audit,on=key,validate='one_to_one')
    assert len(again)==len(check)
    close(again.final_x,again.final_y)
    close(again.trades+again.forced,again.fills)
    assert audit.filter(regex='err').max().max()<1.e-5
    order=table('oracle.csv')
    assert len(order)==34 and order.filter(regex='err').max().max()<2.e-6
    ready=table('capture.csv')
    events=table('episode_timing.csv')
    for r in ready.query("state=='observed'").itertuples(index=False):
        w=events[(events.period=='whole')&(events.subset==r.group)&(events.method=='pulse_'+r.side)&
                    (events.cut=='order_before_day')].iloc[0]
        assert w.found==r.found and w.n==r.n and w.hits==r.hit
    t=table('timing.csv')
    oi=read(SRC/'interest.csv.gz')
    assert len(t)==24 and (oi.groupby('sign').size()==4096).all()
    assert (t.complete<=t.mature).all() and (t.nunique()['entry']==3)
    assert (t.full<=1).all() and (t.both<=t.full).all()
    assert (t[t.entry=='registered'].gap==0).all()
    assert len(table('timing_events.csv.gz'))==len(oi)
    assert len(table('interest_events.csv.gz'))==len(oi)
    print('Audits',len(audit),'orders and closures',audit.fills.sum(),'second implementation',order.entries.sum())

def complete_ledger(kind,total):
    log=table(kind+'_accounts.csv.gz')
    nav=table(kind+'_nav.csv.gz')
    metrics=table(kind+'_clock.csv')
    audit=table(kind+'_audit.csv.gz')
    assert len(log)==len(audit)==total
    ids=doc(kind+'_lock.json')['controls' if kind=='core' else 'names']
    assert set(ids)==set(log.name)==set(metrics.name)
    money=log.merge(audit,on=['name','period','test'],validate='one_to_one')
    assert len(money)==total
    close(money.fills,money.trades+money.forced)
    assert money.filter(regex='err').max().max()<1.e-5
    assert (money[['gap','mismatch','gaps','stale','partial','breach10','hours_over']]==0).all().all()
    close(log.final,CAP+log.price+log.fund,1.e-5)
    close(log.cagr,(log.final/CAP)**(365./log.days)-1.)
    resets=log[log.test=='restart']
    assert len(resets)==49*len(ids) and (resets.days==720).all()
    q=log.set_index(['name','period','test'])
    assert len(metrics)==2*len(ids) and len(nav)==(2186+725)*len(ids)
    for r in metrics.itertuples(index=False):
        sub=nav[(nav.name==r.name)&(nav.period==r.period)]
        assert (sub.day.diff().dropna()==1).all()
        w=q.loc[(r.name,r.period,'base')]
        close(sub.nav.iloc[-1],w.final)
        p=np.r_[CAP,sub.nav]
        close(np.diff(p),sub.price+sub.fund)
        close(np.max(1.-p/np.maximum.accumulate(p)),r.dd)
        close(sub.cost.sum(),r.cost)
        close(r.roll,resets.loc[resets.name==r.name,'cagr'].median())
        close(r.long_net+r.short_net,w.final-CAP,1.e-5)
        for k in ('cagr','dd','fund','price','cost','slack','turnover','miss','shock','pair','all_short','trades'):
            close(getattr(r,k),w[k])
        for test in TESTS:
            if test!='base':close(getattr(r,test),q.loc[(r.name,r.period,test),'cagr'])
        if kind=='core':
            for test in ('half_cost','zero_cost'):close(getattr(r,test),q.loc[(r.name,r.period,test),'cagr'])
    print('Supplementary',kind,len(log),'orders and closures',money.fills.sum())

def extra_checks():
    from coreplan11 import EXTRA_PROTOCOL
    from holdplan11 import PROOF
    earlier=doc('core_lock.json')
    assert earlier['protocol']==EXTRA_PROTOCOL
    assert earlier['daily']==2186 and earlier['extra_days']==340
    assert earlier['schedules']['one_alert']['count']==earlier['daily']+earlier['extra_days']
    assert earlier['discrepancy']<1.e-9 and earlier['checks']==384
    lock=doc('hold_lock.json')
    assert lock['protocol']==PROOF and lock['long']+lock['short']==lock['alarms']
    assert len(lock['names'])==12 and len(lock['plans'])==6
    trace=table('alert_trace.csv.gz')
    assert len(trace)==19783 and (trace.rolling_rank>72).all()
    assert not trace.duplicated(['symbol','hour']).any()
    assert ((~trace.opened)|trace.selected).all()
    assert trace.selected.sum()==5883 and trace.opened.sum()==5801
    fills=trace[trace.opened]
    assert (fills.before_day==fills.first_day.notna()).all()
    hits=fills[fills.before_day]
    assert len(hits)==143 and hits.closed_by_cross.sum()==116
    assert len(hits.drop_duplicates(['symbol','first_day']))==131
    close(fills.gross+fills.fund-fills.fee,fills.net)
    assert (hits.lead_from_window>0).all() and (hits.cross_after_signal>2).all()
    for r in table('alert_check.csv').query("name=='fast1_L' and state=='opened'").itertuples(index=False):
        x=fills if r.group=='still' else fills[fills.quiet_168]
        assert len(x)==r.n
        close(x.net.sum(),r.net)
        close(x[x.before_day].net.sum(),r.hit_net)
    z=table('hold_events.csv').set_index(['period','side','horizon'])
    for p in ['whole','late']:
        for k in ['L','S']:
            early=z.loc[(p,k,'24h')]
            late=z.loc[(p,k,'168h')]
            delta=z.loc[(p,k,'change')]
            assert early.n==late.n and early.matched==late.matched
            for field in ('net','price','fund','net_delta','price_delta','fee'):
                close(late[field]-early[field],delta[field])
    complete_ledger('core',553)
    complete_ledger('hold',900)
    # The supplementary replay includes an identical C for all shared calendars.
    a=table('core_accounts.csv.gz').query("name=='C' and test=='base'")
    b=table('accounts.csv.gz').query("name=='C' and test=='base'")
    close(a.sort_values('period').final,b.sort_values('period').final)
    t=table('timing_events.csv.gz')
    oi=table('interest_events.csv.gz')
    keys=['hour','symbol','sign']
    assert not t.duplicated(keys).any() and not oi.duplicated(keys).any()
    assert oi.oi_change.notna().sum()==8017
    z=t.merge(oi,on=keys,validate='one_to_one')
    assert len(z)==8192
    active=z[z.comparable]
    close(active.net24,active.registered_net)
    for tag in ('registered','early5','early30'):
        close(active[tag+'_net'],active[tag+'_raw']+active[tag+'_carry']-active[tag+'_fee'])
        for side in ['L','S']:
            r=table('timing.csv').query("period=='whole' and entry==@tag and horizon==24 and side==@side").iloc[0]
            block=active[active.sign==side]
            assert len(block)==r.complete
            close(block[tag+'_net'].mean(),r.net)
            close(block[tag+'_both'].mean(),r.both)
    payload=(OUT/'portfolio.html').read_text().split('<script id="data" type="application/json">')[1].split('</script>')[0]
    detail=json.loads(payload)
    assert len(detail['early'])==133 and len(detail['clocks'])==14 and len(detail['hold'])==24
    assert set(detail['accounts'])==set(FAMILY)
    shown=pd.DataFrame(detail['trades'],columns=detail['fields'])
    actual=fills.sort_values(['hour','symbol'])
    for k in ('hour','rank','rolling_rank','duration','gross','fee','fund','net','unit'):
        close(shown[k],actual[k],1.e-6)
    assert shown.symbol.tolist()==actual.symbol.tolist()
    print('Trace, minute intervals, OI and offline report matched')

def main():
    if not __debug__:raise SystemExit('Verification needs Python assertions.')
    cfg=json.loads((ROOT/'research/data10/simulation.json').read_text())
    assert not cfg['enabled'] and not cfg['allow_live_orders']
    samples()
    a,m=claims()
    if '--basic' not in sys.argv:
        audits(a,m)
        extra_checks()
    if '--hash' in sys.argv:manifest()
    if '--write' in sys.argv:manifest(True)
    print('Round 11 verification OK')
if __name__=='__main__':main()
