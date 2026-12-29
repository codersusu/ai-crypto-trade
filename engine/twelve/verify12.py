"""Repository-only checks. The archived daily and hourly market arrays need not be present."""
from plan12 import *
from run12 import compare,PANEL,RISKS,TESTS
import stats12,paired12,report12
from margin12 import source


def close(x,y,atol=5.e-9):
    np.testing.assert_allclose(x,y,rtol=5.e-10,atol=atol)


def table(file,df):
    result=read(DEST/file,low_memory=False)
    pd.testing.assert_frame_equal(df.reset_index(drop=True),result,check_dtype=False,
                                  rtol=2.e-10,atol=2.e-10,check_exact=False)


def provenance():
    m=json.loads(FROZEN.read_text())
    assert m['anchor']==ANCHOR and m['preregistration']==REG
    assert set(m['roster'])==set(CASES)
    files=m['inputs']
    for k,v in files.items():
        path=ROOT/k
        if not path.exists() and path.parent==IN:continue
        assert sha(path)==v,k
    sim=json.loads((ROOT/'research/data10/simulation.json').read_text())
    assert not sim['allow_live_orders'] and not sim['enabled']
    for name,c in CASES.items():
        v=m['roster'][name]
        assert all(v[f]==val for f,val in asdict(c).items())
        close(v['long']+v['short'],v['gross'])
    for b in BOOKS:
        ref=m['roster']
        assert ref[b+'_base']['sha256']==ref[b+'_dial']['sha256']
        for k in ('150','200','300'):assert ref[b+'_x'+k]['sha256']==ref[b+'_u'+k]['sha256']
    assert 'int run12(' in source()
    tape=read(DEST/'switches.csv.gz',parse_dates=['execution_day','decision_day'])
    assert len(tape)==2186 and (np.diff(tape.day)==1).all()
    assert tape.execution_day.iloc[0]==pd.Timestamp(STAGES['whole'][0])
    assert tape.execution_day.iloc[-1]==pd.Timestamp(STAGES['whole'][1])
    assert ((tape.execution_day-tape.decision_day).dt.days==2).all()
    for b in ['C','E','F','vol']:
        a=tape[b];q=tape[b+'_prior']
        ref=a.shift().rolling(365,min_periods=90).median()
        close(ref.iloc[365:],q.iloc[365:])
        key='calm' if b=='vol' else b+'_strong'
        active=a<q if b=='vol' else (a>0)&(a>q)
        assert np.array_equal(active,tape[key]) and active.sum()==m['gates'][key]
    side=read(DEST/'sides.csv')
    for key in tape.columns:
        if not key.endswith('_long_target'):continue
        name=key.removesuffix('_long_target')
        r=side[(side.name==name)&(side.period=='whole')].iloc[0]
        short=tape[name+'_short_target']
        close([tape[key].mean(),short.mean(),(tape[key]+short).max()],
              [r.long_target,r.short_target,r.target_peak])
    return tape


def checks(a,nav,tape):
    assert set(a.name)==set(CASES) and len(a)==106*83
    assert (a.groupby('name').size()==83).all()
    assert not a.duplicated(['name','period','test','capital']).any()
    assert np.array_equal(a.failed,a.cagr.isna()) and np.array_equal(a.failed,a.final.isna())
    assert np.array_equal(a.failed,a.stopped_at>0) and np.array_equal(a.failed,a.partial>0)
    assert a[['miss','gaps','stale']].max().max()==0.
    k=a[~a.failed]
    close((k.final/k.capital)**(365./k.days)-1,k.cagr)
    close(k.final,k.capital+k.fund+k.price)
    assert (k.dd<=k.hourdd+1.e-12).all() and (k.hourdd<1.).all()
    assert (k.peak_gross>=k.intraday).all()
    assert (a.over_k>=a.add_over_k).all()
    assert (a.incomplete_l<=a.flat_l).all() and (a.incomplete_s<=a.flat_s).all()
    assert (a.loc[a.name.str.startswith('L_'),'shock']==0.).all()
    assert len(nav.groupby(['name','period']))==212
    ref=a[(a.capital==CAP)&(a.test=='base')&a.period.isin(PANEL)].set_index(['name','period'])
    years=read(DEST/'years.csv').set_index(['name','year'])
    assert len(years)==6*int((~ref.xs('whole',level=1).failed).sum())
    for (name,p),z in nav.groupby(['name','period'],sort=False):
        r=ref.loc[name,p]
        t=tape[tape.execution_day>=pd.Timestamp(STAGES[p][0])]
        if r.failed:t=t[t.day<r.stopped_at//24]
        assert np.array_equal(z.day,t.day)
        assert (z.nav>0).all()
        if r.failed:continue
        curve=np.r_[CAP,z.nav]
        close([curve[-1],1.-np.min(curve/np.maximum.accumulate(curve)),z.fees.sum(),z.income.sum(),
               z.exposure.mean(),z.netmean.mean(),z.minslack.min()],
              [r.final,r.dd,r.cost,r.fund,r.intraday,r.signed,r.slack])
        if p=='whole':
            for year in range(2021,2027):
                flag=t.execution_day.dt.year.to_numpy()==year
                q=years.loc[name,year]
                y=np.r_[curve[np.argmax(flag)],curve[1:][flag]]
                close([q.days,q.start,q.end,q.ret,q.dd,q.fund,q.cost],
                    [flag.sum(),y[0],y[-1],y[-1]/y[0]-1.,1.-np.min(y/np.maximum.accumulate(y)),
                     z.income.to_numpy()[flag].sum(),z.fees.to_numpy()[flag].sum()])
    # Only the initial-margin dial differs in these main runs.
    for b in BOOKS:
        old=nav[nav.name==b+'_base'].drop(columns='name').reset_index(drop=True)
        dial=nav[nav.name==b+'_dial'].drop(columns='name').reset_index(drop=True)
        pd.testing.assert_frame_equal(old,dial,check_exact=True)
    print('R11B reproduced',compare(a,nav),'account rows',len(a),'daily records',len(nav))


def starts(a,tape,aux):
    m=a[a.test=='restart'].copy()
    mapper=tape.set_index(tape.execution_day.dt.strftime('%Y-%m-%d')).day
    m['day']=m.period.map(mapper)
    assert m.day.notna().all()
    file='other_starts.csv.gz' if aux else 'starts.csv.gz'
    paths=read(DEST/file)
    names=[k for k,v in CASES.items() if (v.rule in EVERY)!=aux]
    assert set(paths.name)==set(names)
    assert (paths.groupby('name').size()==1467).all()
    assert set(paths.day)==set(tape.day.iloc[:1467])
    assert not paths.duplicated(['name','day']).any()
    assert np.array_equal(paths.failed,paths.cagr.isna())
    assert np.array_equal(paths.failed,paths.stopped_at>0)
    assert np.array_equal(paths.failed,paths.partial>0)
    assert paths[['miss','gaps','stale']].max().max()==0.
    keep=m[m.name.isin(names)][paths.columns]
    ix=['name','day']
    small=paths[paths.day.isin(m.day.unique())]
    assert len(small)==len(keep)==len(names)*49
    pd.testing.assert_frame_equal(keep.set_index(ix).sort_index(),small.set_index(ix).sort_index(),
                                  check_exact=True,check_dtype=False)
    print(file,len(paths),'paths and',len(small),'monthly overlaps')


def audit(a):
    s=read(DEST/'audit.csv.gz')
    assert len(s)==530 and not s.duplicated(['name','period','test']).any()
    q=s.merge(a[a.capital==CAP],on=['name','period','test'],validate='one_to_one')
    assert len(q)==len(s)
    close(q.oracle_count,q.trades+q.forced)
    close(q.first_bound,q.stopped_at)
    close(q.first_strict,q.first10)
    assert (q.stopped==q.stopped_at).all()
    assert s.order_error.max()<2.e-6 and s.nav_oracle.max()<2.e-6
    cols=['bound_error','gross_error','nav_err','fees_err','cash_err','funding_err','slack_error','gap','mismatch']
    ok=s[s.stopped==0]
    assert ok[cols].notna().all().all() and ok[cols].abs().max().max()<1.e-5
    main=q[q.test=='base']
    close(main.longs+main.shorts,main.episodes)
    close(main.loc[~main.failed,'single_margin'],main.loc[~main.failed,'jump'].replace(np.inf,np.nan))
    prev=0
    for level in ['1','2','3','5']:
        close(main['long'+level]+main['short'+level],main['hits'+level])
        assert (main['hits'+level]>=prev).all() and (main['hits'+level]<=main.episodes).all()
        prev=main['hits'+level]
    fail=read(DEST/'failures.csv')
    key=['name','period','test','capital']
    f=a[a.failed].merge(fail,on=key,validate='one_to_one')
    assert len(f)==len(fail)==a.failed.sum()
    assert (f.hour==f.stop_utc).all() and (f.room5<=0).all() and f.max_error.max()<1.e-6
    print(len(s),'audited paths',int(s.oracle_count.sum()),'fills including terminal settlements',
          len(fail),'5% stops')


def supplements(a):
    u=read(DEST/'sides.csv')
    ref=a[(a.capital==CAP)&(a.test=='base')&a.period.isin(PANEL)&~a.failed]
    r=ref.merge(u,on=['name','period'],validate='one_to_one')
    assert len(u)==len(ref)==len(r)
    close(r.l_net+r.s_net,np.log1p(r.cagr))
    close(r.net_log,r.leader_log)
    close(r.l_fund+r.s_fund,r.opt_fund)
    close(r.net_positive,r.leader_positive)
    close(r.hours_over/(r.days*24),r.time_gt_1)
    assert (r.net_lead==r.leader).all()
    assert (r.add_over==r.add_over_k).all()
    t=read(DEST/'tails.csv')
    assert set(t.group)=={'first72','outside'}
    assert ((t.plus1131<=t.plus500)&(t.plus500<=t.plus200)&(t.plus200<=t.plus100)).all()
    q=paired12.derive()
    for z in q.itertuples():
        s=r[(r.period==z.period)&(r.name==z.name)].iloc[0]
        close(z.value,s[dict(dd='dd',btc_bottom5='down5',btc_top5='up5')[z.measure]])
    table('paired.csv',q)


def headroom(e):
    # Diagnostic added after screening, no position changes. Peak requirement
    # at K=1 evaluated on the reference marks and the last completed hour.
    from audit12 import orders
    for name in ['C_guard','E_long150','C_x150']:
        for p in PANEL:
            r=e.run(name,p,trace=True)
            data=[]
            orders(e,name,p,'base',r,probe=data)
            v=pd.DataFrame(data,columns=['day','last','need'])
            assert set(v['last'])=={True,False}
            opened=v.loc[~v['last']]
            recent=v.loc[v['last']]
            if CASES[name].ceiling==1:
                assert int((opened.need>1).sum())==r.custom('im_days').sum()
            print(name,p,'full K1 request / equity',round(opened.need.max(),6),round(recent.need.max(),6),
                  'binding days',int((opened.need>1).sum()),int((recent.need>1).sum()))


def sample_market():
    # Deterministic market replay for the downloaded input pair. This is separate
    # from --verify, which deliberately requires neither raw archive.
    import run12,clock12,audit12
    run12.start()
    e=run12.engine
    headroom(e)
    clock12.e=e
    audit12.e=e
    audit12.audit11.TESTS.setdefault('latest',{'latest':True})
    accounts=read(DEST/'accounts.csv.gz',low_memory=False)
    pairs=accounts[(accounts.period.isin(PANEL))&(accounts.test=='base')&(accounts.capital==CAP)]
    assert len(pairs)==212
    for s in pairs.itertuples():
        r=e.run(s.name,s.period,trace=False,attr=True)
        other=run12.stats(r,True)
        assert s.stopped_at==r.stop
        for k,v in other.items():
            ref=getattr(s,k)
            if isinstance(v,str):
                assert (v==ref or (pd.isna(ref) and v==''))
            else:close(v,ref)
    print('Replayed whole and late accounts',len(pairs))
    a=read(DEST/'audit.csv.gz').set_index(['name','period','test'])
    for job in [('C_guard','whole','base'),('E_long150','late','base'),('CF_guard','whole','latest'),
                ('F_base','whole','thin'),('CL_guard','whole','joint'),('L_x500','whole','base')]:
        result=audit12.check(job)
        old=a.loc[job]
        for k in ('stopped','oracle_count','first_bound','first_strict','bound_error','gross_error','order_error'):
            close(result[k],old[k])
    print('Independently checked six representative order paths')
    starts=pd.concat([read(DEST/f) for f in ('starts.csv.gz','other_starts.csv.gz')]).set_index(['name','day'])
    utc=e.m.start
    for name in CASES:
        for i in (0,733,1466):
            row=run12.restarts((name,i,1))[0]
            ref=starts.loc[name,utc+i]
            for k,v in row.items():
                if k not in ('name','day'):close(v,ref[k])
    print('Repeated',3*len(CASES),'calendar starts')
    c=read(DEST/'rotations.csv.gz').set_index(['name','period','shift'])
    count=0
    for (name,p),section in c.groupby(level=[0,1]):
        for n in (0,1,len(section)//2,len(section)-1):
            ref=c.loc[name,p,n]
            row=clock12.job((name,p,n,n+1))[0]
            for k,v in row.items():
                if k not in ('name','period','shift'):close(v,ref[k])
            count+=1
    print('Checked circular-shift paths',count)


def verify():
    assert __debug__
    tape=provenance()
    a=read(DEST/'accounts.csv.gz',low_memory=False)
    nav=read(DEST/'nav.csv.gz')
    checks(a,nav,tape)
    audit(a)
    starts(a,tape,False)
    supplements(a)
    starts(a,tape,True)
    c=read(DEST/'rotations.csv.gz')
    assert len(c)==(2186+725)*18
    assert set(c.name)=={k for k,v in CASES.items() if v.rule in ('guard','strong','calm')}
    for k,v in stats12.derive().items():
        table(k,v)
        print(k,len(v),'derived and checked')
    assert report12.build()==(DEST/'compare.html').read_text()
    print('Verified margin, order sizing, clocks, daily records, tables and standalone comparison.')


if __name__=='__main__':
    if '--headroom' in sys.argv:
        from margin12 import Engine
        headroom(Engine())
    elif '--sample' in sys.argv:sample_market()
    else:verify()
