"""Paired uncertainty, account screens and attribution of a pure exposure reduction."""
from itertools import product
from flow8 import (np, pd, LEGACY, PRIMARY, BASE, MAIN, CAPS, SPANS, METHODS, SCOPES, OUT, Book,
                   Lab, csv, locked, write)
from execution8 import run,sessions,scenario
from accounts8 import ALL
from inference8 import BLOCKS,means,interval
from ledger8 import compare

SOURCES = [('base','base','raw'), ('exclude4','cap','combined'),
           ('base','none','price'), ('exclude4','none','drop_price')]


def contrasts():
    pairs = []
    for method, scope in product(METHODS,SCOPES):
        k = method+'_'+scope+'_'
        pairs.extend([(k+'risk',k+'full'),(k+'risk',k+'flat'),(k+'old',k+'full')])
    for s,b in product(SCOPES, ('full','risk','old')):
        suffix = '_'+s+'_'+b
        pairs += [(a+suffix,r+suffix) for a,r in [('day','volume'),('clock','volume'),('clock','day')]]
    for m,b in product(METHODS, ('full','risk','old')):
        pairs.append((m+'_quiet_'+b,m+'_all_'+b))
    pairs.extend([('day_all_old','core7'), (PRIMARY,BASE)])
    return pairs


def sampling():
    m = Book()
    base, drop, grid, exclude = locked(Lab(m))
    tape = sessions(m)
    digits, differences, state, calendar = [], [], [], []
    for pool,fund,mode in SOURCES:
        books = base if pool=='base' else drop
        panels = grid if pool=='base' else exclude
        with scenario(m,tape,fund):
            for period in MAIN:
                context = dict(mode=mode,period=period)
                nav, growth, annual, drawdowns, sim = {}, {}, {}, {}, {}
                for name in ALL:
                    v = run(m,books,name,period,tape=tape,mode='array')
                    assert not v[:,11].any()
                    a = np.r_[1000.,v[:,0]]
                    nav[name] = v
                    growth[name] = np.diff(np.log(a))
                    annual[name] = np.expm1(growth[name].mean()*365.)
                    drawdowns[name] = (1.-a/np.maximum.accumulate(a)).max()
                    start = m.idx.get_loc(SPANS[period][0])
                    idx = np.arange(start,start+len(v))
                    for block in BLOCKS:
                        draws = np.expm1(means(growth[name],block)*365.)
                        sim[name,block] = draws
                        digits.append(dict(**context,name=name,block=block,cagr=annual[name],
                                **interval(draws), above_target=(draws>=.50).mean(),positive=(draws>0).mean()))
                    if period=='whole':
                        # Calendar performance within a continuing account. Do not mix with restarts.
                        for year in range(2021,2027):
                            use = m.idx[idx].year==year
                            section = np.r_[1.,np.exp(np.cumsum(growth[name][use]))]
                            calendar.append(dict(**context,name=name,year=year,days=use.sum(),
                                         net=section[-1]-1.,dd=(1.-section/np.maximum.accumulate(section)).max(),
                                         true_fees=v[use,4].sum(),settlements=v[use,5].sum(),
                                         active=int((v[use,2]+v[use,3]>0).sum())))
                for left,right in contrasts():
                    for block in BLOCKS:
                        delta = sim[left,block]-sim[right,block]
                        differences.append(dict(**context,name=left,against=right,block=block,
                              difference=annual[left]-annual[right],dd_difference=drawdowns[left]-drawdowns[right],
                              **interval(delta),positive=(delta>0).mean()))
                for key, x in panels.items():
                    active = x.active[idx-2]
                    shrunk = x.scale[idx-2] < 1.
                    for condition, mask in [('reduced',active & shrunk),('full',active & ~shrunk),('off',~active)]:
                        if not mask.any():
                            continue
                        entry = dict(**context,signal=key,state=condition,n=int(mask.sum()),
                                     mean_scale=x.scale[idx-2][mask].mean())
                        for rule in ('full','flat','risk'):
                            name = key+'_'+rule
                            v = nav[name]
                            prev = np.r_[1000.,v[:-1,0]]
                            r = growth[name]
                            # Annual log contributions add across disjoint decision states.
                            fields = dict(gross=((v[:,2]+v[:,3])/prev)[mask].mean(),
                                  fee=(v[:,4]/prev)[mask].sum()*365./len(v),
                                  funding=(v[:,5]/prev)[mask].sum()*365./len(v),
                                  return_log=r[mask].sum()*365./len(v),vol=r[mask].std()*np.sqrt(365.),
                                  worst=np.expm1(r[mask].min()))
                            entry.update({rule+'_'+k:val for k,val in fields.items()})
                        state.append(entry)
                print('resampled',mode,period,flush=True)
    write('uncertainty.csv',digits)
    write('paired.csv.gz',differences)
    write('calendar.csv',calendar)
    write('state.csv',state)


def screens():
    data = csv(OUT/'accounts.csv.gz').query("path=='hourly'")
    starts = csv(OUT/'start_summary.csv')
    audit = csv(OUT/'hour_audit.csv.gz')
    ci = csv(OUT/'uncertainty.csv')
    rows, manager = [], []
    for pool,fund,mode in SOURCES:
        def cut(x):
            return x[(x.pool==pool)&(x.fund==fund)].set_index(['name','cap'])
        a, b, c = map(cut,(data,starts,audit))
        days = a.reset_index().set_index(['name','cap','period','test'])
        monthly = b[b.freq=='monthly']
        daily = b[b.freq=='daily']
        hourly = c.reset_index().set_index(['name','cap','period','test'])
        intervals = ci[(ci['mode']==mode)&(ci.block==90)].set_index(['name','period'])
        for name,cap in product(ALL,CAPS):
            row = dict(name=name, cap=cap, mode=mode, family=('main' if name==PRIMARY else
                       'diagnostic' if name in LEGACY else 'comparison'))
            for period in MAIN:
                key = (name,cap,period)
                base = days.loc[(*key,'ordinary')]
                joint = days.loc[(*key,'joint')]
                hit = hourly.loc[(*key,'ordinary')]
                double = hourly.loc[(*key,'joint')]
                if cap==1000:
                    compare(base.cagr, intervals.loc[(name,period),'cagr'],'separate account replay')
                for k in ('cagr','dd','stress','es05','gross','worst','final','trades','one','both','blocked',
                          'hit500','hit2x500','hitall200','net_funding','ruin','miss','cost','lost',
                          'price_year','fund_year','fee_year'):
                    row[period+'_'+k] = base[k]
                row[period+'_joint'] = joint.cagr
                row[period+'_joint_ruin'] = joint.ruin
                for field in ('partial_breach','shock_days500','shock_pair_days','shock_all_days',
                              'shock_days1131','jump_limit','min_partial','uncovered'):
                    row[period+'_'+field] = hit[field]
                row[period+'_joint_breach'] = double.partial_breach
            cohort = monthly.loc[(name,cap)]
            for k in ('median','low','p05','best','maxdd','positive','reached','hit','ruined','missing','idle'):
                row['monthly_'+k] = cohort[k]
            if cap==1000:
                for k in ('median','low','p05','best','maxdd','positive','reached','hit','ruined','missing','idle'):
                    row['daily_'+k] = daily.loc[(name,cap),k]
            target = min(row['whole_cagr'],row['late_cagr'],cohort['median'])>=.50
            periods = ('whole','late')
            losses = (row['whole_dd']<=.35 and cohort.ruined==0 and
                      all(row[k+'_ruin']==row[k+'_joint_ruin']==0 for k in periods))
            risk = cohort.hit==0 and all(row[k+'_hit500']==0 for k in periods)
            survived = all(row[k+'_joint']>0 for k in periods)
            observed = cohort.missing==0 and all(row[k+'_miss']==0 and row[k+'_partial_breach']==0
                       and row[k+'_joint_breach']==row[k+'_uncovered']==0 for k in periods)
            row.update(target=target,drawdown_ok=losses,close_ok=risk,joint_ok=survived,
                       hourly_ok=observed,passes=target and losses and risk and survived and observed)
            rows.append(row)
        for method,scope,cap in product(METHODS,SCOPES,CAPS):
            name = method+'_'+scope
            for other in ('full','flat'):
                case = dict(mode=mode,signal=name,cap=cap,against=other)
                for period in ('whole','post','late'):
                    r, ref = [days.loc[(name+'_'+q,cap,period,'ordinary')] for q in ('risk',other)]
                    for field in ('cagr','dd','gross','worst','es05','fund_year','price_year','fee_year'):
                        case[period+'_'+field] = r[field]-ref[field]
                case['improved'] = all(case[k+'_dd']<0. and case[k+'_cagr']>=-.05 for k in ('post','late'))
                manager.append(case)
    write('manager.csv',manager)
    screen = pd.DataFrame(rows)
    write('decision.csv',screen)
    summary = screen[['name','cap','family']].drop_duplicates().set_index(['name','cap'])
    for _,_,mode in SOURCES:
        part = screen[screen['mode']==mode].set_index(['name','cap'])
        summary = summary.join(part[['whole_cagr','late_cagr','monthly_median','daily_median','whole_dd',
                               'whole_joint','late_joint','target','passes']].add_prefix(mode+'_'))
    summary['all_pass'] = summary[[k+'_passes' for _,_,k in SOURCES]].all(axis=1)
    summary['all_returns'] = summary[[k+'_target' for _,_,k in SOURCES]].all(axis=1)
    write('review.csv',summary.reset_index())


if __name__ == '__main__':
    sampling()
    screens()
