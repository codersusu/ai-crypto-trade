"""Apply the registered gates. Do not select the best return in the table."""
from trials10 import *


def read(name):return csv(OUT/name,float_precision='round_trip')


def evaluate():
    info=read('accounts.csv.gz').set_index(['name','test','fund','period'])
    risks=read('risk.csv.gz').set_index(['name','test','fund','period'])
    roots=read('attribution.csv.gz').set_index(['name','test','fund','period'])
    months=read('monthly_risk_summary.csv').set_index('name')
    reset=read('start_summary.csv').set_index(['name','fund','freq'])
    bands=read('multiple.csv.gz')
    bands=bands[(bands['style']=='limit')&(bands.fund=='base')]
    rows=[]
    for name in NAMES:
        def key(p):return (name,'ordinary','base',p)
        z=dict(name=name)
        for period in STARTS:
            a=info.loc[key(period)]
            risk=risks.loc[key(period)]
            root=roots.loc[key(period)]
            z[period]=a.cagr
            z[period+'_dd']=a.dd
            z[period+'_end']=a.final
            z[period+'_gross']=a.mean_used
            z[period+'_turn']=a.turn_year
            for field in ('none','cap'):
                z[period+'_'+field]=info.at[(name,'ordinary',field,period),'cagr']
            for field in ('joint','thin','halt1','halt3','stale','heavy','double','floor10','late1'):
                z[period+'_'+field]=info.at[(name,field,'base',period),'cagr']
            for field in ('shock_days500','shock_pair_days','shock_all_days','shock_days1131','jump_limit'):
                z[period+'_'+field]=risk[field]
            for field in ('leader','leader_net','leader_positive'):
                z[period+'_'+field]=root[field]
        for freq in ('monthly','daily'):
            row=reset.loc[(name,'base',freq)]
            for field in ('median','hits','minimum','maximum','profitable','worst_dd','over35'):
                z[freq+'_'+field]=row[field]
        month=months.loc[name]
        for field in ('single','pair','all_short','outsize'):
            z['monthly_'+field]=month[field]
        z['performance']=min(z['whole'],z['late'],z['monthly_median'])>=.5
        z['drawdown']=max(z['whole_dd'],z['late_dd'])<=.35
        z['execution']=month.missing==0 and month.breaches==0 and all(
            info.at[key(p),'miss']==info.at[key(p),'ruin']==0 and
            risks.at[key(p),'partial_breach']==risks.at[key(p),'uncovered']==0 for p in STARTS)
        z['single_name']=all(not bool(roots.at[key(p),'alarm']) for p in STARTS)
        z['joint_cost']=min(z['whole_joint'],z['late_joint'])>0.
        z['squeeze']=month.single==month.pair==month.all_short==0 and all(
            risks.at[key(p),k]==0 for k,p in product(['shock_days500','shock_pair_days','shock_all_days'],STARTS))
        z['safety']=all(z[k] for k in ('drawdown','execution','single_name','joint_cost','squeeze'))
        z['passes']=z['performance'] and z['safety']
        rows.append(z)
    table=pd.DataFrame(rows).set_index('name')
    main=table.loc['replace_limit']
    alternatives=[]
    for k in CHALLENGE:
        name=k+'_limit'
        q=bands[bands.pool==k]
        assert len(q)==4
        z=table.loc[name]
        better=all(z[f]>main[f] for f in ('whole','late','monthly_median'))
        ex=all(z[f+'_none']>main[f+'_none'] for f in STARTS)
        confirmed=(q.family_lo>0.).all()
        promote=better and ex and z.safety and confirmed
        alternatives.append(dict(name=name,beats_all_three=better,positive_ex_fee=ex,safety=z.safety,
            positive_family=confirmed,replace_C=promote,goal_met=z.passes))
    put('replacement.csv',alternatives)
    contrasts=read('contrasts.csv.gz')
    tests=contrasts[(contrasts.left=='replace_limit')&(contrasts.right=='paired_limit')&
                    contrasts.fund.isin(['base','none'])&contrasts.period.isin(STARTS)]
    assert len(tests)==8
    placebo=read('placebo_summary.csv')
    placebo=placebo[(placebo['case']=='noise_limit')&placebo.fund.isin(['base','none'])]
    assert len(placebo)==4
    paired=(tests.delta>0.).all()
    above=(placebo.actual>placebo['median']).all()
    supported=(tests.lo>0.).all()
    judge=all(info.at[('replace_switch','ordinary','base',p),'cagr']>
              info.at[(n,'ordinary','base',p),'cagr'] for p,n in
              product(('pair2','late'),('replace_limit','replace_flat')))
    verdict=dict(cases=len(table),performance=table.index[table.performance].tolist(),
        safety_count=int(table.safety.sum()),promoted=table.index[table.passes].tolist(),
        pool=dict(beats_paired=bool(paired),beats_random_median=bool(above),positive_intervals=bool(supported),
            supported=bool(paired and above and supported)),
        alternatives=[z['name'] for z in alternatives if z['replace_C']],
        manager=dict(beats_both=bool(judge),risk=bool(table.at['replace_switch','safety']),
                     controls_targets=bool(judge and table.at['replace_switch','safety'])))
    record('verdict.json',verdict)
    put('decision.csv',table.reset_index())
    put('focus.csv',table.loc[list(dict.fromkeys(MAIN+('sticky_limit','sticky_open','elastic_limit','paired_limit','duration_limit'))),
             ['whole','late','monthly_median','whole_dd','whole_gross','whole_joint','whole_none',
              'whole_shock_pair_days','whole_shock_all_days','performance','safety','passes']].reset_index())
    print(verdict)


if __name__=='__main__':evaluate()
