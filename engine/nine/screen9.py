"""Report every locked group. No ex-winner hurdle and no post hoc tuning."""
from lab9 import *
from accounts9 import product
from ledger8 import compare

FOCUS=('core_guard','matched_guard','hot_guard','core_open','matched_open','hot_open','hot_limit','hot_veto',
       'replace_open','replace_limit','replace_veto','replace_guard','middle_open','young_open','r8_open')


def main():
    a=csv(OUT/'accounts.csv.gz')
    s=a[a.path=='hourly'].set_index(['name','period','fund','test'])
    freq=csv(OUT/'start_summary.csv').set_index(['name','freq','fund'])
    risk=csv(OUT/'risk.csv.gz').set_index(['name','period','fund','test'])
    attribution=csv(OUT/'attribution.csv.gz').set_index(['name','period','fund','test'])
    remove=csv(OUT/'top_removed.csv').set_index(['name','period'])
    cases=[]
    for name in ALL:
        key,rule=name.rsplit('_',1)
        row=dict(name=name,pool=key,protection=rule,locked_pool=name in NAMES,primary=name in MAIN_TRIO)
        for period in STAGES:
            f=lambda fund='base',test='ordinary':s.loc[name,period,fund,test]
            row[period]=f().cagr
            if period not in ('whole','late'):
                continue
            stamp=name,period,'base','ordinary'
            fees=attribution.loc[stamp]
            v=risk.loc[stamp]
            rest=remove.loc[name,period]
            assert fees.leader==rest.symbol
            for field in ('final','dd','gross','worst','net_funding','cost','clipped','miss','ruin','missing_open',
                          'trades','forced','min_add','reject_session'):
                row[period+'_'+field]=f()[field]
            for field in ('cap','none','debit','half','direct','stress'):
                row[period+'_'+field]=f(field).cagr
            for field in ('joint','double','delay','thin','min10','heavy_exit'):
                row[period+'_'+field]=f('base',field).cagr
            for field in ('shock_days500','shock_pair_days','shock_all_days','shock_days1131','partial_breach',
                          'min_partial','uncovered','jump_limit','most_exposed','jump_date'):
                row[period+'_'+field]=v[field]
            for field in ('leader','leaders','leader_net','leader_positive','four_positive','four_net',
                          'log_price_after','log_income','log_long_net','log_short_net','alarm'):
                row[period+'_'+field]=fees[field]
            row[period+'_remove_top']=rest.cagr
            compare(row[period],fees.cagr,'account vs attribution')
        for label in ('monthly','daily'):
            entry=freq.loc[name,label,'base']
            for field in ('median','p05','low','best','maxdd','positive','reached','missing','ruined'):
                row[label+'_'+field]=entry[field]
            for fund in ['none','cap']:
                row[label+'_'+fund]=freq.loc[name,label,fund]['median']
        periods=('whole','late')
        row['pass_return']=min(row['whole'],row['late'],row['monthly_median'])>=.5
        row['pass_dd']=max(row[p+'_dd'] for p in periods)<=.35
        row['pass_single']=all(not row[p+'_alarm'] for p in periods)
        row['pass_stress']=all(row[p+'_joint']>0. for p in periods)
        row['pass_hour']=all(not row[p+'_'+field] for field,p in product(
                        ('ruin','miss','shock_days500','partial_breach','uncovered'),periods))
        row['pass_restart']=not (row['daily_missing'] or row['daily_ruined'])
        row['pass_all']=all(row[k] for k in row if k.startswith('pass_'))
        row['co_squeeze_warning']=any(row[p+'_shock_pair_days'] or row[p+'_shock_all_days'] for p in periods)
        cases.append(row)
    data=pd.DataFrame(cases)
    assert not data.isna().any().any(),data.columns[data.isna().any()]
    write('decision.csv',data)
    table=data.set_index('name')
    fields=['whole','late','monthly_median','monthly_reached','whole_dd','late_dd','whole_cap','whole_none',
            'late_none','whole_joint','whole_shock_days500','whole_shock_pair_days','whole_shock_all_days',
            'whole_leader','whole_leader_positive','whole_leader_net','late_leader_positive','late_leader_net',
            'whole_remove_top','late_remove_top','pass_return','pass_all']
    write('focus.csv',table.loc[list(FOCUS),fields].reset_index())
    result={}
    for rule in PROTECT:
        hot=table.loc['hot_'+rule]
        delta={}
        for other in ['core','matched']:
            otherrow=table.loc[other+'_'+rule]
            for field in ('whole','late','whole_none','late_none','monthly_median','whole_dd','late_dd','whole_cap','late_cap'):
                delta[other+'_'+field]=hot[field]-otherrow[field]
        delta['beats_both']=all(delta[k+'_'+field]>0. for k,field in product(('core','matched'),('whole','late')))
        delta['beats_both_zero_funding']=all(delta[k+'_'+field]>0. for k,field in
                                                product(('core','matched'),('whole_none','late_none')))
        result[rule]=delta
    record('screen.json',dict(locked_count=len(NAMES),bridges=len(BRIDGES),
        historical_passes=data.loc[data.locked_pool&data.pass_all,'name'].tolist(),
        main_question=result,counts={k:int(data.loc[data.locked_pool,k].sum()) for k in data if k.startswith('pass_')}))
    print('locked return passes',data[data.locked_pool&data.pass_return].name.tolist(),flush=True)
    print('all checks',data[data.locked_pool&data.pass_all].name.tolist(),flush=True)


if __name__=='__main__':
    main()
