"""Reconcile evidence across independent replays. A gate pass is a historical diagnostic only."""
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results'/'round6'
def main():
    read=lambda file:pd.read_csv(OUT/file)
    raw=read('scenarios.csv')
    frozen=read('frozen.csv')
    assert len(raw)==18*3*(7+2*7) and len(frozen)==18*3*2
    assert len(read('subsets.csv.gz'))==110*7*3*2
    assert len(read('placebo.csv.gz'))==203*3*3*2
    assert len(read('daily_starts.csv.gz'))==14*1462
    ids=['name','period','cap']
    a=raw[raw.scenario=='base'].set_index(ids)
    f=frozen.set_index(ids)
    np.testing.assert_allclose(f.cagr,a.cagr.reindex(f.index),atol=1.e-7)
    years=read('by_year.csv')
    np.testing.assert_allclose(years.end-years.start,years.spot+years.long+years.short-years.allfees,atol=1.e-6)
    days=read('daily_summary.csv').set_index(['panel','name'])
    hr=pd.read_csv(ROOT/'research/hourly6/summary.csv')
    ledger=pd.read_csv(ROOT/'research/hourly6/audit.csv')
    margin=pd.read_csv(ROOT/'research/audit6/margins.csv')
    fee=pd.read_csv(ROOT/'research/audit6/funding_cases.csv')
    assert len(hr)==480 and len(ledger)==432 and ledger.error.max()<1.e-6
    assert len(fee)==1122 and len(margin)==102
    rates=fee[fee['case']=='half_credit'].set_index(ids)
    hq=hr.set_index(['name','cap','mode'])
    proxy={'flow_ref':'baseline_dynamic','mix_ref':'wide_dynamic','mix10_ref':'winner_dynamic'}
    funding={'flow_ref':'of14_broadOnly','mix_ref':'mix14_broadOnly','mix10_ref':'mix10_broadOnly'}
    # Pool tests and venue transfer are diagnostics, never extra selection filters.
    catalog=read('subsets.csv.gz')
    baseline=catalog[catalog.pool.str.startswith('draw')][ids+['pool','cagr']]
    aux=pd.read_csv(ROOT/'research/audit6/unit_pools.csv.gz')
    cols=ids+['pool']
    both=baseline.merge(aux.query("case=='standard'"),on=cols,validate='one_to_one')
    assert len(both)==2400
    np.testing.assert_allclose(both.cagr_x,both.cagr_y,atol=1.e-7)
    original=pd.concat([baseline,aux.query("case=='standard' and name in ('mix_fast','flow_fast')")])
    corrected=aux.query("case=='unit_map'")
    markets=ROOT/'research/venue6'
    transfer=pd.read_csv(markets/'results.csv')
    tail=pd.read_csv(markets/'pair_tail.csv')
    keys=['venue','rule','cap','case']
    paired=tail.query("group=='base'").merge(transfer,on=keys,validate='one_to_one')
    assert len(tail)==360 and len(paired)==120
    np.testing.assert_allclose(paired.cagr_x,paired.cagr_y,atol=1.e-9)
    out=[]
    for panel,prefix in [('raw',''),('units','units_')]:
        pools=(corrected if prefix else original).groupby(ids).cagr
        assert pools.size().eq(100).all()
        venue=(pd.read_csv(markets/'aliases.csv') if prefix else transfer.query("case=='normal'"))
        prices=venue.set_index(['rule','cap','venue']).cagr
        scenarios=read(prefix+'scenarios.csv')
        q=scenarios.set_index(['name','cap','period','scenario'])
        risk=read(prefix+'risk.csv').set_index(['name','cap','period'])
        assert risk.max_error.max()<1.e-6
        s=read(prefix+'window_summary.csv').set_index(['name','cap'])
        win=read(prefix+'windows.csv.gz').groupby(['name','cap'])
        assert win.size().eq(49).all()
        np.testing.assert_allclose(s.med,win.cagr.median().reindex(s.index),atol=1.e-8)
        for k,cap in s.index:
            if k not in ('flow_ref','mix_ref','mix10_ref','mix_fast','flow_fast','mix_spread','mix_cap','flow_spread','flow_cap'):continue
            base=q.loc[k,cap,'whole','base']
            late=q.loc[k,cap,'late','base']
            window=s.loc[k,cap]
            hk=prefix+k if prefix else proxy.get(k,k)
            fk=k+'_unit' if prefix else funding.get(k,k)
            np.testing.assert_allclose(late.cagr,hq.loc[hk,cap,'open'].cagr,atol=1.e-7)
            np.testing.assert_allclose(late.cagr,margin.set_index(ids).loc[fk,'late',cap].cagr,atol=1.e-7)
            stats=risk.loc[k,cap,'whole']
            type_='correction' if prefix else ('main' if k.endswith(('_cap','_spread')) else ('control' if k.endswith('ref') else 'ablation'))
            entry=dict(panel=panel,role=type_,name=k,cap=cap,whole=base.cagr,dd=base.dd,late=late.cagr,late_dd=late.dd,
               med=window.med,pass50=window.pass50,daily_med=days.loc[panel,k]['median'] if cap==100 else np.nan,
               dead=int(window.dead+base.ruin+late.ruin),hit500=int(stats.hit500),hit1131=int(stats.hit1131),
               hit2x500=int(stats.hit2x500),joint=q.loc[k,cap,'whole','joint'].cagr,
               joint_late=q.loc[k,cap,'late','joint'].cagr,half_credit_late=rates.loc[fk,'late',cap].cagr,
               hourly=hq.loc[hk,cap,'prior1'].cagr,hourly_dd=hq.loc[hk,cap,'prior1'].dd,
               hourly_joint=hq.loc[hk,cap,'stress'].cagr)
            entry['daily_gate']=bool(min(entry['whole'],entry['late'],entry['med'])>=.5 and entry['dd']<=.35
                  and entry['dead']==0 and entry['hit500']==0 and min(entry['joint'],entry['joint_late'])>0)
            pool=pools.get_group((k,'whole',cap))
            entry.update(min10_late=q.loc[k,cap,'late','min10'].cagr,pool_med=pool.median(),
                         pool_pass50=int((pool>=.5).sum()),pool_late_med=pools.get_group((k,'late',cap)).median())
            if (k,cap,'reference') in prices.index:
                np.testing.assert_allclose(late.cagr,prices.loc[k,cap,'reference'],atol=1.e-7)
                for mode in ('local_492','pair_bn_492','pair_by_492'):
                    entry[mode]=prices.loc[k,cap,mode]
            out.append(entry)
    result=pd.DataFrame(out)
    assert len(result)==42 and result.query("role=='main' and cap==100").shape[0]==4
    result.to_csv(OUT/'decision.csv',index=False)
    print(result.query('cap==100')[['panel','name','whole','late','med','daily_med','dd','hit500','hourly','daily_gate']].round(4).to_string(index=False))
if __name__=='__main__':main()
