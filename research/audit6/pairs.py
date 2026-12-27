"""Follow-up only. Evaluate a predetermined unit conversion on 100 overlapping archived lists."""
import sys
from pathlib import Path
sys.dont_write_bytecode=True
BASE=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else Path(__file__).resolve().parents[2]
sys.path.insert(0,str(BASE/'engine'))
from mapping import *
import json
def run():
    m=Exchange('union')
    sp,market=spot_model(m)
    d=common(m)
    d2,coverage=aliases(m,d)
    members=json.loads((IN/'members.json').read_text())
    rows=[]
    for label,names in members.items():
        if not label.startswith('draw'):continue
        mask=m.fc.columns.isin(names)
        for tag,data in [('standard',d),('unit_map',d2)]:
            plans=target_plans(m,data,sp,market,subset=mask,extended=True)
            if tag=='standard':
                anchor=plans['flow_fast']
            else:
                for raw,changed in zip(anchor,plans['flow_fast']):np.testing.assert_array_equal(raw,changed)
            for name in ('mix10_ref','mix_ref','mix_cap','mix_spread','mix_fast','flow_fast'):
                for period in TEST:
                    for cap in CAPS:
                        z=m.run(plans[name],1,WINDOWS[period],cap=cap)
                        rows.append(dict(name=name,pool=label,period=period,cap=cap,case=tag,**z))
        if label.endswith('9'):print('complete',label,flush=True)
    data=pd.DataFrame(rows)
    assert len(data)==7200
    data.to_csv(HERE/'unit_pools.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    keys=['name','period','cap','pool']
    baseline=data.query("case=='standard'").set_index(keys)
    unit=data.query("case=='unit_map'").set_index(keys)
    assert baseline.index.equals(unit.index)
    summary=unit[['cagr','dd','ruin']].copy()
    summary['base']=baseline.cagr
    summary['base_dd']=baseline.dd
    summary['lift']=unit.cagr-baseline.cagr
    summary['win']=summary.lift>1.e-8
    summary['tie']=summary.lift.abs()<=1.e-8
    summary['both']=summary.win&(unit.dd<baseline.dd)
    summary['pass50']=summary.cagr>=.5
    summary['old50']=summary.base>=.5
    z=summary.groupby(level=keys[:3]).agg(median=('cagr','median'),base=('base','median'),medlift=('lift','median'),meddd=('dd','median'),base_dd=('base_dd','median'),win=('win','sum'),tie=('tie','sum'),better_both=('both','sum'),pass50=('pass50','sum'),old50=('old50','sum'),dead=('ruin','sum'))
    z.to_csv(HERE/'unit_summary.csv')
    print(z.query('cap==100').round(3))
if __name__=='__main__':run()
