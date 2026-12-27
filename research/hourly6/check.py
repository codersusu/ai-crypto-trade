"""Integrity checks for the archived principal and sensitivity paths."""
from pathlib import Path
import pandas as pd,numpy as np,sys
here=Path(__file__).resolve().parent
root=Path(sys.argv[1]) if len(sys.argv)>1 else here.parents[1]
summary=pd.read_csv(here/'summary.csv')
audit=pd.read_csv(here/'audit.csv')
assert len(summary)==480 and len(audit)==432
idx=['name','mode','cap']
assert not summary.duplicated(idx).any()
assert set(summary.cap)=={100,1000,10000}
assert summary.groupby(['name','cap']).size().eq(10).all()
assert summary.ruin.eq(0).all() and summary.zero.fillna(0.).eq(0).all()
assert audit.peak_util.between(0.,1.000001).all() and audit.error.max()<1.e-6
assert audit.min_slack.min()>0 and audit.breach_days.sum()==0
ref=pd.read_csv(root/'results/scenarios.csv').query("case=='normal' and period=='late'")
base=summary.query("mode=='open' and name in ['baseline','baseline_dynamic','winner_dynamic','spotMix_long']")
joined=base.merge(ref,on=['name','cap'],validate='one_to_one')
assert len(joined)==12
for field in ('cagr','dd','fund','final','trades','skip','cost'):
    np.testing.assert_allclose(joined[field+'_x'],joined[field+'_y'],atol=1.e-6,rtol=1.e-10)
src=pd.read_csv(here/'sources.csv')
assert not src.duplicated(['symbol','month']).any()
print('Verified',len(audit),'hourly paths and',len(joined),'daily benchmarks across',len(src),'asset-months')
print(summary.query("cap==100").pivot(index='name',columns='mode',values='cagr').round(4).to_string())
# The main script may be used independently of the complete daily v6 package.
other=root/'results/round6/scenarios.csv'
if other.exists():
    ref6=pd.read_csv(other).query("scenario=='base' and period=='late'")
    base6=summary.query("mode=='open'").copy()
    base6.name=base6.name.replace({'baseline_dynamic':'flow_ref','winner_dynamic':'mix10_ref','wide_dynamic':'mix_ref'})
    same=base6.merge(ref6,on=['name','cap'],validate='one_to_one')
    assert len(same)==27
    for field in ('cagr','dd','fund','final','trades','skip','cost'):
        np.testing.assert_allclose(same[field+'_x'],same[field+'_y'],atol=1.e-6,rtol=1.e-10)
    print('All nine corresponding daily v6 mandates agree at each of three bankrolls')
mapped=root/'results/round6/units_scenarios.csv'
if mapped.exists():
    refm=pd.read_csv(mapped).query("scenario=='base' and period=='late'")
    base_m=summary[(summary['mode']=='open')&summary.name.str.startswith('units_')].copy()
    base_m.name=base_m.name.str[6:]
    mx=base_m.merge(refm,on=['name','cap'],validate='one_to_one')
    assert len(mx)==15
    for field in ('cagr','dd','fund','final','trades','skip','cost'):
        np.testing.assert_allclose(mx[field+'_x'],mx[field+'_y'],atol=1.e-6,rtol=1.e-10)
    print('All five unit-mapped daily mandates agree at each of three bankrolls')
