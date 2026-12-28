"""Build the portable Chinese report from public tables only. No raw inputs, browser or network."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'results/round8'
TEMPLATE = Path(__file__).with_name('report8.html.in')
TARGET = OUT/'orders.html'
MODES = {'raw':('base','base'),'combined':('exclude4','cap'),'price':('base','none'),
         'drop_price':('exclude4','none')}
PERIODS = ['whole','post','late']
FIELDS = ['final','cagr','dd','joint','net_funding','trades','one','blocked','shock_pair_days',
          'shock_all_days','shock_days500','shock_days1131','both']


def tables():
    def read(name):
        return pd.read_csv(OUT/name,keep_default_na=False,na_values=[''])
    decision = read('decision.csv').set_index(['name','cap','mode'])
    path = read('monthly.csv.gz')
    starts = read('restarts.csv.gz')
    starts = starts[starts.monthly].sort_values('start').set_index(['name','cap','pool','fund']).sort_index()
    series = path.set_index(['name','cap','mode','period']).sort_index()
    data = {}
    for (name, cap, mode), r in decision.iterrows():
        if mode not in MODES:
            raise ValueError(mode)
        pool,fund = MODES[mode]
        row = starts.loc[(name,cap,pool,fund)]
        assert len(row)==49 and row.start.is_monotonic_increasing
        np.testing.assert_allclose(row.cagr.median(),r.monthly_median,atol=1.e-10)
        unit = dict(c=row.cagr.round(6).tolist())
        for period in PERIODS:
            p = series.loc[(name,cap,mode,period)].sort_values('month')
            assert len(p)==dict(whole=72,post=36,late=24)[period] and p.month.is_unique
            np.testing.assert_allclose(p.nav.iloc[-1],r[period+'_final'])
            np.testing.assert_allclose(p.dd.max(),r[period+'_dd'])
            assert p.orders.sum()==r[period+'_trades']
            k = [r[period+'_'+f] for f in FIELDS]
            stats = [None if pd.isna(v) else (int(v) if i>=5 else round(float(v),6)) for i,v in enumerate(k)]
            unit[period] = [stats,(p.nav/cap).round(5).tolist(),p.dd.round(5).tolist()]
        data[name+'|'+str(cap)+'|'+mode] = unit
    assert len(data)==300
    return data


def build():
    raw = json.dumps(tables(),ensure_ascii=False,allow_nan=False,separators=(',',':'),sort_keys=True)
    layout = TEMPLATE.read_text()
    assert layout.count('@@DATA@@')==1
    out = layout.replace('@@DATA@@',raw.replace('<','\\u003c'))
    assert 'https:' not in out and 'fetch(' not in out
    TARGET.write_text(out)
    print(TARGET.name,len(out.encode('utf-8')),'bytes')


if __name__ == '__main__':
    build()
