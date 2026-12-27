"""Generate compact ordinal model inputs from locally kept numeric snapshots.
Only the within-day order and tie structure of changes are needed because the
trading universe is re-ranked each day. This keeps raw provider amounts local.
"""
import sys
sys.dont_write_bytecode=True
from study import HERE,Exchange,compute,supplied
import pandas as pd

def ordinal(x,metric,lag,fc):
    z=x.pivot(index='date',columns='symbol',values=metric.split('_')[0])
    ma=z.reindex(index=fc.index).shift(lag).rolling(7).mean()
    changes=(ma/ma.shift(30)).where((ma>=1e7)&(ma.shift(30)>=1e7))
    if metric=='tvl_over_price':
        p=fc.reindex(columns=z.columns).shift(lag).rolling(7).mean()
        changes=changes/(p/p.shift(30))
    changes=changes.loc['2023-01-01':]
    return changes.rank(axis=1,method='dense')

def main():
    m=Exchange('union')
    x=pd.read_csv(HERE/'chains.csv.gz',parse_dates=['date'])
    parts={}
    for lag in (7,30):
        s=supplied()
        g=compute(s,lag)
        for t in ['2023-06-30','2024-12-31','2025-11-26']:
            pd.testing.assert_series_equal(compute(s.loc[:t],lag),g.loc[:t])
            f=s.copy();f.loc[f.index>pd.Timestamp(t)-pd.Timedelta(days=lag)]*=13
            pd.testing.assert_series_equal(compute(f,lag).loc[:t],g.loc[:t])
        g.to_csv(HERE/('score.csv' if lag==7 else 'score30.csv'))
        for metric in ('stable','tvl','tvl_over_price'):
            full=ordinal(x,metric,lag,m.fc)
            partial=ordinal(x[x.date<='2024-12-31'],metric,lag,m.fc.loc[:'2024-12-31'])
            pd.testing.assert_frame_equal(full.loc[:'2024-12-31'],partial)
            parts[metric+str(lag)]=full.rename_axis(index='date',columns='symbol').stack(future_stack=True)
    t=pd.DataFrame(parts).dropna(how='all').sort_index().astype('Int16')
    t.to_csv(HERE/'ordinal.csv.gz',compression={'method':'gzip','mtime':0})
    print('ordinal series',t.shape)
if __name__=='__main__':main()
