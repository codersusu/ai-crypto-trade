"""Generate D close liquidity signal. Input is a trimmed DefiLlama historical snapshot."""
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
START = '2019-01-01'
END = '2026-12-26'
OBS_START = '2023-01-01'

def supplied():
    s = pd.read_csv(HERE/'supply.csv.gz',index_col='date',parse_dates=['date'])['peggedUSD']
    assert s.index.is_unique and s.index.is_monotonic_increasing and (s>0).all()
    return s

def compute(x,lag=7,lookback=30):
    """+1 above 1%, -1 below -1%, 0 otherwise, with no backfilled missing data."""
    assert lag>=1 and lookback>=1
    idx=pd.date_range(START,min(pd.Timestamp(END),x.index.max()),name='date')
    ma=x.reindex(idx).shift(lag).rolling(7,min_periods=7).mean()
    roc=ma.div(ma.shift(lookback))-1.
    score=(roc>.01).astype(int)-(roc<-.01).astype(int)
    return score.where(score.index>=OBS_START,0).rename('score')

if __name__=='__main__':
    s=supplied()
    q=compute(s)
    assert q.index[0]==pd.Timestamp(START) and q.index[-1]==pd.Timestamp(END)
    for t in ['2023-06-30','2024-12-31','2025-11-26']:
        pd.testing.assert_series_equal(compute(s.loc[:t]),q.loc[:t])
        f=s.copy();f.loc[f.index>pd.Timestamp(t)-pd.Timedelta(days=7)]*=13
        pd.testing.assert_series_equal(compute(f).loc[:t],q.loc[:t])
    q.to_csv(HERE/'score.csv')
    print(q.groupby(q.index.year).value_counts().unstack().fillna(0).astype(int))
